"""
EGM / STAR VideoQA MVP
----------------------

Supports:
1. text_only
2. baseline
3. frame_transformer
4. frame_qa_attention
5. frame_counterfactual_retrieval
6. egm_fixed_qa_attention
7. egm_adaptive_qa_attention
8. egm_hybrid_frame_event_qa_attention

Typical current best experimental setup:

Frame Transformer, ViT-L/14 visual features + default CLIP-B/32 text:
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 models/egm_star_mvp.py \
  --model frame_transformer \
  --train_manifest data/star/subsets/train_subset_5000_vitl14.jsonl \
  --val_manifest data/star/subsets/val_subset_1000_vitl14.jsonl \
  --epochs 8 \
  --feature_dim 768 \
  --seed 42

Counterfactual retrieval:
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 models/egm_star_mvp.py \
  --model frame_counterfactual_retrieval \
  --train_manifest data/star/subsets/train_subset_5000_vitl14.jsonl \
  --val_manifest data/star/subsets/val_subset_1000_vitl14.jsonl \
  --epochs 8 \
  --feature_dim 768 \
  --seed 42 \
  --cf_weight 0.1 \
  --cf_topk 4 \
  --cf_margin 0.5 \
  --cf_suff_weight 1.0 \
  --cf_erase_weight 1.0 \
  --cf_entropy_weight 0.01

Matched CLIP-L/14 visual + CLIP-L/14 text:
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 models/egm_star_mvp.py \
  --model egm_adaptive_qa_attention \
  --train_manifest data/star/subsets/train_subset_5000_vitl14.jsonl \
  --val_manifest data/star/subsets/val_subset_1000_vitl14.jsonl \
  --epochs 8 \
  --feature_dim 768 \
  --text_dim 768 \
  --text_model_name openai/clip-vit-large-patch14 \
  --max_events 32 \
  --seed 42
"""

import os
import json
import argparse
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from transformers import CLIPTokenizer, CLIPTextModel


# -----------------------------
# Reproducibility
# -----------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------
# Config
# -----------------------------

@dataclass
class Config:
    feature_dim: int = 512
    text_dim: int = 512
    hidden_dim: int = 256
    max_events: int = 32
    batch_size: int = 8
    lr: float = 1e-4
    epochs: int = 8
    num_workers: int = 0
    seed: int = 42

    # CLIP text model. Default is CLIP-B/32 because it worked well in earlier runs.
    text_model_name: str = "openai/clip-vit-base-patch32"

    # Optional answer/evidence contrastive loss.
    contrastive_weight: float = 0.0
    contrastive_temp: float = 0.07

    # Counterfactual evidence objective.
    cf_weight: float = 0.0
    cf_topk: int = 4
    cf_margin: float = 0.5
    cf_suff_weight: float = 1.0
    cf_erase_weight: float = 1.0
    cf_entropy_weight: float = 0.01

    # Residual evidence branch gate initialization.
    # -3.0 means sigmoid(-3) ~= 0.047, so residual evidence starts small.
    evidence_gate_init: float = -3.0

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------------
# Helpers
# -----------------------------

def safe_name(x: str) -> str:
    return x.replace("/", "-").replace(".", "p")


def normalize_choices(choices):
    """Support both list[str] and list[dict(choice=...)] formats."""
    return [c["choice"] if isinstance(c, dict) else c for c in choices]


# -----------------------------
# Dataset
# -----------------------------

class STARFeatureQADataset(Dataset):
    """
    Reads JSONL rows like:

    {
      "question_id": "Interaction_T1_4",
      "video_id": "TJZ0P",
      "start": 7.7,
      "end": 15.7,
      "question": "Which object was eaten by the person?",
      "choices": ["The sandwich.", "The medicine.", "The blanket.", "The box."],
      "label": 0,
      "answer": "The sandwich.",
      "question_type": "Interaction",
      "clip_path": "data/star/clips/Interaction_T1_4.mp4",
      "feature_path": "data/star/features/Interaction_T1_4.pt"
    }
    """

    def __init__(self, manifest_path: str):
        self.rows = []

        with open(manifest_path, "r") as f:
            for line in f:
                if not line.strip():
                    continue

                row = json.loads(line)

                if os.path.exists(row["feature_path"]):
                    self.rows.append(row)

        if len(self.rows) == 0:
            raise ValueError(
                f"No usable rows found in {manifest_path}. "
                f"Check whether feature_path files exist."
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]

        features = torch.load(row["feature_path"]).float()  # [T, D]
        choices = normalize_choices(row["choices"])

        if len(choices) != 4:
            raise ValueError(
                f"Expected 4 choices for {row['question_id']}, got {len(choices)}"
            )

        # Each answer option is encoded with the question.
        choice_texts = [
            f"Question: {row['question']} Answer: {choice}"
            for choice in choices
        ]

        return {
            "question_id": row["question_id"],
            "question_type": row.get("question_type", row["question_id"].split("_")[0]),
            "features": features,
            "choice_texts": choice_texts,
            "choices": choices,
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
        }


def collate_star(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels = torch.stack([x["label"] for x in batch])
    question_ids = [x["question_id"] for x in batch]
    question_types = [x["question_type"] for x in batch]
    choice_texts = [x["choice_texts"] for x in batch]
    raw_choices = [x["choices"] for x in batch]

    lengths = torch.tensor([x["features"].shape[0] for x in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    feat_dim = batch[0]["features"].shape[-1]

    features = torch.zeros(len(batch), max_len, feat_dim)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)

    for i, item in enumerate(batch):
        T = item["features"].shape[0]
        features[i, :T] = item["features"]
        mask[i, :T] = True

    return {
        "question_ids": question_ids,
        "question_types": question_types,
        "features": features,
        "mask": mask,
        "choice_texts": choice_texts,
        "raw_choices": raw_choices,
        "labels": labels,
    }


# -----------------------------
# Frozen CLIP Text Encoder
# -----------------------------

class FrozenCLIPTextEncoder(nn.Module):
    """
    Frozen CLIP text encoder.

    Use model_name="openai/clip-vit-base-patch32" for 512-d text embeddings.
    Use model_name="openai/clip-vit-large-patch14" for 768-d text embeddings.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()

        self.model_name = model_name
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.text_model = CLIPTextModel.from_pretrained(model_name)

        for p in self.text_model.parameters():
            p.requires_grad = False

        self.text_model.eval()

    @torch.no_grad()
    def forward(self, choice_texts: List[List[str]], device: str) -> torch.Tensor:
        """
        choice_texts: nested list [B][4]
        returns: [B, 4, text_dim]
        """

        B = len(choice_texts)

        flat = []
        for choices in choice_texts:
            flat.extend(choices)

        encoded = self.tokenizer(
            flat,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(device)

        out = self.text_model(**encoded)

        text_emb = out.pooler_output  # [B*4, text_dim]
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        return text_emb.view(B, 4, -1)


# -----------------------------
# Text-only baseline
# -----------------------------

class TextOnlyQAModel(nn.Module):
    """
    Text-only baseline:
    question + answer choice -> score

    Checks whether the dataset can be solved from language priors alone.
    """

    def __init__(self, cfg: Config):
        super().__init__()

        self.text_encoder = FrozenCLIPTextEncoder(model_name=cfg.text_model_name)

        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        self.scorer = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        choice_texts: List[List[str]],
        device: str,
    ):
        text_raw = self.text_encoder(choice_texts, device=device)
        text_repr = self.text_proj(text_raw)
        logits = self.scorer(text_repr).squeeze(-1)

        return {
            "logits": logits,
            "text_repr": text_repr,
        }


# -----------------------------
# Baseline Video Encoders
# -----------------------------

class PooledVideoEncoder(nn.Module):
    """
    Mean-pool all frame features into one video representation.
    """

    def __init__(self, feature_dim: int, hidden_dim: int):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.float().unsqueeze(-1)
        pooled = (features * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.proj(pooled)


class FrameTransformerVideoEncoder(nn.Module):
    """
    Frame transformer baseline:
    Transformer over all sampled frame features, then mean-pool.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
    ):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )

        self.temporal_encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.proj(features)

        x = self.temporal_encoder(
            x,
            src_key_padding_mask=~mask,
        )

        mask_f = mask.float().unsqueeze(-1)
        video_repr = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        return {
            "video_repr": video_repr,
            "frame_nodes": x,
            "frame_mask": mask,
        }


# -----------------------------
# Generic Multiple-Choice Baselines
# -----------------------------

class STARQAModel(nn.Module):
    """
    Generic model wrapper for:
    - baseline
    - frame_transformer
    """

    def __init__(self, cfg: Config, model_type: str):
        super().__init__()

        self.model_type = model_type
        self.text_encoder = FrozenCLIPTextEncoder(model_name=cfg.text_model_name)

        if model_type == "baseline":
            self.video_encoder = PooledVideoEncoder(
                cfg.feature_dim,
                cfg.hidden_dim,
            )

        elif model_type == "frame_transformer":
            self.video_encoder = FrameTransformerVideoEncoder(
                cfg.feature_dim,
                cfg.hidden_dim,
            )

        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        self.scorer = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        choice_texts: List[List[str]],
        device: str,
    ):
        video_out = self.video_encoder(features, mask)

        if isinstance(video_out, dict):
            video_repr = video_out["video_repr"]
        else:
            video_repr = video_out

        text_raw = self.text_encoder(choice_texts, device=device)
        text_repr = self.text_proj(text_raw)

        B, C, H = text_repr.shape
        video_expand = video_repr.unsqueeze(1).expand(B, C, H)

        pair = torch.cat(
            [
                video_expand,
                text_repr,
                video_expand * text_repr,
                torch.abs(video_expand - text_repr),
            ],
            dim=-1,
        )

        logits = self.scorer(pair).squeeze(-1)

        return {
            "logits": logits,
            "video_out": video_out,
        }


# -----------------------------
# Frame-level QA Attention
# -----------------------------

class FrameQuestionAnswerAttentionModel(nn.Module):
    """
    Frame-level question-conditioned temporal retrieval.

    Difference from frame_transformer baseline:
    - frame_transformer pools frame tokens into one video vector before scoring.
    - this model lets each question-answer option attend over frame tokens directly.
    """

    def __init__(self, cfg: Config):
        super().__init__()

        self.text_encoder = FrozenCLIPTextEncoder(model_name=cfg.text_model_name)

        self.frame_proj = nn.Sequential(
            nn.Linear(cfg.feature_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=4,
            dim_feedforward=cfg.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )

        self.frame_reasoner = nn.TransformerEncoder(enc_layer, num_layers=2)

        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        self.query_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.key_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.value_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

        self.scorer = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        choice_texts: List[List[str]],
        device: str,
    ):
        frame_nodes = self.frame_proj(features)
        frame_nodes = self.frame_reasoner(frame_nodes, src_key_padding_mask=~mask)

        text_raw = self.text_encoder(choice_texts, device=device)
        text_repr = self.text_proj(text_raw)

        B, C, H = text_repr.shape

        queries = self.query_proj(text_repr)
        keys = self.key_proj(frame_nodes)
        values = self.value_proj(frame_nodes)

        attn_logits = torch.einsum("bch,bth->bct", queries, keys) / (H ** 0.5)
        attn_logits = attn_logits.masked_fill(~mask.unsqueeze(1), -1e4)
        attn_weights = torch.softmax(attn_logits, dim=-1)

        attended = torch.einsum("bct,bth->bch", attn_weights, values)

        pair = torch.cat(
            [
                attended,
                text_repr,
                attended * text_repr,
                torch.abs(attended - text_repr),
            ],
            dim=-1,
        )

        logits = self.scorer(pair).squeeze(-1)

        return {
            "logits": logits,
            "frame_nodes": frame_nodes,
            "frame_attn_weights": attn_weights,
            "attn_weights": attn_weights,
            "attended": attended,
            "text_repr": text_repr,
        }


# -----------------------------
# Residual Evidence Retrieval Transformer
# -----------------------------

class ResidualEvidenceRetrievalTransformer(nn.Module):
    """
    Pretrainable residual evidence retrieval model.

    It keeps the strong frame-transformer global branch and adds an
    answer-conditioned evidence retrieval branch as a residual correction:

        final_score = global_score + sigmoid(gate) * evidence_score

    The global branch can be initialized from a trained frame_transformer
    checkpoint using load_frame_transformer_into_residual().
    """

    def __init__(self, cfg: Config):
        super().__init__()

        self.text_encoder = FrozenCLIPTextEncoder(model_name=cfg.text_model_name)

        self.frame_proj = nn.Sequential(
            nn.Linear(cfg.feature_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=4,
            dim_feedforward=cfg.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )

        self.frame_reasoner = nn.TransformerEncoder(enc_layer, num_layers=2)

        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        # Global branch: same structure as frame_transformer baseline scorer.
        self.global_scorer = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cfg.hidden_dim, 1),
        )

        # Evidence retrieval branch.
        self.query_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.key_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.value_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

        self.evidence_scorer = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(cfg.hidden_dim, 1),
        )

        # Start close to the pretrained frame-transformer behavior.
        self.evidence_gate = nn.Parameter(torch.tensor(float(cfg.evidence_gate_init)))

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        choice_texts: List[List[str]],
        device: str,
    ):
        # Contextualized frame memory.
        frame_nodes = self.frame_proj(features)
        frame_nodes = self.frame_reasoner(frame_nodes, src_key_padding_mask=~mask)

        # Global pooled representation.
        mask_f = mask.float().unsqueeze(-1)
        video_repr = (frame_nodes * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        # Text choice representations.
        text_raw = self.text_encoder(choice_texts, device=device)
        text_repr = self.text_proj(text_raw)

        B, C, H = text_repr.shape
        video_expand = video_repr.unsqueeze(1).expand(B, C, H)

        # Global frame-transformer scoring branch.
        global_pair = torch.cat(
            [
                video_expand,
                text_repr,
                video_expand * text_repr,
                torch.abs(video_expand - text_repr),
            ],
            dim=-1,
        )
        global_logits = self.global_scorer(global_pair).squeeze(-1)

        # Answer-conditioned evidence retrieval branch.
        queries = self.query_proj(text_repr)
        keys = self.key_proj(frame_nodes)
        values = self.value_proj(frame_nodes)

        attn_logits = torch.einsum("bch,bth->bct", queries, keys) / (H ** 0.5)
        attn_logits = attn_logits.masked_fill(~mask.unsqueeze(1), -1e4)
        attn_weights = torch.softmax(attn_logits, dim=-1)

        attended = torch.einsum("bct,bth->bch", attn_weights, values)

        evidence_pair = torch.cat(
            [
                attended,
                text_repr,
                attended * text_repr,
                torch.abs(attended - text_repr),
            ],
            dim=-1,
        )
        evidence_logits = self.evidence_scorer(evidence_pair).squeeze(-1)

        gate = torch.sigmoid(self.evidence_gate)
        logits = global_logits + gate * evidence_logits

        return {
            "logits": logits,
            "global_logits": global_logits,
            "evidence_logits": evidence_logits,
            "evidence_gate": gate.detach(),
            "frame_nodes": frame_nodes,
            "attn_weights": attn_weights,
            "attended": attended,
            "text_repr": text_repr,
        }


# -----------------------------
# Counterfactual Frame Evidence Retrieval
# -----------------------------

class CounterfactualFrameEvidenceRetrievalModel(nn.Module):
    """
    Counterfactual Temporal Evidence Retrieval for VideoQA.

    Main idea:
    Each answer choice retrieves temporal evidence from frame memory.
    Then we train the retrieved evidence to be causally meaningful:

    1. Sufficiency:
       Top-attended frames should be enough to predict the correct answer.

    2. Erasure:
       Removing top-attended frames should reduce the correct-answer score.

    3. Sparsity:
       Correct-answer attention should be reasonably focused.
    """

    def __init__(self, cfg: Config):
        super().__init__()

        self.text_encoder = FrozenCLIPTextEncoder(model_name=cfg.text_model_name)

        self.frame_proj = nn.Sequential(
            nn.Linear(cfg.feature_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=4,
            dim_feedforward=cfg.hidden_dim * 4,
            dropout=0.15,
            batch_first=True,
        )

        self.frame_reasoner = nn.TransformerEncoder(enc_layer, num_layers=2)

        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        self.query_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.key_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.value_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

        # CLIP-style alignment projections.
        self.visual_align = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.text_align = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

        self.scorer = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(cfg.hidden_dim, 1),
        )

        self.cosine_scale = nn.Parameter(torch.tensor(1.0))

    def _score_from_memory(
        self,
        text_repr: torch.Tensor,
        memory_nodes: torch.Tensor,
        memory_mask: torch.Tensor,
    ):
        """
        text_repr: [B, 4, H]
        memory_nodes: [B, T, H]
        memory_mask: [B, T]
        """

        B, C, H = text_repr.shape

        queries = self.query_proj(text_repr)
        keys = self.key_proj(memory_nodes)
        values = self.value_proj(memory_nodes)

        attn_logits = torch.einsum("bch,bth->bct", queries, keys) / (H ** 0.5)
        attn_logits = attn_logits.masked_fill(~memory_mask.unsqueeze(1), -1e4)

        attn_weights = torch.softmax(attn_logits, dim=-1)
        attended = torch.einsum("bct,bth->bch", attn_weights, values)

        pair = torch.cat(
            [
                attended,
                text_repr,
                attended * text_repr,
                torch.abs(attended - text_repr),
            ],
            dim=-1,
        )

        mlp_score = self.scorer(pair).squeeze(-1)

        v_align = F.normalize(self.visual_align(attended), dim=-1)
        t_align = F.normalize(self.text_align(text_repr), dim=-1)
        cosine_score = (v_align * t_align).sum(dim=-1)

        logits = mlp_score + self.cosine_scale * cosine_score

        return logits, attn_weights, attended

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        choice_texts: List[List[str]],
        device: str,
    ):
        frame_nodes = self.frame_proj(features)
        frame_nodes = self.frame_reasoner(frame_nodes, src_key_padding_mask=~mask)

        text_raw = self.text_encoder(choice_texts, device=device)
        text_repr = self.text_proj(text_raw)

        logits, attn_weights, attended = self._score_from_memory(
            text_repr=text_repr,
            memory_nodes=frame_nodes,
            memory_mask=mask,
        )

        return {
            "logits": logits,
            "frame_nodes": frame_nodes,
            "frame_mask": mask,
            "attn_weights": attn_weights,
            "attended": attended,
            "text_repr": text_repr,
        }

    def counterfactual_loss(
        self,
        out: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        topk: int = 4,
        margin: float = 0.5,
        suff_weight: float = 1.0,
        erase_weight: float = 1.0,
        entropy_weight: float = 0.01,
    ):
        logits = out["logits"]
        frame_nodes = out["frame_nodes"]
        frame_mask = out["frame_mask"]
        attn = out["attn_weights"]
        text_repr = out["text_repr"]

        B, T = frame_mask.shape
        device = frame_nodes.device
        batch_idx = torch.arange(B, device=device)

        # Attention for the correct answer only: [B, T]
        correct_attn = attn[batch_idx, labels]
        correct_attn = correct_attn.masked_fill(~frame_mask, -1e4)

        k = min(topk, T)
        top_indices = torch.topk(correct_attn, k=k, dim=-1).indices

        top_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
        top_mask.scatter_(1, top_indices, True)
        top_mask = top_mask & frame_mask

        erased_mask = frame_mask & (~top_mask)

        # If a sequence is too short, guarantee erased has at least one valid token.
        empty_erased = erased_mask.sum(dim=1) == 0
        if empty_erased.any():
            erased_mask[empty_erased] = frame_mask[empty_erased]

        # Sufficiency: top-k evidence alone should predict the answer.
        suff_logits, _, _ = self._score_from_memory(
            text_repr=text_repr,
            memory_nodes=frame_nodes,
            memory_mask=top_mask,
        )
        suff_loss = F.cross_entropy(suff_logits, labels)

        # Erasure: removing top-k evidence should reduce correct-answer score.
        erased_logits, _, _ = self._score_from_memory(
            text_repr=text_repr,
            memory_nodes=frame_nodes,
            memory_mask=erased_mask,
        )

        normal_correct = logits[batch_idx, labels].detach()
        erased_correct = erased_logits[batch_idx, labels]
        erase_loss = F.relu(erased_correct - normal_correct + margin).mean()

        # Sparsity: lower normalized entropy for correct-answer attention.
        p = attn[batch_idx, labels].clamp(min=1e-8)
        p = p * frame_mask.float()
        p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        entropy = -(p * torch.log(p.clamp(min=1e-8))).sum(dim=-1)
        norm_entropy = entropy / torch.log(frame_mask.sum(dim=-1).float().clamp(min=2.0))
        entropy_loss = norm_entropy.mean()

        total = (
            suff_weight * suff_loss
            + erase_weight * erase_loss
            + entropy_weight * entropy_loss
        )

        return {
            "cf_loss": total,
            "suff_loss": suff_loss,
            "erase_loss": erase_loss,
            "entropy_loss": entropy_loss,
        }


# -----------------------------
# Event Segmenters
# -----------------------------

class FixedEventSegmenter(nn.Module):
    """
    Uniform event segmentation baseline.
    Splits T frame features into max_events uniform temporal chunks.
    """

    def __init__(self, max_events: int):
        super().__init__()
        self.max_events = max_events

    def forward(self, features: torch.Tensor, mask: torch.Tensor):
        B, T, D = features.shape
        device = features.device

        event_features = torch.zeros(B, self.max_events, D, device=device)
        event_mask = torch.zeros(B, self.max_events, dtype=torch.bool, device=device)

        lengths = mask.sum(dim=1)

        for b in range(B):
            valid_T = int(lengths[b].item())
            if valid_T <= 0:
                continue

            x = features[b, :valid_T]
            num_events = min(self.max_events, valid_T)
            boundaries = torch.linspace(0, valid_T, steps=num_events + 1).long().tolist()

            for e in range(num_events):
                s = boundaries[e]
                t = boundaries[e + 1]
                if t <= s:
                    t = min(s + 1, valid_T)

                event_features[b, e] = x[s:t].mean(dim=0)
                event_mask[b, e] = True

        return event_features, event_mask


class AdaptiveEventSegmenter(nn.Module):
    """
    Adaptive event segmentation based on visual change points.

    Steps:
    1. Compute cosine distance between consecutive frame features.
    2. Select top-k change points as event boundaries.
    3. Pool frames between boundaries into event nodes.
    """

    def __init__(self, max_events: int):
        super().__init__()
        self.max_events = max_events

    def forward(self, features: torch.Tensor, mask: torch.Tensor):
        B, T, D = features.shape
        device = features.device

        event_features = torch.zeros(B, self.max_events, D, device=device)
        event_mask = torch.zeros(B, self.max_events, dtype=torch.bool, device=device)

        lengths = mask.sum(dim=1)

        for b in range(B):
            valid_T = int(lengths[b].item())
            if valid_T <= 0:
                continue

            x = features[b, :valid_T]

            if valid_T == 1:
                event_features[b, 0] = x[0]
                event_mask[b, 0] = True
                continue

            x_norm = F.normalize(x, dim=-1)
            sim = (x_norm[:-1] * x_norm[1:]).sum(dim=-1)
            change = 1.0 - sim

            num_events = min(self.max_events, valid_T)
            num_boundaries = max(0, num_events - 1)

            if num_boundaries > 0:
                topk = torch.topk(change, k=min(num_boundaries, change.numel())).indices + 1
                boundaries = torch.sort(topk).values.tolist()
            else:
                boundaries = []

            cuts = [0] + boundaries + [valid_T]

            clean_cuts = [cuts[0]]
            for c in cuts[1:]:
                if c > clean_cuts[-1]:
                    clean_cuts.append(c)
            cuts = clean_cuts

            e_idx = 0
            for s, t in zip(cuts[:-1], cuts[1:]):
                if e_idx >= self.max_events:
                    break
                if t <= s:
                    continue

                event_features[b, e_idx] = x[s:t].mean(dim=0)
                event_mask[b, e_idx] = True
                e_idx += 1

        return event_features, event_mask


# -----------------------------
# Event QA Attention Models
# -----------------------------

class _BaseEventQAModel(nn.Module):
    def __init__(self, cfg: Config, segmenter: nn.Module):
        super().__init__()

        self.text_encoder = FrozenCLIPTextEncoder(model_name=cfg.text_model_name)
        self.segmenter = segmenter

        self.node_proj = nn.Sequential(
            nn.Linear(cfg.feature_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=4,
            dim_feedforward=cfg.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )

        self.event_reasoner = nn.TransformerEncoder(enc_layer, num_layers=1)

        self.query_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.key_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.value_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

        self.scorer = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        choice_texts: List[List[str]],
        device: str,
    ):
        event_feats, event_mask = self.segmenter(features, mask)
        nodes = self.node_proj(event_feats)
        nodes = self.event_reasoner(nodes, src_key_padding_mask=~event_mask)

        text_raw = self.text_encoder(choice_texts, device=device)
        text_repr = self.text_proj(text_raw)

        B, C, H = text_repr.shape

        queries = self.query_proj(text_repr)
        keys = self.key_proj(nodes)
        values = self.value_proj(nodes)

        attn_logits = torch.einsum("bch,beh->bce", queries, keys) / (H ** 0.5)
        attn_logits = attn_logits.masked_fill(~event_mask.unsqueeze(1), -1e4)
        attn_weights = torch.softmax(attn_logits, dim=-1)

        attended = torch.einsum("bce,beh->bch", attn_weights, values)

        pair = torch.cat(
            [
                attended,
                text_repr,
                attended * text_repr,
                torch.abs(attended - text_repr),
            ],
            dim=-1,
        )

        logits = self.scorer(pair).squeeze(-1)

        return {
            "logits": logits,
            "event_mask": event_mask,
            "nodes": nodes,
            "attn_weights": attn_weights,
            "attended": attended,
            "text_repr": text_repr,
        }


class EGMFixedQuestionAnswerAttentionModel(_BaseEventQAModel):
    def __init__(self, cfg: Config):
        super().__init__(cfg, segmenter=FixedEventSegmenter(cfg.max_events))


class EGMAdaptiveQuestionAnswerAttentionModel(_BaseEventQAModel):
    def __init__(self, cfg: Config):
        super().__init__(cfg, segmenter=AdaptiveEventSegmenter(cfg.max_events))


# -----------------------------
# Hybrid Frame-Event Model
# -----------------------------

class EGMHybridFrameEventQuestionAnswerAttentionModel(nn.Module):
    """
    Hybrid Frame-Event QA Attention.
    Kept for ablation only; earlier runs suggested this can overfit.
    """

    def __init__(self, cfg: Config):
        super().__init__()

        self.text_encoder = FrozenCLIPTextEncoder(model_name=cfg.text_model_name)
        self.segmenter = AdaptiveEventSegmenter(cfg.max_events)

        self.frame_proj = nn.Sequential(
            nn.Linear(cfg.feature_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        frame_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=4,
            dim_feedforward=cfg.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.frame_reasoner = nn.TransformerEncoder(frame_layer, num_layers=1)

        self.event_proj = nn.Sequential(
            nn.Linear(cfg.feature_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        event_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim,
            nhead=4,
            dim_feedforward=cfg.hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.event_reasoner = nn.TransformerEncoder(event_layer, num_layers=1)

        self.text_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(cfg.hidden_dim),
        )

        self.frame_query_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.frame_key_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.frame_value_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

        self.event_query_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.event_key_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.event_value_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

        fusion_dim = cfg.hidden_dim * 6
        self.scorer = nn.Sequential(
            nn.Linear(fusion_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def _qa_attention(
        self,
        text_repr: torch.Tensor,
        memory_nodes: torch.Tensor,
        memory_mask: torch.Tensor,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
    ):
        B, C, H = text_repr.shape

        queries = q_proj(text_repr)
        keys = k_proj(memory_nodes)
        values = v_proj(memory_nodes)

        attn_logits = torch.einsum("bch,bmh->bcm", queries, keys) / (H ** 0.5)
        attn_logits = attn_logits.masked_fill(~memory_mask.unsqueeze(1), -1e4)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        attended = torch.einsum("bcm,bmh->bch", attn_weights, values)

        return attended, attn_weights

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        choice_texts: List[List[str]],
        device: str,
    ):
        text_raw = self.text_encoder(choice_texts, device=device)
        text_repr = self.text_proj(text_raw)

        frame_nodes = self.frame_proj(features)
        frame_nodes = self.frame_reasoner(frame_nodes, src_key_padding_mask=~mask)

        frame_attended, frame_attn = self._qa_attention(
            text_repr=text_repr,
            memory_nodes=frame_nodes,
            memory_mask=mask,
            q_proj=self.frame_query_proj,
            k_proj=self.frame_key_proj,
            v_proj=self.frame_value_proj,
        )

        event_feats, event_mask = self.segmenter(features, mask)
        event_nodes = self.event_proj(event_feats)
        event_nodes = self.event_reasoner(event_nodes, src_key_padding_mask=~event_mask)

        event_attended, event_attn = self._qa_attention(
            text_repr=text_repr,
            memory_nodes=event_nodes,
            memory_mask=event_mask,
            q_proj=self.event_query_proj,
            k_proj=self.event_key_proj,
            v_proj=self.event_value_proj,
        )

        pair = torch.cat(
            [
                frame_attended,
                event_attended,
                text_repr,
                frame_attended * text_repr,
                event_attended * text_repr,
                torch.abs(frame_attended - event_attended),
            ],
            dim=-1,
        )

        logits = self.scorer(pair).squeeze(-1)

        return {
            "logits": logits,
            "frame_attn": frame_attn,
            "event_attn": event_attn,
            "event_mask": event_mask,
            "frame_nodes": frame_nodes,
            "event_nodes": event_nodes,
        }


# -----------------------------
# Losses
# -----------------------------

def choice_contrastive_loss(
    attended: torch.Tensor,
    text_repr: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
):
    """
    attended: [B, 4, H]
    text_repr: [B, 4, H]
    labels: [B]
    """

    attended = F.normalize(attended, dim=-1)
    text_repr = F.normalize(text_repr, dim=-1)

    similarity = (attended * text_repr).sum(dim=-1) / temperature
    return F.cross_entropy(similarity, labels)


# -----------------------------
# Train / Eval
# -----------------------------

def train_one_epoch(model, loader, optimizer, cfg: Config):
    model.train()
    if getattr(model, "backbone_frozen", False):
        model.frame_proj.eval()
        model.frame_reasoner.eval()
        model.text_proj.eval()
        model.global_scorer.eval()


    if hasattr(model, "text_encoder"):
        model.text_encoder.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    total_contrastive_loss = 0.0
    total_cf_loss = 0.0
    total_suff_loss = 0.0
    total_erase_loss = 0.0
    total_entropy_loss = 0.0

    for batch in tqdm(loader, desc="train", leave=False):
        features = batch["features"].to(cfg.device)
        mask = batch["mask"].to(cfg.device)
        labels = batch["labels"].to(cfg.device)
        choice_texts = batch["choice_texts"]

        out = model(features, mask, choice_texts, cfg.device)
        logits = out["logits"]

        task_loss = F.cross_entropy(logits, labels)

        contrastive_loss = torch.tensor(0.0, device=cfg.device)
        if (
            cfg.contrastive_weight > 0
            and "attended" in out
            and "text_repr" in out
        ):
            contrastive_loss = choice_contrastive_loss(
                attended=out["attended"],
                text_repr=out["text_repr"],
                labels=labels,
                temperature=cfg.contrastive_temp,
            )

        cf_loss = torch.tensor(0.0, device=cfg.device)
        suff_loss = torch.tensor(0.0, device=cfg.device)
        erase_loss = torch.tensor(0.0, device=cfg.device)
        entropy_loss = torch.tensor(0.0, device=cfg.device)

        if cfg.cf_weight > 0 and hasattr(model, "counterfactual_loss"):
            cf_out = model.counterfactual_loss(
                out=out,
                labels=labels,
                topk=cfg.cf_topk,
                margin=cfg.cf_margin,
                suff_weight=cfg.cf_suff_weight,
                erase_weight=cfg.cf_erase_weight,
                entropy_weight=cfg.cf_entropy_weight,
            )

            cf_loss = cf_out["cf_loss"]
            suff_loss = cf_out["suff_loss"]
            erase_loss = cf_out["erase_loss"]
            entropy_loss = cf_out["entropy_loss"]

        loss = (
            task_loss
            + cfg.contrastive_weight * contrastive_loss
            + cfg.cf_weight * cf_loss
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=-1) == labels).sum().item()
        total_count += bs

        total_contrastive_loss += contrastive_loss.item() * bs
        total_cf_loss += cf_loss.item() * bs
        total_suff_loss += suff_loss.item() * bs
        total_erase_loss += erase_loss.item() * bs
        total_entropy_loss += entropy_loss.item() * bs

    return {
        "loss": total_loss / max(total_count, 1),
        "acc": total_correct / max(total_count, 1),
        "contrastive_loss": total_contrastive_loss / max(total_count, 1),
        "cf_loss": total_cf_loss / max(total_count, 1),
        "suff_loss": total_suff_loss / max(total_count, 1),
        "erase_loss": total_erase_loss / max(total_count, 1),
        "entropy_loss": total_entropy_loss / max(total_count, 1),
    }


@torch.no_grad()
def evaluate(model, loader, cfg: Config):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    type_stats = {}

    for batch in tqdm(loader, desc="eval", leave=False):
        features = batch["features"].to(cfg.device)
        mask = batch["mask"].to(cfg.device)
        labels = batch["labels"].to(cfg.device)
        choice_texts = batch["choice_texts"]
        qtypes = batch["question_types"]

        out = model(features, mask, choice_texts, cfg.device)
        logits = out["logits"]
        loss = F.cross_entropy(logits, labels)
        preds = logits.argmax(dim=-1)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_correct += (preds == labels).sum().item()
        total_count += bs

        for qt, pred, lab in zip(qtypes, preds.cpu(), labels.cpu()):
            if qt not in type_stats:
                type_stats[qt] = {"correct": 0, "total": 0}

            type_stats[qt]["correct"] += int(pred.item() == lab.item())
            type_stats[qt]["total"] += 1

    metrics = {
        "loss": total_loss / max(total_count, 1),
        "acc": total_correct / max(total_count, 1),
        "type_acc": {},
    }

    for qt, stats in type_stats.items():
        metrics["type_acc"][qt] = stats["correct"] / max(stats["total"], 1)

    return metrics


# -----------------------------
# Pretraining helpers
# -----------------------------

def load_frame_transformer_into_residual(model: nn.Module, ckpt_path: str, device: str):
    """
    Load a trained STARQAModel(frame_transformer) checkpoint into
    ResidualEvidenceRetrievalTransformer.

    Source checkpoint keys:
      video_encoder.proj.*                  -> frame_proj.*
      video_encoder.temporal_encoder.*      -> frame_reasoner.*
      text_proj.*                           -> text_proj.*
      scorer.*                              -> global_scorer.*

    Frozen CLIP text encoder weights are not remapped; the residual model
    already initializes its own FrozenCLIPTextEncoder with cfg.text_model_name.
    """
    print(f"Loading frame-transformer checkpoint into residual model: {ckpt_path}")
    src = torch.load(ckpt_path, map_location=device)

    mapped = {}
    for k, v in src.items():
        if k.startswith("video_encoder.proj."):
            new_k = k.replace("video_encoder.proj.", "frame_proj.")
            mapped[new_k] = v
        elif k.startswith("video_encoder.temporal_encoder."):
            new_k = k.replace("video_encoder.temporal_encoder.", "frame_reasoner.")
            mapped[new_k] = v
        elif k.startswith("text_proj."):
            mapped[k] = v
        elif k.startswith("scorer."):
            new_k = k.replace("scorer.", "global_scorer.")
            mapped[new_k] = v

    missing, unexpected = model.load_state_dict(mapped, strict=False)

    print(f"Loaded mapped tensors: {len(mapped)}")
    print(f"Missing keys after partial load: {len(missing)}")
    print(f"Unexpected keys after partial load: {len(unexpected)}")


def freeze_residual_backbone(model: nn.Module):
    """
    Freeze the pretrained global frame-transformer path so only the evidence
    retrieval branch and gate learn residual corrections.
    """
    freeze_modules = [
        "frame_proj",
        "frame_reasoner",
        "text_proj",
        "global_scorer",
    ]

    for name, module in model.named_children():
        if name in freeze_modules:
            for p in module.parameters():
                p.requires_grad = False

    # CLIP text encoder is frozen by construction, but keep this explicit.
    if hasattr(model, "text_encoder"):
        for p in model.text_encoder.parameters():
            p.requires_grad = False
    model.backbone_frozen = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Frozen pretrained backbone. Trainable params: {trainable:,} / {total:,}")


# -----------------------------
# Main Runner
# -----------------------------

def build_model(args, cfg: Config):
    if args.model == "text_only":
        return TextOnlyQAModel(cfg).to(cfg.device)

    if args.model == "baseline":
        return STARQAModel(cfg, model_type="baseline").to(cfg.device)

    if args.model == "frame_transformer":
        return STARQAModel(cfg, model_type="frame_transformer").to(cfg.device)

    if args.model == "frame_qa_attention":
        return FrameQuestionAnswerAttentionModel(cfg).to(cfg.device)

    if args.model == "residual_evidence_transformer":
        return ResidualEvidenceRetrievalTransformer(cfg).to(cfg.device)

    if args.model == "frame_counterfactual_retrieval":
        return CounterfactualFrameEvidenceRetrievalModel(cfg).to(cfg.device)

    if args.model == "egm_fixed_qa_attention":
        return EGMFixedQuestionAnswerAttentionModel(cfg).to(cfg.device)

    if args.model == "egm_adaptive_qa_attention":
        return EGMAdaptiveQuestionAnswerAttentionModel(cfg).to(cfg.device)

    if args.model == "egm_hybrid_frame_event_qa_attention":
        return EGMHybridFrameEventQuestionAnswerAttentionModel(cfg).to(cfg.device)

    raise ValueError(f"Unknown model: {args.model}")


def run(args):
    set_seed(args.seed)

    cfg = Config(
        feature_dim=args.feature_dim,
        text_dim=args.text_dim,
        hidden_dim=args.hidden_dim,
        max_events=args.max_events,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        num_workers=args.num_workers,
        seed=args.seed,
        text_model_name=args.text_model_name,
        contrastive_weight=args.contrastive_weight,
        contrastive_temp=args.contrastive_temp,
        cf_weight=args.cf_weight,
        cf_topk=args.cf_topk,
        cf_margin=args.cf_margin,
        cf_suff_weight=args.cf_suff_weight,
        cf_erase_weight=args.cf_erase_weight,
        cf_entropy_weight=args.cf_entropy_weight,
        evidence_gate_init=args.evidence_gate_init,
    )

    if cfg.device == "cpu" and torch.backends.mps.is_available():
        cfg.device = "mps"

    print(f"Device: {cfg.device}")
    print(f"Model: {args.model}")
    print(f"Seed: {args.seed}")
    print(f"Feature dim: {cfg.feature_dim}")
    print(f"Text dim: {cfg.text_dim}")
    print(f"Text model: {cfg.text_model_name}")
    print(f"LR: {cfg.lr}")
    print(f"Weight decay: {args.weight_decay}")
    print(f"Contrastive weight: {cfg.contrastive_weight}")
    print(f"CF weight: {cfg.cf_weight}")

    train_ds = STARFeatureQADataset(args.train_manifest)
    val_ds = STARFeatureQADataset(args.val_manifest)

    print(f"Train samples with features: {len(train_ds)}")
    print(f"Val samples with features: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_star,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_star,
    )

    model = build_model(args, cfg)

    if args.model == "residual_evidence_transformer" and args.pretrained_frame_ckpt:
        load_frame_transformer_into_residual(
            model=model,
            ckpt_path=args.pretrained_frame_ckpt,
            device=cfg.device,
        )

        if args.freeze_pretrained_backbone:
            freeze_residual_backbone(model)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=args.weight_decay,
    )

    os.makedirs("checkpoints", exist_ok=True)

    train_name = os.path.basename(args.train_manifest).replace(".jsonl", "")
    val_name = os.path.basename(args.val_manifest).replace(".jsonl", "")
    text_name = safe_name(args.text_model_name)

    best_val_acc = -1.0

    for epoch in range(1, cfg.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, cfg)
        val_metrics = evaluate(model, val_loader, cfg)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_metrics['loss']:.4f} acc {train_metrics['acc']:.4f} "
            f"contrast {train_metrics.get('contrastive_loss', 0.0):.4f} "
            f"cf {train_metrics.get('cf_loss', 0.0):.4f} "
            f"suff {train_metrics.get('suff_loss', 0.0):.4f} "
            f"erase {train_metrics.get('erase_loss', 0.0):.4f} "
            f"entropy {train_metrics.get('entropy_loss', 0.0):.4f} | "
            f"val loss {val_metrics['loss']:.4f} acc {val_metrics['acc']:.4f}"
        )

        if val_metrics["type_acc"]:
            type_str = " | ".join(
                [f"{k}: {v:.3f}" for k, v in sorted(val_metrics["type_acc"].items())]
            )
            print(f"  val type acc -> {type_str}")
        if args.save_all_epochs:
            epoch_ckpt_path = (
        f"checkpoints/{args.model}"
        f"__train-{train_name}"
        f"__val-{val_name}"
        f"__seed-{args.seed}"
        f"__events-{args.max_events}"
        f"__fdim-{args.feature_dim}"
        f"__tdim-{args.text_dim}"
        f"__text-{text_name}"
        f"__epoch-{epoch:03d}"
        f"__lr-{args.lr}"
        f"__wd-{args.weight_decay}"
        f".pt")
            torch.save(model.state_dict(), epoch_ckpt_path)
            print(f"  saved epoch checkpoint: {epoch_ckpt_path}")
            if val_metrics["acc"] > best_val_acc:
                best_val_acc = val_metrics["acc"]

            ckpt_path = (
                f"checkpoints/{args.model}"
                f"__train-{train_name}"
                f"__val-{val_name}"
                f"__seed-{args.seed}"
                f"__events-{args.max_events}"
                f"__fdim-{args.feature_dim}"
                f"__tdim-{args.text_dim}"
                f"__text-{text_name}"
                f"__clw-{args.contrastive_weight}"
                f"__cfw-{args.cf_weight}"
                f"__topk-{args.cf_topk}"
                f"__pretrained-{bool(args.pretrained_frame_ckpt)}"
                f"__freeze-{args.freeze_pretrained_backbone}"
                f"__gate-{args.evidence_gate_init}"
                f"__best.pt"
)

            torch.save(model.state_dict(), ckpt_path)
            print(f"  saved best checkpoint: {ckpt_path}")

    print(f"Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=[
            "text_only",
            "baseline",
            "frame_transformer",
            "frame_qa_attention",
            "residual_evidence_transformer",
            "frame_counterfactual_retrieval",
            "egm_fixed_qa_attention",
            "egm_adaptive_qa_attention",
            "egm_hybrid_frame_event_qa_attention",
        ],
        required=True,
    )

    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--val_manifest", required=True)

    parser.add_argument("--feature_dim", type=int, default=512)
    parser.add_argument("--text_dim", type=int, default=512)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--max_events", type=int, default=32)

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--text_model_name", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--pretrained_frame_ckpt", type=str, default="")
    parser.add_argument("--freeze_pretrained_backbone", action="store_true")
    parser.add_argument("--evidence_gate_init", type=float, default=-3.0)

    parser.add_argument("--contrastive_weight", type=float, default=0.0)
    parser.add_argument("--contrastive_temp", type=float, default=0.07)

    parser.add_argument("--cf_weight", type=float, default=0.0)
    parser.add_argument("--cf_topk", type=int, default=4)
    parser.add_argument("--cf_margin", type=float, default=0.5)
    parser.add_argument("--cf_suff_weight", type=float, default=1.0)
    parser.add_argument("--cf_erase_weight", type=float, default=1.0)
    parser.add_argument("--cf_entropy_weight", type=float, default=0.01)
    parser.add_argument("--save_all_epochs", action="store_true")
    args = parser.parse_args()
    run(args)
