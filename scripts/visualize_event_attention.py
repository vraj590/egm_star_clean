import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader

import sys
sys.path.append(".")

from models.egm_star_mvp import (
    Config,
    collate_star,
    EGMAdaptiveQuestionAnswerAttentionModel,
    set_seed,
)


class SelectedSTARExamples(Dataset):
    def __init__(self, manifest_path, selected_json):
        with open(manifest_path, "r") as f:
            rows = [json.loads(line) for line in f]

        with open(selected_json, "r") as f:
            selected = json.load(f)

        selected_ids = set(x["question_id"] for x in selected)

        self.rows = [r for r in rows if r["question_id"] in selected_ids]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        feature_path = Path("data/star/features") / f"{row['question_id']}.pt"
        features = torch.load(feature_path)

        choices = [
            c["choice"] if isinstance(c, dict) else c
            for c in row["choices"]
      ]

        return {
            "question_id": row["question_id"],
            "question_type": row["question_id"].split("_")[0],
            "question": row["question"],
            "features": features,
            "label": int(row["label"]),
            "choice_texts": [f"Question: {row['question']} Answer: {choice}" for choice in choices],
            "raw_choices": choices,
    }


def collate_selected(batch):
    max_len = max(x["features"].shape[0] for x in batch)
    feat_dim = batch[0]["features"].shape[1]

    feats = torch.zeros(len(batch), max_len, feat_dim)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)

    for i, item in enumerate(batch):
        n = item["features"].shape[0]
        feats[i, :n] = item["features"]
        mask[i, :n] = 1

    return {
        "question_ids": [x["question_id"] for x in batch],
        "question_types": [x["question_type"] for x in batch],
        "questions": [x["question"] for x in batch],
        "features": feats,
        "mask": mask,
        "labels": torch.tensor([x["label"] for x in batch], dtype=torch.long),
        "choice_texts": [x["choice_texts"] for x in batch],
        "raw_choices": [x["raw_choices"] for x in batch],
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--selected_json", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_events", type=int, default=32)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--feature_dim", type=int, default=512)
    parser.add_argument("--text_dim", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    set_seed(args.seed)

    cfg = Config(
        feature_dim=args.feature_dim,
        text_dim=args.text_dim,
        hidden_dim=args.hidden_dim,
        max_events=args.max_events,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    if cfg.device == "cpu" and torch.backends.mps.is_available():
        cfg.device = "mps"

    ds = SelectedSTARExamples(args.manifest, args.selected_json)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_selected)

    model = EGMAdaptiveQuestionAnswerAttentionModel(cfg).to(cfg.device)
    state = torch.load(args.checkpoint, map_location=cfg.device)
    model.load_state_dict(state)
    model.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []

    for batch in dl:
        features = batch["features"].to(cfg.device)
        mask = batch["mask"].to(cfg.device)
        labels = batch["labels"].to(cfg.device)
        choice_texts = batch["choice_texts"]

        out = model(features, mask, choice_texts, cfg.device)

        logits = out["logits"]
        preds = logits.argmax(dim=-1)

        attn = out["attn_weights"]      # expected [B, 4, E]
        event_mask = out["event_mask"]  # expected [B, E]

        for i in range(features.size(0)):
            qid = batch["question_ids"][i]
            qtype = batch["question_types"][i]
            question = batch["questions"][i]
            raw_choices = batch["raw_choices"][i]
            label = int(labels[i].item())
            pred = int(preds[i].item())

            valid_events = int(event_mask[i].sum().item())

            # use attention corresponding to correct label and predicted label
            attn_correct = attn[i, label, :valid_events].detach().cpu().numpy()
            attn_pred = attn[i, pred, :valid_events].detach().cpu().numpy()

            # Plot 1: correct-answer attention
            plt.figure(figsize=(10, 4))
            plt.bar(range(valid_events), attn_correct)
            plt.xlabel("Event index")
            plt.ylabel("Attention weight")
            plt.title(f"{qid} | {qtype} | Correct choice attention")
            plt.tight_layout()
            plt.savefig(out_dir / f"{qid}_correct_attention.png")
            plt.close()

            # Plot 2: predicted-answer attention
            plt.figure(figsize=(10, 4))
            plt.bar(range(valid_events), attn_pred)
            plt.xlabel("Event index")
            plt.ylabel("Attention weight")
            plt.title(f"{qid} | {qtype} | Predicted choice attention")
            plt.tight_layout()
            plt.savefig(out_dir / f"{qid}_pred_attention.png")
            plt.close()

            # Save metadata
            summary.append({
                "question_id": qid,
                "question_type": qtype,
                "question": question,
                "choices": raw_choices,
                "label": label,
                "prediction": pred,
                "correct_choice_text": raw_choices[label],
                "predicted_choice_text": raw_choices[pred],
                "num_events": valid_events,
                "correct_attention_plot": str(out_dir / f"{qid}_correct_attention.png"),
                "pred_attention_plot": str(out_dir / f"{qid}_pred_attention.png"),
            })

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved visualizations to: {out_dir}")
    print(f"Saved summary: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()