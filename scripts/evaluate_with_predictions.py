import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
sys.path.append(".")

from models.egm_star_mvp import (
    Config,
    STARFeatureQADataset,
    collate_star,
    STARQAModel,
    EGMAdaptiveQuestionAnswerAttentionModel,
    set_seed,
)


@torch.no_grad()
def evaluate_and_save(model, loader, cfg, output_csv):
    model.eval()

    rows_out = []

    total = 0
    correct = 0
    type_stats = {}

    for batch in tqdm(loader, desc="eval"):
        features = batch["features"].to(cfg.device)
        mask = batch["mask"].to(cfg.device)
        labels = batch["labels"].to(cfg.device)
        choice_texts = batch["choice_texts"]
        question_ids = batch["question_ids"]
        question_types = batch["question_types"]

        out = model(features, mask, choice_texts, cfg.device)
        logits = out["logits"]

        probs = F.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        for i in range(labels.size(0)):
            qid = question_ids[i]
            qtype = question_types[i]
            label = int(labels[i].item())
            pred = int(preds[i].item())
            is_correct = int(label == pred)

            total += 1
            correct += is_correct

            if qtype not in type_stats:
                type_stats[qtype] = {"correct": 0, "total": 0}

            type_stats[qtype]["correct"] += is_correct
            type_stats[qtype]["total"] += 1

            rows_out.append({
                "question_id": qid,
                "question_type": qtype,
                "label": label,
                "prediction": pred,
                "correct": is_correct,
                "prob_0": float(probs[i, 0].item()),
                "prob_1": float(probs[i, 1].item()),
                "prob_2": float(probs[i, 2].item()),
                "prob_3": float(probs[i, 3].item()),
            })

    acc = correct / max(total, 1)

    print(f"\nOverall accuracy: {acc:.4f}")
    print("\nQuestion-type accuracy:")

    for qtype, stats in sorted(type_stats.items()):
        type_acc = stats["correct"] / max(stats["total"], 1)
        print(f"{qtype}: {type_acc:.4f} ({stats['correct']}/{stats['total']})")

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows_out[0].keys())
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"\nSaved predictions to: {output_csv}")


def load_model(args, cfg):
    if args.model == "baseline":
        model = STARQAModel(cfg, model_type="baseline").to(cfg.device)

    elif args.model == "frame_transformer":
        model = STARQAModel(cfg, model_type="frame_transformer").to(cfg.device)

    elif args.model == "egm_adaptive_qa_attention":
        model = EGMAdaptiveQuestionAnswerAttentionModel(cfg).to(cfg.device)

    else:
        raise ValueError(f"Unknown model: {args.model}")

    state = torch.load(args.checkpoint, map_location=cfg.device)
    model.load_state_dict(state)

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=[
        "baseline",
        "frame_transformer",
        "egm_adaptive_qa_attention",
    ])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_csv", required=True)

    parser.add_argument("--feature_dim", type=int, default=512)
    parser.add_argument("--text_dim", type=int, default=512)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--max_events", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text_model_name", type=str, default="openai/clip-vit-base-patch32")

    args = parser.parse_args()

    set_seed(args.seed)

    cfg = Config(
        feature_dim=args.feature_dim,
        text_dim=args.text_dim,
        hidden_dim=args.hidden_dim,
        max_events=args.max_events,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        text_model_name=args.text_model_name,
    )

    if cfg.device == "cpu" and torch.backends.mps.is_available():
        cfg.device = "mps"

    print(f"Device: {cfg.device}")
    print(f"Model: {args.model}")
    print(f"Checkpoint: {args.checkpoint}")

    ds = STARFeatureQADataset(args.manifest)
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_star,
    )

    model = load_model(args, cfg)
    evaluate_and_save(model, loader, cfg, args.output_csv)


if __name__ == "__main__":
    main()