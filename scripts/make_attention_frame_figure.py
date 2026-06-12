import argparse
import json
import textwrap
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

import sys
sys.path.append(".")

from models.egm_star_mvp import (
    Config,
    EGMAdaptiveQuestionAnswerAttentionModel,
    set_seed,
)


def normalize_choices(choices):
    return [c["choice"] if isinstance(c, dict) else c for c in choices]


def load_manifest_map(manifest_path):
    rows = []
    with open(manifest_path, "r") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return {r["question_id"]: r for r in rows}


def sample_video_frames(video_path, num_frames=32):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"No frames found: {video_path}")

    indices = torch.linspace(0, total - 1, steps=num_frames).long().tolist()
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            frames.append(None)
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()
    return frames


def adaptive_cuts_from_features(features, max_events):
    """
    Recompute adaptive event boundaries exactly from cached features.
    features: [T, D]
    returns cuts over feature-frame indices.
    """
    T = features.shape[0]

    if T <= 1:
        return [0, T]

    x = F.normalize(features, dim=-1)
    sim = (x[:-1] * x[1:]).sum(dim=-1)
    change = 1.0 - sim

    num_events = min(max_events, T)
    num_boundaries = max(0, num_events - 1)

    if num_boundaries > 0:
        topk = torch.topk(
            change,
            k=min(num_boundaries, change.numel())
        ).indices + 1
        boundaries = torch.sort(topk).values.tolist()
    else:
        boundaries = []

    cuts = [0] + boundaries + [T]

    clean = [cuts[0]]
    for c in cuts[1:]:
        if c > clean[-1]:
            clean.append(c)

    return clean


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--selected_json", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--qid", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_events", type=int, default=32)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    set_seed(args.seed)

    cfg = Config(max_events=args.max_events, seed=args.seed)
    if cfg.device == "cpu" and torch.backends.mps.is_available():
        cfg.device = "mps"

    manifest = load_manifest_map(args.manifest)

    with open(args.selected_json, "r") as f:
        selected = json.load(f)

    selected_map = {x["question_id"]: x for x in selected}

    if args.qid not in manifest:
        raise ValueError(f"{args.qid} not found in manifest")

    if args.qid not in selected_map:
        print(f"Warning: {args.qid} not found in selected_json. Continuing from manifest only.")

    row = manifest[args.qid]

    choices = normalize_choices(row["choices"])
    label = int(row["label"])

    feature_path = Path(row.get("feature_path", f"data/star/features/{args.qid}.pt"))
    clip_path = Path(row.get("clip_path", f"data/star/clips/{args.qid}.mp4"))

    features = torch.load(feature_path).float()  # [T, 512]
    T = features.shape[0]

    choice_texts = [
        f"Question: {row['question']} Answer: {choice}"
        for choice in choices
    ]

    model = EGMAdaptiveQuestionAnswerAttentionModel(cfg).to(cfg.device)
    state = torch.load(args.checkpoint, map_location=cfg.device)
    model.load_state_dict(state)
    model.eval()

    batch_features = features.unsqueeze(0).to(cfg.device)
    mask = torch.ones(1, T, dtype=torch.bool, device=cfg.device)

    out = model(batch_features, mask, [choice_texts], cfg.device)

    logits = out["logits"]
    pred = int(logits.argmax(dim=-1).item())

    attn = out["attn_weights"][0, label].detach().cpu()
    event_mask = out["event_mask"][0].detach().cpu()
    valid_events = int(event_mask.sum().item())

    attn = attn[:valid_events]
    top_vals, top_idxs = torch.topk(attn, k=min(args.top_k, valid_events))

    cuts = adaptive_cuts_from_features(features, args.max_events)
    frames = sample_video_frames(clip_path, num_frames=T)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build figure
    n_cols = len(top_idxs)
    fig = plt.figure(figsize=(4 * n_cols, 8))

    title = (
        f"{args.qid} | {row.get('question_type', args.qid.split('_')[0])}\n"
        f"Q: {row['question']}\n"
        f"Correct: {choices[label]} | Prediction: {choices[pred]}"
    )

    fig.suptitle("\n".join(textwrap.wrap(title, width=120)), fontsize=12)

    # Bar plot
    ax_bar = plt.subplot2grid((2, n_cols), (0, 0), colspan=n_cols)
    ax_bar.bar(range(valid_events), attn.numpy())
    ax_bar.set_xlabel("Temporal memory slot / event index")
    ax_bar.set_ylabel("Attention weight")
    ax_bar.set_title("Correct-answer attention over temporal memory")

    # Frame thumbnails
    for j, event_idx in enumerate(top_idxs.tolist()):
        ax = plt.subplot2grid((2, n_cols), (1, j))

        # event segment over feature-frame indices
        if event_idx + 1 < len(cuts):
            s, e = cuts[event_idx], cuts[event_idx + 1]
        else:
            s, e = event_idx, min(event_idx + 1, T)

        center = max(0, min(T - 1, (s + e - 1) // 2))
        frame = frames[center]

        if frame is not None:
            ax.imshow(frame)

        ax.axis("off")
        ax.set_title(
            f"event {event_idx}\n"
            f"frames {s}-{e-1}\n"
            f"attn={attn[event_idx]:.3f}"
        )

    fig.tight_layout(rect=[0, 0, 1, 0.88])

    out_path = out_dir / f"{args.qid}_paper_attention.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    meta = {
        "question_id": args.qid,
        "question": row["question"],
        "choices": choices,
        "label": label,
        "prediction": pred,
        "correct_answer": choices[label],
        "predicted_answer": choices[pred],
        "top_event_indices": top_idxs.tolist(),
        "top_attention_weights": [float(x) for x in top_vals.tolist()],
        "figure": str(out_path),
    }

    with open(out_dir / f"{args.qid}_paper_attention.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved figure: {out_path}")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()