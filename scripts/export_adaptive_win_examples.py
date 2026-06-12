import argparse
import json
from pathlib import Path

import pandas as pd


def load_manifest(manifest_path):
    rows = []
    with open(manifest_path, "r") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison_csv", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--top_k_per_type", type=int, default=10)
    args = parser.parse_args()

    comp = pd.read_csv(args.comparison_csv)

    # keep only cases where adaptive is correct and frame is wrong
    wins = comp[
        (comp["correct_adaptive"] == 1) &
        (comp["correct_frame"] == 0)
    ].copy()

    # confidence margin from adaptive prediction csv columns
    prob_cols = [c for c in wins.columns if c.startswith("prob_") and c.endswith("_adaptive")]
    if len(prob_cols) == 4:
        def get_margin(row):
            probs = [row[c] for c in prob_cols]
            probs_sorted = sorted(probs, reverse=True)
            return probs_sorted[0] - probs_sorted[1]
        wins["confidence_margin"] = wins.apply(get_margin, axis=1)
    else:
        wins["confidence_margin"] = 0.0

    manifest_rows = load_manifest(args.manifest)
    manifest_map = {row["question_id"]: row for row in manifest_rows}

    selected = []

    for qtype, group in wins.groupby("question_type"):
        group = group.sort_values("confidence_margin", ascending=False).head(args.top_k_per_type)

        for _, row in group.iterrows():
            qid = row["question_id"]
            if qid not in manifest_map:
                continue

            item = manifest_map[qid]

            selected.append({
                "question_id": qid,
                "question_type": row["question_type"],
                "question": item["question"],
                "choices": [
                    c["choice"] if isinstance(c, dict) else c
                    for c in item["choices"]
                ],
                "label": int(row["label"]),
                "adaptive_prediction": int(row["prediction_adaptive"]),
                "frame_prediction": int(row["prediction_frame"]),
                "adaptive_correct": int(row["correct_adaptive"]),
                "frame_correct": int(row["correct_frame"]),
                "confidence_margin": float(row["confidence_margin"]),
                "video_id": item.get("video_id", ""),
                "start": item.get("start", None),
                "end": item.get("end", None),
            })

    out_csv = Path(args.output_csv)
    out_json = Path(args.output_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(selected).to_csv(out_csv, index=False)

    with open(out_json, "w") as f:
        json.dump(selected, f, indent=2)

    print(f"Saved CSV: {out_csv}")
    print(f"Saved JSON: {out_json}")
    print(f"Selected examples: {len(selected)}")


if __name__ == "__main__":
    main()