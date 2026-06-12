import argparse
from pathlib import Path

import pandas as pd


def summarize_one(path, seed_name):
    df = pd.read_csv(path)

    adaptive_correct = "correct_adaptive"
    frame_correct = "correct_frame"

    rows = []

    # Overall
    rows.append({
        "seed": seed_name,
        "question_type": "Overall",
        "n": len(df),
        "adaptive_acc": df[adaptive_correct].mean(),
        "frame_acc": df[frame_correct].mean(),
        "adaptive_minus_frame": df[adaptive_correct].mean() - df[frame_correct].mean(),
        "adaptive_correct_frame_wrong": ((df[adaptive_correct] == 1) & (df[frame_correct] == 0)).sum(),
        "frame_correct_adaptive_wrong": ((df[adaptive_correct] == 0) & (df[frame_correct] == 1)).sum(),
    })

    # By question type
    for qtype, g in df.groupby("question_type"):
        rows.append({
            "seed": seed_name,
            "question_type": qtype,
            "n": len(g),
            "adaptive_acc": g[adaptive_correct].mean(),
            "frame_acc": g[frame_correct].mean(),
            "adaptive_minus_frame": g[adaptive_correct].mean() - g[frame_correct].mean(),
            "adaptive_correct_frame_wrong": ((g[adaptive_correct] == 1) & (g[frame_correct] == 0)).sum(),
            "frame_correct_adaptive_wrong": ((g[adaptive_correct] == 0) & (g[frame_correct] == 1)).sum(),
        })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed42", required=True)
    parser.add_argument("--seed7", required=True)
    parser.add_argument("--seed99", required=True)
    parser.add_argument("--output_csv", default="results/summary_adaptive_vs_frame.csv")
    args = parser.parse_args()

    all_rows = []

    all_rows.append(summarize_one(args.seed42, "42"))
    all_rows.append(summarize_one(args.seed7, "7"))
    all_rows.append(summarize_one(args.seed99, "99"))

    summary = pd.concat(all_rows, ignore_index=True)

    # Mean across seeds for each question type
    mean_rows = []

    for qtype, g in summary.groupby("question_type"):
        mean_rows.append({
            "seed": "mean",
            "question_type": qtype,
            "n": int(g["n"].sum()),
            "adaptive_acc": g["adaptive_acc"].mean(),
            "frame_acc": g["frame_acc"].mean(),
            "adaptive_minus_frame": g["adaptive_minus_frame"].mean(),
            "adaptive_correct_frame_wrong": int(g["adaptive_correct_frame_wrong"].sum()),
            "frame_correct_adaptive_wrong": int(g["frame_correct_adaptive_wrong"].sum()),
        })

    mean_df = pd.DataFrame(mean_rows)

    final = pd.concat([summary, mean_df], ignore_index=True)

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.output_csv, index=False)

    print("\n=== Per-seed and mean summary ===")
    print(final.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nSaved summary to: {args.output_csv}")

    print("\n=== Mean rows only ===")
    print(
        mean_df.sort_values("question_type")
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )


if __name__ == "__main__":
    main()