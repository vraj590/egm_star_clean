import argparse
import pandas as pd
import numpy as np


def get_pred_cols(df, name):
    for prefix in ["pred", "prediction"]:
        col = f"{prefix}_{name}"
        if col in df.columns:
            return col
    if f"{name}_pred" in df.columns:
        return f"{name}_pred"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--n_repeats", type=int, default=100)
    parser.add_argument("--test_frac", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.comparison_csv)

    # Try common column names from compare_predictions.py
    if "adaptive_pred" in df.columns:
        adaptive_pred = df["adaptive_pred"].to_numpy()
    elif "prediction_adaptive" in df.columns:
        adaptive_pred = df["prediction_adaptive"].to_numpy()
    elif "pred_adaptive" in df.columns:
        adaptive_pred = df["pred_adaptive"].to_numpy()
    else:
        adaptive_pred = df["pred_a"].to_numpy() if "pred_a" in df.columns else None

    if "frame_pred" in df.columns:
        frame_pred = df["frame_pred"].to_numpy()
    elif "prediction_frame" in df.columns:
        frame_pred = df["prediction_frame"].to_numpy()
    elif "pred_frame" in df.columns:
        frame_pred = df["pred_frame"].to_numpy()
    else:
        frame_pred = df["pred_b"].to_numpy() if "pred_b" in df.columns else None

    if adaptive_pred is None or frame_pred is None:
        print(df.columns.tolist())
        raise ValueError("Could not find prediction columns. Send me columns if this fails.")

    labels = df["label"].to_numpy()
    qtypes = df["question_type"].to_numpy()

    # Fixed type rule from observed validation behavior
    adaptive_types = {"Feasibility", "Interaction", "Prediction"}

    type_rule_pred = np.array([
        adaptive_pred[i] if qtypes[i] in adaptive_types else frame_pred[i]
        for i in range(len(df))
    ])

    rng = np.random.default_rng(args.seed)
    n = len(df)
    test_n = int(n * args.test_frac)

    rows = []

    for r in range(args.n_repeats):
        idx = np.arange(n)
        rng.shuffle(idx)
        test_idx = idx[:test_n]

        frame_acc = (frame_pred[test_idx] == labels[test_idx]).mean()
        adaptive_acc = (adaptive_pred[test_idx] == labels[test_idx]).mean()
        type_rule_acc = (type_rule_pred[test_idx] == labels[test_idx]).mean()

        rows.append({
            "repeat": r,
            "frame_acc": frame_acc,
            "adaptive_acc": adaptive_acc,
            "type_rule_acc": type_rule_acc,
            "type_rule_minus_frame": type_rule_acc - frame_acc,
            "type_rule_minus_adaptive": type_rule_acc - adaptive_acc,
        })

    out = pd.DataFrame(rows)
    out.to_csv(args.output_csv, index=False)

    print(out.describe().to_string())

    win_rate = (out["type_rule_acc"] > out["frame_acc"]).mean()
    print()
    print(f"Type-rule beats frame in {win_rate*100:.1f}% of repeats")
    print(f"Mean gain over frame: {out['type_rule_minus_frame'].mean():.4f}")
    print(f"Median gain over frame: {out['type_rule_minus_frame'].median():.4f}")
    print(f"Saved: {args.output_csv}")


if __name__ == "__main__":
    main()
