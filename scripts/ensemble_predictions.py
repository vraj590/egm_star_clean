import argparse
import pandas as pd
import numpy as np


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--a_name", default="frame")
    parser.add_argument("--b_name", default="adaptive")
    parser.add_argument("--output_csv", required=True)
    args = parser.parse_args()

    a = pd.read_csv(args.a)
    b = pd.read_csv(args.b)

    df = a.merge(
        b,
        on=["question_id", "question_type", "label"],
        suffixes=(f"_{args.a_name}", f"_{args.b_name}")
    )

    print(f"Paired examples: {len(df)}")

    # Expected columns from evaluate_with_predictions.py
    logit_cols_a = [f"logit_{i}_{args.a_name}" for i in range(4)]
    logit_cols_b = [f"logit_{i}_{args.b_name}" for i in range(4)]

    prob_cols_a = [f"prob_{i}_{args.a_name}" for i in range(4)]
    prob_cols_b = [f"prob_{i}_{args.b_name}" for i in range(4)]

    if all(c in df.columns for c in logit_cols_a + logit_cols_b):
        A = df[logit_cols_a].to_numpy()
        B = df[logit_cols_b].to_numpy()
        mode = "logits"
    elif all(c in df.columns for c in prob_cols_a + prob_cols_b):
        A = df[prob_cols_a].to_numpy()
        B = df[prob_cols_b].to_numpy()
        mode = "probs"
    else:
        print("\nAvailable columns:")
        print(df.columns.tolist())
        raise ValueError("Could not find logit_0..3 or prob_0..3 columns after merge.")

    labels = df["label"].to_numpy()

    rows = []

    # alpha = weight for model A/frame
    for alpha in np.linspace(0.0, 1.0, 41):
        scores = alpha * A + (1.0 - alpha) * B

        if mode == "logits":
            probs = softmax(scores)
        else:
            probs = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-8, None)

        preds = probs.argmax(axis=1)
        acc = (preds == labels).mean()

        rows.append({
            "alpha_for_a": alpha,
            "weight_a": alpha,
            "weight_b": 1.0 - alpha,
            "overall_acc": acc,
        })

    result = pd.DataFrame(rows)
    result.to_csv(args.output_csv, index=False)

    print("\nFusion sweep:")
    print(result.to_string(index=False))

    best = result.sort_values("overall_acc", ascending=False).iloc[0]

    print("\nBest:")
    print(best.to_string())

    # Per-type accuracy for best alpha
    alpha = float(best["alpha_for_a"])
    scores = alpha * A + (1.0 - alpha) * B

    if mode == "logits":
        probs = softmax(scores)
    else:
        probs = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-8, None)

    df["ensemble_pred"] = probs.argmax(axis=1)
    df["ensemble_correct"] = (df["ensemble_pred"] == df["label"]).astype(int)

    print("\nBy question type:")
    print(df.groupby("question_type")["ensemble_correct"].mean().to_string())

    # Save detailed best predictions too
    detailed_path = args.output_csv.replace(".csv", "_best_predictions.csv")
    df.to_csv(detailed_path, index=False)
    print(f"\nSaved sweep to: {args.output_csv}")
    print(f"Saved best detailed predictions to: {detailed_path}")


if __name__ == "__main__":
    main()
