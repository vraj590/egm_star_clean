import argparse
import pandas as pd
import numpy as np


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def get_scores(df, suffix):
    logit_cols = [f"logit_{i}_{suffix}" for i in range(4)]
    prob_cols = [f"prob_{i}_{suffix}" for i in range(4)]

    if all(c in df.columns for c in logit_cols):
        return df[logit_cols].to_numpy(), "logits"

    if all(c in df.columns for c in prob_cols):
        return df[prob_cols].to_numpy(), "probs"

    print(df.columns.tolist())
    raise ValueError(f"Could not find score columns for {suffix}")


def predict(A, B, C, wa, wb, wc, mode):
    scores = wa * A + wb * B + wc * C

    if mode == "logits":
        scores = softmax(scores)
    else:
        scores = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-8, None)

    return scores.argmax(axis=1)


def acc(pred, y):
    return float((pred == y).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frame", required=True)
    p.add_argument("--adaptive", required=True)
    p.add_argument("--typeboost", required=True)
    p.add_argument("--output_csv", required=True)
    p.add_argument("--details_csv", required=True)
    p.add_argument("--step", type=float, default=0.05)
    args = p.parse_args()

    frame = pd.read_csv(args.frame)
    adaptive = pd.read_csv(args.adaptive)
    tb = pd.read_csv(args.typeboost)

    df = frame.merge(
        adaptive,
        on=["question_id", "question_type", "label"],
        suffixes=("_frame", "_adaptive")
    )

    df = df.merge(
        tb,
        on=["question_id", "question_type", "label"],
        suffixes=("", "_typeboost")
    )

    for i in range(4):
        if f"logit_{i}" in df.columns:
            df = df.rename(columns={f"logit_{i}": f"logit_{i}_typeboost"})
        if f"prob_{i}" in df.columns:
            df = df.rename(columns={f"prob_{i}": f"prob_{i}_typeboost"})

    A, mode_a = get_scores(df, "frame")
    B, mode_b = get_scores(df, "adaptive")
    C, mode_c = get_scores(df, "typeboost")

    mode = mode_a if mode_a == mode_b == mode_c else "logits"
    y = df["label"].to_numpy()

    rows = []
    best = None

    weights = np.arange(0.0, 1.0 + 1e-9, args.step)

    for wa in weights:
        for wb in weights:
            wc = 1.0 - wa - wb
            if wc < -1e-9:
                continue
            wc = round(float(wc), 6)

            pred = predict(A, B, C, wa, wb, wc, mode)
            cur = acc(pred, y)

            rows.append({
                "weight_frame": wa,
                "weight_adaptive": wb,
                "weight_typeboost": wc,
                "accuracy": cur,
            })

            if best is None or cur > best["accuracy"]:
                best = rows[-1]

    out = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    out.to_csv(args.output_csv, index=False)

    best_pred = predict(
        A, B, C,
        best["weight_frame"],
        best["weight_adaptive"],
        best["weight_typeboost"],
        mode
    )

    df["ensemble_pred"] = best_pred
    df["ensemble_correct"] = (df["ensemble_pred"] == df["label"]).astype(int)
    df.to_csv(args.details_csv, index=False)

    print("Best 3-expert weights:")
    print(best)
    print()
    print("Accuracy by question type:")
    print(df.groupby("question_type")["ensemble_correct"].mean().to_string())
    print()
    print("Saved sweep:", args.output_csv)
    print("Saved details:", args.details_csv)


if __name__ == "__main__":
    main()
