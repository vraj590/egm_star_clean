import argparse
import pandas as pd
import numpy as np


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def get_scores(df, a_name, b_name):
    logit_cols_a = [f"logit_{i}_{a_name}" for i in range(4)]
    logit_cols_b = [f"logit_{i}_{b_name}" for i in range(4)]

    prob_cols_a = [f"prob_{i}_{a_name}" for i in range(4)]
    prob_cols_b = [f"prob_{i}_{b_name}" for i in range(4)]

    if all(c in df.columns for c in logit_cols_a + logit_cols_b):
        A = df[logit_cols_a].to_numpy()
        B = df[logit_cols_b].to_numpy()
        return A, B, "logits"

    if all(c in df.columns for c in prob_cols_a + prob_cols_b):
        A = df[prob_cols_a].to_numpy()
        B = df[prob_cols_b].to_numpy()
        return A, B, "probs"

    print(df.columns.tolist())
    raise ValueError("Could not find logit/prob columns.")


def predict_scores(A, B, alpha, mode):
    scores = alpha * A + (1.0 - alpha) * B

    if mode == "logits":
        probs = softmax(scores)
    else:
        probs = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-8, None)

    return probs.argmax(axis=1)


def acc(preds, labels):
    return float((preds == labels).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--a_name", default="frame")
    parser.add_argument("--b_name", default="adaptive")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_repeats", type=int, default=100)
    parser.add_argument("--test_frac", type=float, default=0.5)
    parser.add_argument("--alpha_step", type=float, default=0.025)
    args = parser.parse_args()

    a = pd.read_csv(args.a)
    b = pd.read_csv(args.b)

    df = a.merge(
        b,
        on=["question_id", "question_type", "label"],
        suffixes=(f"_{args.a_name}", f"_{args.b_name}")
    )

    print(f"Paired examples: {len(df)}")

    A, B, mode = get_scores(df, args.a_name, args.b_name)
    labels = df["label"].to_numpy()
    qtypes = df["question_type"].to_numpy()

    alphas = np.round(np.arange(0.0, 1.0 + 1e-9, args.alpha_step), 6)

    rng = np.random.default_rng(args.seed)
    n = len(df)
    test_n = int(n * args.test_frac)

    rows = []

    for r in range(args.n_repeats):
        idx = np.arange(n)
        rng.shuffle(idx)

        test_idx = idx[:test_n]
        calib_idx = idx[test_n:]

        best_alpha = None
        best_calib_acc = -1.0

        for alpha in alphas:
            calib_preds = predict_scores(A[calib_idx], B[calib_idx], alpha, mode)
            cur = acc(calib_preds, labels[calib_idx])

            if cur > best_calib_acc:
                best_calib_acc = cur
                best_alpha = float(alpha)

        frame_preds = predict_scores(A[test_idx], B[test_idx], 1.0, mode)
        adaptive_preds = predict_scores(A[test_idx], B[test_idx], 0.0, mode)
        fusion_preds = predict_scores(A[test_idx], B[test_idx], best_alpha, mode)

        frame_acc = acc(frame_preds, labels[test_idx])
        adaptive_acc = acc(adaptive_preds, labels[test_idx])
        fusion_acc = acc(fusion_preds, labels[test_idx])

        row = {
            "repeat": r,
            "best_alpha": best_alpha,
            "calib_acc": best_calib_acc,
            "frame_acc": frame_acc,
            "adaptive_acc": adaptive_acc,
            "fusion_acc": fusion_acc,
            "fusion_minus_frame": fusion_acc - frame_acc,
            "fusion_minus_adaptive": fusion_acc - adaptive_acc,
        }

        test_df = df.iloc[test_idx].copy()
        test_df["fusion_pred"] = fusion_preds
        test_df["fusion_correct"] = (test_df["fusion_pred"] == test_df["label"]).astype(int)

        for qt in sorted(set(qtypes)):
            sub = test_df[test_df["question_type"] == qt]
            if len(sub) > 0:
                row[f"fusion_acc_{qt}"] = float(sub["fusion_correct"].mean())

        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(args.output_csv, index=False)

    print("\n=== Repeated calibrated ensemble summary ===")
    print(out[[
        "best_alpha",
        "frame_acc",
        "adaptive_acc",
        "fusion_acc",
        "fusion_minus_frame",
        "fusion_minus_adaptive",
    ]].describe().to_string())

    print()
    print(f"Fusion beats frame: {(out['fusion_acc'] > out['frame_acc']).mean() * 100:.1f}%")
    print(f"Fusion beats adaptive: {(out['fusion_acc'] > out['adaptive_acc']).mean() * 100:.1f}%")
    print(f"Mean gain over frame: {out['fusion_minus_frame'].mean():.4f}")
    print(f"Mean gain over adaptive: {out['fusion_minus_adaptive'].mean():.4f}")
    print(f"Median selected alpha: {out['best_alpha'].median():.3f}")
    print(f"Saved: {args.output_csv}")


if __name__ == "__main__":
    main()
