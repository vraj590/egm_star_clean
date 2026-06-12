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
        return df[logit_cols_a].to_numpy(), df[logit_cols_b].to_numpy(), "logits"

    if all(c in df.columns for c in prob_cols_a + prob_cols_b):
        return df[prob_cols_a].to_numpy(), df[prob_cols_b].to_numpy(), "probs"

    print(df.columns.tolist())
    raise ValueError("Could not find logits/probs columns.")


def accuracy_for_alpha(A, B, labels, alpha, mode):
    scores = alpha * A + (1.0 - alpha) * B

    if mode == "logits":
        probs = softmax(scores)
    else:
        probs = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-8, None)

    preds = probs.argmax(axis=1)
    return (preds == labels).mean(), preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--a_name", default="frame")
    parser.add_argument("--b_name", default="adaptive")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calib_frac", type=float, default=0.5)
    args = parser.parse_args()

    a = pd.read_csv(args.a)
    b = pd.read_csv(args.b)

    df = a.merge(
        b,
        on=["question_id", "question_type", "label"],
        suffixes=(f"_{args.a_name}", f"_{args.b_name}")
    )

    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)

    n_calib = int(len(df) * args.calib_frac)
    calib_idx = idx[:n_calib]
    test_idx = idx[n_calib:]

    A, B, mode = get_scores(df, args.a_name, args.b_name)
    labels = df["label"].to_numpy()

    alphas = np.linspace(0.0, 1.0, 41)

    rows = []
    best_alpha = None
    best_calib_acc = -1

    for alpha in alphas:
        calib_acc, _ = accuracy_for_alpha(
            A[calib_idx],
            B[calib_idx],
            labels[calib_idx],
            alpha,
            mode,
        )

        if calib_acc > best_calib_acc:
            best_calib_acc = calib_acc
            best_alpha = alpha

    test_acc, test_preds = accuracy_for_alpha(
        A[test_idx],
        B[test_idx],
        labels[test_idx],
        best_alpha,
        mode,
    )

    frame_acc, _ = accuracy_for_alpha(
        A[test_idx],
        B[test_idx],
        labels[test_idx],
        1.0,
        mode,
    )

    adaptive_acc, _ = accuracy_for_alpha(
        A[test_idx],
        B[test_idx],
        labels[test_idx],
        0.0,
        mode,
    )

    test_df = df.iloc[test_idx].copy()
    test_df["ensemble_pred"] = test_preds
    test_df["ensemble_correct"] = (test_df["ensemble_pred"] == test_df["label"]).astype(int)

    print(f"Paired examples: {len(df)}")
    print(f"Calibration examples: {len(calib_idx)}")
    print(f"Test examples: {len(test_idx)}")
    print()
    print(f"Best alpha on calibration: {best_alpha:.3f}")
    print(f"Calibration acc: {best_calib_acc:.4f}")
    print()
    print(f"Frame test acc:    {frame_acc:.4f}")
    print(f"Adaptive test acc: {adaptive_acc:.4f}")
    print(f"Fusion test acc:   {test_acc:.4f}")

    print("\nFusion test accuracy by question type:")
    print(test_df.groupby("question_type")["ensemble_correct"].mean().to_string())

    out = pd.DataFrame([{
        "seed": args.seed,
        "best_alpha": best_alpha,
        "calib_acc": best_calib_acc,
        "frame_test_acc": frame_acc,
        "adaptive_test_acc": adaptive_acc,
        "fusion_test_acc": test_acc,
        "n_calib": len(calib_idx),
        "n_test": len(test_idx),
    }])

    out.to_csv(args.output_csv, index=False)
    print(f"\nSaved: {args.output_csv}")


if __name__ == "__main__":
    main()
