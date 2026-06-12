import argparse
import glob
import os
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
    raise ValueError(f"Could not find scores for suffix {suffix}")


def predict(A, B, alpha, mode):
    scores = alpha * A + (1.0 - alpha) * B

    if mode == "logits":
        probs = softmax(scores)
    else:
        probs = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-8, None)

    return probs.argmax(axis=1)


def acc(pred, y):
    return float((pred == y).mean())


def load_pair(frame_path, adaptive_path):
    frame = pd.read_csv(frame_path)
    adaptive = pd.read_csv(adaptive_path)

    df = frame.merge(
        adaptive,
        on=["question_id", "question_type", "label"],
        suffixes=("_frame", "_adaptive")
    )

    A, mode_a = get_scores(df, "frame")
    B, mode_b = get_scores(df, "adaptive")

    if mode_a != mode_b:
        # Usually both are logits. This fallback is okay but rare.
        mode = "logits"
    else:
        mode = mode_a

    labels = df["label"].to_numpy()
    return df, A, B, labels, mode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame_glob", required=True)
    parser.add_argument("--adaptive_glob", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--repeated_csv", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_repeats", type=int, default=100)
    parser.add_argument("--test_frac", type=float, default=0.5)
    args = parser.parse_args()

    frame_files = sorted(glob.glob(args.frame_glob))
    adaptive_files = sorted(glob.glob(args.adaptive_glob))

    print(f"Frame files: {len(frame_files)}")
    print(f"Adaptive files: {len(adaptive_files)}")

    if not frame_files or not adaptive_files:
        raise ValueError("Missing prediction files.")

    alphas = np.linspace(0.0, 1.0, 41)

    full_rows = []

    cached = {}

    for fpath in frame_files:
        for apath in adaptive_files:
            key = (fpath, apath)
            df, A, B, y, mode = load_pair(fpath, apath)
            cached[key] = (df, A, B, y, mode)

            frame_acc = acc(predict(A, B, 1.0, mode), y)
            adaptive_acc = acc(predict(A, B, 0.0, mode), y)

            for alpha in alphas:
                pred = predict(A, B, alpha, mode)
                cur = acc(pred, y)

                full_rows.append({
                    "frame_file": os.path.basename(fpath),
                    "adaptive_file": os.path.basename(apath),
                    "alpha_frame": alpha,
                    "alpha_adaptive": 1.0 - alpha,
                    "acc": cur,
                    "frame_acc": frame_acc,
                    "adaptive_acc": adaptive_acc,
                })

    full = pd.DataFrame(full_rows).sort_values("acc", ascending=False)
    full.to_csv(args.output_csv, index=False)

    print("\n=== Best full-val combinations ===")
    print(full.head(20).to_string(index=False))

    # Repeated calibrated test: choose best pair+alpha on calibration, test on held-out.
    rng = np.random.default_rng(args.seed)
    first_key = next(iter(cached))
    n = len(cached[first_key][3])
    test_n = int(n * args.test_frac)

    repeated_rows = []

    for r in range(args.n_repeats):
        idx = np.arange(n)
        rng.shuffle(idx)

        test_idx = idx[:test_n]
        calib_idx = idx[test_n:]

        best = None
        best_calib = -1.0

        for key, (_, A, B, y, mode) in cached.items():
            for alpha in alphas:
                pred_calib = predict(A[calib_idx], B[calib_idx], alpha, mode)
                cur = acc(pred_calib, y[calib_idx])

                if cur > best_calib:
                    best_calib = cur
                    best = (key, alpha)

        (best_f, best_a), best_alpha = best
        _, A, B, y, mode = cached[(best_f, best_a)]

        frame_test = acc(predict(A[test_idx], B[test_idx], 1.0, mode), y[test_idx])
        adaptive_test = acc(predict(A[test_idx], B[test_idx], 0.0, mode), y[test_idx])
        fusion_test = acc(predict(A[test_idx], B[test_idx], best_alpha, mode), y[test_idx])

        repeated_rows.append({
            "repeat": r,
            "frame_file": os.path.basename(best_f),
            "adaptive_file": os.path.basename(best_a),
            "alpha_frame": best_alpha,
            "alpha_adaptive": 1.0 - best_alpha,
            "calib_acc": best_calib,
            "frame_test_acc": frame_test,
            "adaptive_test_acc": adaptive_test,
            "fusion_test_acc": fusion_test,
            "fusion_minus_frame": fusion_test - frame_test,
            "fusion_minus_adaptive": fusion_test - adaptive_test,
        })

    rep = pd.DataFrame(repeated_rows)
    rep.to_csv(args.repeated_csv, index=False)

    print("\n=== Repeated calibrated summary ===")
    print(rep[[
        "alpha_frame",
        "frame_test_acc",
        "adaptive_test_acc",
        "fusion_test_acc",
        "fusion_minus_frame",
        "fusion_minus_adaptive",
    ]].describe().to_string())

    print()
    print(f"Fusion beats frame: {(rep['fusion_test_acc'] > rep['frame_test_acc']).mean() * 100:.1f}%")
    print(f"Fusion beats adaptive: {(rep['fusion_test_acc'] > rep['adaptive_test_acc']).mean() * 100:.1f}%")
    print(f"Mean gain over frame: {rep['fusion_minus_frame'].mean():.4f}")
    print(f"Mean gain over adaptive: {rep['fusion_minus_adaptive'].mean():.4f}")
    print(f"Saved full search: {args.output_csv}")
    print(f"Saved repeated eval: {args.repeated_csv}")


if __name__ == "__main__":
    main()
