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
    raise ValueError(f"Could not find scores for {suffix}")


def predict(A, B, alpha, mode):
    scores = alpha * A + (1.0 - alpha) * B
    if mode == "logits":
        scores = softmax(scores)
    else:
        scores = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-8, None)
    return scores.argmax(axis=1)


def acc(pred, y):
    return float((pred == y).mean())


def load_pair(frame_path, adaptive_path):
    frame = pd.read_csv(frame_path)
    adaptive = pd.read_csv(adaptive_path)

    df = frame.merge(
        adaptive,
        on=["question_id", "question_type", "label"],
        suffixes=("_frame", "_adaptive"),
    )

    A, mode_a = get_scores(df, "frame")
    B, mode_b = get_scores(df, "adaptive")
    mode = mode_a if mode_a == mode_b else "logits"
    y = df["label"].to_numpy()

    return df, A, B, y, mode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calib_frame_glob", required=True)
    p.add_argument("--calib_adaptive_glob", required=True)
    p.add_argument("--test_frame_glob", required=True)
    p.add_argument("--test_adaptive_glob", required=True)
    p.add_argument("--output_csv", required=True)
    p.add_argument("--details_csv", required=True)
    args = p.parse_args()

    calib_frame_files = sorted(glob.glob(args.calib_frame_glob))
    calib_adaptive_files = sorted(glob.glob(args.calib_adaptive_glob))

    test_frame_map = {os.path.basename(p): p for p in glob.glob(args.test_frame_glob)}
    test_adaptive_map = {os.path.basename(p): p for p in glob.glob(args.test_adaptive_glob)}

    print("Calibration frame files:", len(calib_frame_files))
    print("Calibration adaptive files:", len(calib_adaptive_files))
    print("Test frame files:", len(test_frame_map))
    print("Test adaptive files:", len(test_adaptive_map))

    if not calib_frame_files or not calib_adaptive_files:
        raise ValueError("Missing calibration prediction files.")
    if not test_frame_map or not test_adaptive_map:
        raise ValueError("Missing test prediction files.")

    alphas = np.linspace(0.0, 1.0, 41)

    best = None
    best_calib_acc = -1.0
    rows = []

    for cf in calib_frame_files:
        cf_base = os.path.basename(cf)
        if cf_base not in test_frame_map:
            continue

        for ca in calib_adaptive_files:
            ca_base = os.path.basename(ca)
            if ca_base not in test_adaptive_map:
                continue

            _, A, B, y, mode = load_pair(cf, ca)

            frame_acc = acc(predict(A, B, 1.0, mode), y)
            adaptive_acc = acc(predict(A, B, 0.0, mode), y)

            for alpha in alphas:
                pred = predict(A, B, alpha, mode)
                cur = acc(pred, y)

                row = {
                    "frame_file": cf_base,
                    "adaptive_file": ca_base,
                    "alpha_frame": float(alpha),
                    "alpha_adaptive": float(1.0 - alpha),
                    "calib_acc": cur,
                    "calib_frame_acc": frame_acc,
                    "calib_adaptive_acc": adaptive_acc,
                }
                rows.append(row)

                if cur > best_calib_acc:
                    best_calib_acc = cur
                    best = (cf_base, ca_base, float(alpha))

    if best is None:
        raise ValueError("No matching calib/test prediction filenames found.")

    results = pd.DataFrame(rows).sort_values("calib_acc", ascending=False)

    print("\n=== Best calibration combinations ===")
    print(results.head(20).to_string(index=False))

    best_frame_base, best_adaptive_base, best_alpha = best

    print("\nSelected from clean calibration:")
    print("Frame:", best_frame_base)
    print("Adaptive:", best_adaptive_base)
    print("Alpha frame:", best_alpha)
    print("Alpha adaptive:", 1.0 - best_alpha)
    print("Calibration acc:", best_calib_acc)

    test_frame_path = test_frame_map[best_frame_base]
    test_adaptive_path = test_adaptive_map[best_adaptive_base]

    test_df, At, Bt, yt, mode_t = load_pair(test_frame_path, test_adaptive_path)

    frame_pred = predict(At, Bt, 1.0, mode_t)
    adaptive_pred = predict(At, Bt, 0.0, mode_t)
    fusion_pred = predict(At, Bt, best_alpha, mode_t)

    frame_test_acc = acc(frame_pred, yt)
    adaptive_test_acc = acc(adaptive_pred, yt)
    fusion_test_acc = acc(fusion_pred, yt)

    test_df["frame_pred"] = frame_pred
    test_df["adaptive_pred"] = adaptive_pred
    test_df["fusion_pred"] = fusion_pred
    test_df["fusion_correct"] = (test_df["fusion_pred"] == test_df["label"]).astype(int)

    print("\n=== Final test on val1000 ===")
    print("Frame test acc:", round(frame_test_acc, 4))
    print("Adaptive test acc:", round(adaptive_test_acc, 4))
    print("Fusion test acc:", round(fusion_test_acc, 4))

    print("\nFusion by question type:")
    print(test_df.groupby("question_type")["fusion_correct"].mean().to_string())

    summary = {
        "selected_frame_file": best_frame_base,
        "selected_adaptive_file": best_adaptive_base,
        "alpha_frame": best_alpha,
        "alpha_adaptive": 1.0 - best_alpha,
        "calib_acc": best_calib_acc,
        "frame_test_acc": frame_test_acc,
        "adaptive_test_acc": adaptive_test_acc,
        "fusion_test_acc": fusion_test_acc,
        "fusion_minus_frame": fusion_test_acc - frame_test_acc,
        "fusion_minus_adaptive": fusion_test_acc - adaptive_test_acc,
    }

    pd.DataFrame([summary]).to_csv(args.output_csv, index=False)
    test_df.to_csv(args.details_csv, index=False)

    print("\nSaved summary:", args.output_csv)
    print("Saved details:", args.details_csv)


if __name__ == "__main__":
    main()
