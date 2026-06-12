import argparse
import pandas as pd
import numpy as np


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def get_scores(df, a_name, b_name):
    logit_a = [f"logit_{i}_{a_name}" for i in range(4)]
    logit_b = [f"logit_{i}_{b_name}" for i in range(4)]

    if all(c in df.columns for c in logit_a + logit_b):
        return df[logit_a].to_numpy(), df[logit_b].to_numpy(), "logits"

    prob_a = [f"prob_{i}_{a_name}" for i in range(4)]
    prob_b = [f"prob_{i}_{b_name}" for i in range(4)]

    if all(c in df.columns for c in prob_a + prob_b):
        return df[prob_a].to_numpy(), df[prob_b].to_numpy(), "probs"

    print("Available columns:")
    print(df.columns.tolist())
    raise ValueError("Could not find logit/prob columns.")


def predict(A, B, alpha, mode):
    scores = alpha * A + (1.0 - alpha) * B

    if mode == "logits":
        probs = softmax(scores)
    else:
        probs = scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-8, None)

    return probs.argmax(axis=1)


def acc(pred, y):
    return float((pred == y).mean())


def merge_pair(a_path, b_path, a_name, b_name):
    a = pd.read_csv(a_path)
    b = pd.read_csv(b_path)

    return a.merge(
        b,
        on=["question_id", "question_type", "label"],
        suffixes=(f"_{a_name}", f"_{b_name}")
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--calib_a", required=True)
    p.add_argument("--calib_b", required=True)
    p.add_argument("--test_a", required=True)
    p.add_argument("--test_b", required=True)
    p.add_argument("--a_name", default="frame")
    p.add_argument("--b_name", default="adaptive")
    p.add_argument("--output_csv", required=True)
    p.add_argument("--alpha_step", type=float, default=0.025)
    args = p.parse_args()

    calib = merge_pair(args.calib_a, args.calib_b, args.a_name, args.b_name)
    test = merge_pair(args.test_a, args.test_b, args.a_name, args.b_name)

    Ac, Bc, mode_c = get_scores(calib, args.a_name, args.b_name)
    At, Bt, mode_t = get_scores(test, args.a_name, args.b_name)

    yc = calib["label"].to_numpy()
    yt = test["label"].to_numpy()

    best_alpha = 0.5
    best_calib_acc = -1.0

    alphas = np.round(np.arange(0.0, 1.0 + 1e-9, args.alpha_step), 6)

    for alpha in alphas:
        pred = predict(Ac, Bc, alpha, mode_c)
        cur = acc(pred, yc)

        if cur > best_calib_acc:
            best_calib_acc = cur
            best_alpha = float(alpha)

    frame_test_pred = predict(At, Bt, 1.0, mode_t)
    adaptive_test_pred = predict(At, Bt, 0.0, mode_t)
    fusion_test_pred = predict(At, Bt, best_alpha, mode_t)

    frame_test_acc = acc(frame_test_pred, yt)
    adaptive_test_acc = acc(adaptive_test_pred, yt)
    fusion_test_acc = acc(fusion_test_pred, yt)

    test["frame_pred"] = frame_test_pred
    test["adaptive_pred"] = adaptive_test_pred
    test["fusion_pred"] = fusion_test_pred
    test["fusion_correct"] = (test["fusion_pred"] == test["label"]).astype(int)

    print("Best alpha from clean calibration:", best_alpha)
    print("Calibration acc:", round(best_calib_acc, 4))
    print()
    print("Frame test acc:", round(frame_test_acc, 4))
    print("Adaptive test acc:", round(adaptive_test_acc, 4))
    print("Fusion test acc:", round(fusion_test_acc, 4))
    print()
    print("Fusion by question type:")
    print(test.groupby("question_type")["fusion_correct"].mean().to_string())

    pd.DataFrame([{
        "best_alpha": best_alpha,
        "alpha_frame": best_alpha,
        "alpha_adaptive": 1.0 - best_alpha,
        "calib_acc": best_calib_acc,
        "frame_test_acc": frame_test_acc,
        "adaptive_test_acc": adaptive_test_acc,
        "fusion_test_acc": fusion_test_acc,
        "fusion_minus_frame": fusion_test_acc - frame_test_acc,
        "fusion_minus_adaptive": fusion_test_acc - adaptive_test_acc,
    }]).to_csv(args.output_csv, index=False)

    print()
    print("Saved:", args.output_csv)


if __name__ == "__main__":
    main()
