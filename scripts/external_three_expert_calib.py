import argparse
import pandas as pd
import numpy as np


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def load_scores(path):
    df = pd.read_csv(path)

    logit_cols = [f"logit_{i}" for i in range(4)]
    prob_cols = [f"prob_{i}" for i in range(4)]

    if all(c in df.columns for c in logit_cols):
        scores = df[logit_cols].to_numpy()
        mode = "logits"
    elif all(c in df.columns for c in prob_cols):
        scores = df[prob_cols].to_numpy()
        mode = "probs"
    else:
        print(df.columns.tolist())
        raise ValueError(f"No logits/probs found in {path}")

    meta = df[["question_id", "question_type", "label"]].copy()
    return meta, scores, mode


def align_scores(base_meta, meta, scores):
    order = pd.Series(np.arange(len(meta)), index=meta["question_id"])
    idx = order.reindex(base_meta["question_id"]).to_numpy()

    if np.any(pd.isna(idx)):
        raise ValueError("question_id alignment failed")

    return scores[idx.astype(int)]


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
    p.add_argument("--calib_frame", required=True)
    p.add_argument("--calib_adaptive", required=True)
    p.add_argument("--calib_typeboost", required=True)
    p.add_argument("--test_frame", required=True)
    p.add_argument("--test_adaptive", required=True)
    p.add_argument("--test_typeboost", required=True)
    p.add_argument("--output_csv", required=True)
    p.add_argument("--details_csv", required=True)
    p.add_argument("--step", type=float, default=0.025)
    args = p.parse_args()

    calib_meta, Ac, mode_a = load_scores(args.calib_frame)
    meta_b, Bc_raw, mode_b = load_scores(args.calib_adaptive)
    meta_c, Cc_raw, mode_c = load_scores(args.calib_typeboost)

    Bc = align_scores(calib_meta, meta_b, Bc_raw)
    Cc = align_scores(calib_meta, meta_c, Cc_raw)

    test_meta, At, mode_ta = load_scores(args.test_frame)
    test_meta_b, Bt_raw, mode_tb = load_scores(args.test_adaptive)
    test_meta_c, Ct_raw, mode_tc = load_scores(args.test_typeboost)

    Bt = align_scores(test_meta, test_meta_b, Bt_raw)
    Ct = align_scores(test_meta, test_meta_c, Ct_raw)

    mode = "logits" if "logits" in [mode_a, mode_b, mode_c] else "probs"

    yc = calib_meta["label"].to_numpy()
    yt = test_meta["label"].to_numpy()

    best = None
    rows = []

    weights = np.arange(0.0, 1.0 + 1e-9, args.step)

    for wa in weights:
        for wb in weights:
            wc = 1.0 - wa - wb
            if wc < -1e-9:
                continue
            wc = round(float(wc), 6)

            pred = predict(Ac, Bc, Cc, wa, wb, wc, mode)
            cur = acc(pred, yc)

            row = {
                "weight_frame": float(wa),
                "weight_adaptive": float(wb),
                "weight_typeboost": wc,
                "calib_acc": cur,
            }
            rows.append(row)

            if best is None or cur > best["calib_acc"]:
                best = row

    frame_test = acc(predict(At, Bt, Ct, 1.0, 0.0, 0.0, mode), yt)
    adaptive_test = acc(predict(At, Bt, Ct, 0.0, 1.0, 0.0, mode), yt)
    typeboost_test = acc(predict(At, Bt, Ct, 0.0, 0.0, 1.0, mode), yt)

    fusion_pred = predict(
        At, Bt, Ct,
        best["weight_frame"],
        best["weight_adaptive"],
        best["weight_typeboost"],
        mode
    )
    fusion_test = acc(fusion_pred, yt)

    details = test_meta.copy()
    details["fusion_pred"] = fusion_pred
    details["fusion_correct"] = (details["fusion_pred"] == details["label"]).astype(int)
    details.to_csv(args.details_csv, index=False)

    summary = {
        **best,
        "frame_test_acc": frame_test,
        "adaptive_test_acc": adaptive_test,
        "typeboost_test_acc": typeboost_test,
        "fusion_test_acc": fusion_test,
        "fusion_minus_frame": fusion_test - frame_test,
        "fusion_minus_adaptive": fusion_test - adaptive_test,
        "fusion_minus_typeboost": fusion_test - typeboost_test,
    }

    pd.DataFrame([summary]).to_csv(args.output_csv, index=False)

    print("Best weights from clean calibration:")
    print(best)
    print()
    print("Final val1000:")
    print("Frame:", round(frame_test, 4))
    print("Adaptive:", round(adaptive_test, 4))
    print("TypeBoost:", round(typeboost_test, 4))
    print("3-expert fusion:", round(fusion_test, 4))
    print()
    print("Fusion by question type:")
    print(details.groupby("question_type")["fusion_correct"].mean().to_string())
    print()
    print("Saved:", args.output_csv)
    print("Saved details:", args.details_csv)


if __name__ == "__main__":
    main()
