import argparse
import pandas as pd
import numpy as np


def get_preds_from_merged(df, name):
    logit_cols = [f"logit_{i}_{name}" for i in range(4)]
    prob_cols = [f"prob_{i}_{name}" for i in range(4)]

    if all(c in df.columns for c in logit_cols):
        return df[logit_cols].to_numpy().argmax(axis=1)

    if all(c in df.columns for c in prob_cols):
        return df[prob_cols].to_numpy().argmax(axis=1)

    for c in [f"pred_{name}", f"prediction_{name}", f"{name}_pred"]:
        if c in df.columns:
            return df[c].to_numpy()

    print(df.columns.tolist())
    raise ValueError(f"Could not find prediction/logit/prob columns for {name}")


def acc(pred, y):
    return float((pred == y).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", required=True)
    parser.add_argument("--adaptive", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_repeats", type=int, default=100)
    parser.add_argument("--test_frac", type=float, default=0.5)
    args = parser.parse_args()

    frame = pd.read_csv(args.frame)
    adaptive = pd.read_csv(args.adaptive)

    df = frame.merge(
        adaptive,
        on=["question_id", "question_type", "label"],
        suffixes=("_frame", "_adaptive"),
    )

    frame_pred = get_preds_from_merged(df, "frame")
    adaptive_pred = get_preds_from_merged(df, "adaptive")

    labels = df["label"].to_numpy()
    qtypes = df["question_type"].to_numpy()

    # 10k rule from observed type accuracy:
    # Feasibility -> Frame
    # Interaction/Prediction/Sequence -> Adaptive
    routed_pred = np.array([
        frame_pred[i] if qtypes[i] == "Feasibility" else adaptive_pred[i]
        for i in range(len(df))
    ])

    print("=== Full 1000 examples ===")
    print(f"Frame acc:    {acc(frame_pred, labels):.4f}")
    print(f"Adaptive acc: {acc(adaptive_pred, labels):.4f}")
    print(f"10k rule acc: {acc(routed_pred, labels):.4f}")

    tmp = df.copy()
    tmp["routed_pred"] = routed_pred
    tmp["routed_correct"] = (tmp["routed_pred"] == tmp["label"]).astype(int)
    print("\n10k rule by question type:")
    print(tmp.groupby("question_type")["routed_correct"].mean().to_string())

    rng = np.random.default_rng(args.seed)
    n = len(df)
    test_n = int(n * args.test_frac)

    rows = []

    for r in range(args.n_repeats):
        idx = np.arange(n)
        rng.shuffle(idx)

        test_idx = idx[:test_n]

        frame_acc = acc(frame_pred[test_idx], labels[test_idx])
        adaptive_acc = acc(adaptive_pred[test_idx], labels[test_idx])
        routed_acc = acc(routed_pred[test_idx], labels[test_idx])

        rows.append({
            "repeat": r,
            "frame_acc": frame_acc,
            "adaptive_acc": adaptive_acc,
            "routed_acc": routed_acc,
            "routed_minus_frame": routed_acc - frame_acc,
            "routed_minus_adaptive": routed_acc - adaptive_acc,
        })

    out = pd.DataFrame(rows)
    out.to_csv(args.output_csv, index=False)

    print("\n=== Repeated split summary ===")
    print(out.describe().to_string())

    print()
    print(f"Router beats frame: {(out['routed_acc'] > out['frame_acc']).mean() * 100:.1f}%")
    print(f"Router beats adaptive: {(out['routed_acc'] > out['adaptive_acc']).mean() * 100:.1f}%")
    print(f"Mean gain over frame: {out['routed_minus_frame'].mean():.4f}")
    print(f"Mean gain over adaptive: {out['routed_minus_adaptive'].mean():.4f}")
    print(f"Saved: {args.output_csv}")


if __name__ == "__main__":
    main()
