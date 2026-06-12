import argparse
import pandas as pd
import numpy as np


def get_pred(df, suffix):
    logit_cols = [f"logit_{i}_{suffix}" for i in range(4)]
    prob_cols = [f"prob_{i}_{suffix}" for i in range(4)]

    if all(c in df.columns for c in logit_cols):
        return df[logit_cols].to_numpy().argmax(axis=1)

    if all(c in df.columns for c in prob_cols):
        return df[prob_cols].to_numpy().argmax(axis=1)

    for c in [f"pred_{suffix}", f"prediction_{suffix}", f"{suffix}_pred"]:
        if c in df.columns:
            return df[c].to_numpy()

    print(df.columns.tolist())
    raise ValueError(f"Could not find prediction columns for {suffix}")


def acc(pred, y):
    return float((pred == y).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frame", required=True)
    p.add_argument("--adaptive", required=True)
    p.add_argument("--tb5", required=True)
    p.add_argument("--tb6", required=True)
    p.add_argument("--output_csv", required=True)
    args = p.parse_args()

    frame = pd.read_csv(args.frame)
    adaptive = pd.read_csv(args.adaptive)
    tb5 = pd.read_csv(args.tb5)
    tb6 = pd.read_csv(args.tb6)

    df = frame.merge(
        adaptive,
        on=["question_id", "question_type", "label"],
        suffixes=("_frame", "_adaptive")
    )

    df = df.merge(
        tb5,
        on=["question_id", "question_type", "label"],
        suffixes=("", "_tb5")
    )

    # Rename unsuffixed tb5 logit columns after merge if needed
    for i in range(4):
        if f"logit_{i}" in df.columns:
            df = df.rename(columns={f"logit_{i}": f"logit_{i}_tb5"})
        if f"prob_{i}" in df.columns:
            df = df.rename(columns={f"prob_{i}": f"prob_{i}_tb5"})

    df = df.merge(
        tb6,
        on=["question_id", "question_type", "label"],
        suffixes=("", "_tb6")
    )

    for i in range(4):
        if f"logit_{i}" in df.columns:
            df = df.rename(columns={f"logit_{i}": f"logit_{i}_tb6"})
        if f"prob_{i}" in df.columns:
            df = df.rename(columns={f"prob_{i}": f"prob_{i}_tb6"})

    y = df["label"].to_numpy()
    qtypes = df["question_type"].to_numpy()

    pred_frame = get_pred(df, "frame")
    pred_adapt = get_pred(df, "adaptive")
    pred_tb5 = get_pred(df, "tb5")
    pred_tb6 = get_pred(df, "tb6")

    # Specialist rule:
    # Feasibility -> Frame
    # Interaction -> Original Adaptive
    # Prediction -> TypeBoost epoch 6
    # Sequence -> Original Adaptive
    routed = []

    for i, qt in enumerate(qtypes):
        if qt == "Feasibility":
            routed.append(pred_frame[i])
        elif qt == "Prediction":
            routed.append(pred_tb6[i])
        else:
            routed.append(pred_adapt[i])

    routed = np.array(routed)

    print("Frame acc:", round(acc(pred_frame, y), 4))
    print("Original adaptive acc:", round(acc(pred_adapt, y), 4))
    print("TypeBoost epoch5 acc:", round(acc(pred_tb5, y), 4))
    print("TypeBoost epoch6 acc:", round(acc(pred_tb6, y), 4))
    print("Specialist router acc:", round(acc(routed, y), 4))

    df["specialist_pred"] = routed
    df["specialist_correct"] = (df["specialist_pred"] == df["label"]).astype(int)

    print("\nSpecialist router by question type:")
    print(df.groupby("question_type")["specialist_correct"].mean().to_string())

    df.to_csv(args.output_csv, index=False)
    print("\nSaved:", args.output_csv)


if __name__ == "__main__":
    main()
