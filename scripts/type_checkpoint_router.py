import argparse
import glob
import os
import pandas as pd
import numpy as np


def get_preds(df):
    logit_cols = [f"logit_{i}" for i in range(4)]
    prob_cols = [f"prob_{i}" for i in range(4)]

    if all(c in df.columns for c in logit_cols):
        return df[logit_cols].to_numpy().argmax(axis=1)

    if all(c in df.columns for c in prob_cols):
        return df[prob_cols].to_numpy().argmax(axis=1)

    for c in ["prediction", "pred", "predicted_label"]:
        if c in df.columns:
            return df[c].to_numpy()

    print("Available columns:")
    print(df.columns.tolist())
    raise ValueError("Could not find prediction/logit/prob columns.")


def acc(preds, labels):
    return float((preds == labels).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", required=True)
    parser.add_argument("--adaptive_glob", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_repeats", type=int, default=100)
    parser.add_argument("--test_frac", type=float, default=0.5)
    args = parser.parse_args()

    frame_df = pd.read_csv(args.frame)
    base = frame_df[["question_id", "question_type", "label"]].copy()

    labels = base["label"].to_numpy()
    qtypes = base["question_type"].to_numpy()

    candidates = {}

    frame_preds = get_preds(frame_df)
    candidates["frame"] = frame_preds

    adaptive_files = sorted(glob.glob(args.adaptive_glob))
    print(f"Adaptive checkpoint prediction files found: {len(adaptive_files)}")

    if len(adaptive_files) == 0:
        raise ValueError("No adaptive prediction files found.")

    for path in adaptive_files:
        df = pd.read_csv(path)
        preds = get_preds(df)

        pred_map = pd.Series(preds, index=df["question_id"])
        aligned_preds = pred_map.reindex(base["question_id"]).to_numpy()

        if np.any(pd.isna(aligned_preds)):
            raise ValueError(f"Missing question_id alignment for file: {path}")

        aligned_preds = aligned_preds.astype(int)

        name = os.path.basename(path).replace(".csv", "")
        candidates[name] = aligned_preds

    # Full-data diagnostic: choose best candidate per question type.
    full_choices = {}
    full_pred = np.zeros(len(base), dtype=int)

    for qt in sorted(set(qtypes)):
        idx = np.where(qtypes == qt)[0]
        best_name = None
        best_acc = -1.0

        for name, preds in candidates.items():
            cur = acc(preds[idx], labels[idx])
            if cur > best_acc:
                best_acc = cur
                best_name = name

        full_choices[qt] = best_name
        full_pred[idx] = candidates[best_name][idx]

    print("\n=== Full-data diagnostic ===")
    print(f"Frame full acc:  {acc(candidates['frame'], labels):.4f}")
    print(f"Router full acc: {acc(full_pred, labels):.4f}")
    print("\nFull-data choices:")
    for qt, name in full_choices.items():
        print(f"{qt}: {name}")

    # Repeated calibrated split evaluation.
    rng = np.random.default_rng(args.seed)
    n = len(base)
    test_n = int(n * args.test_frac)

    rows = []

    for r in range(args.n_repeats):
        idx = np.arange(n)
        rng.shuffle(idx)

        test_idx = idx[:test_n]
        calib_idx = idx[test_n:]

        type_choice = {}

        for qt in sorted(set(qtypes)):
            cidx = np.array([i for i in calib_idx if qtypes[i] == qt])

            best_name = None
            best_acc = -1.0

            for name, preds in candidates.items():
                cur = acc(preds[cidx], labels[cidx])
                if cur > best_acc:
                    best_acc = cur
                    best_name = name

            type_choice[qt] = best_name

        routed_preds = np.zeros(len(test_idx), dtype=int)

        for j, i in enumerate(test_idx):
            chosen = type_choice[qtypes[i]]
            routed_preds[j] = candidates[chosen][i]

        frame_acc = acc(candidates["frame"][test_idx], labels[test_idx])
        router_acc = acc(routed_preds, labels[test_idx])

        row = {
            "repeat": r,
            "frame_acc": frame_acc,
            "router_acc": router_acc,
            "router_minus_frame": router_acc - frame_acc,
        }

        for qt, name in type_choice.items():
            row[f"choice_{qt}"] = name

        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(args.output_csv, index=False)

    print("\n=== Repeated split summary ===")
    print(out[["frame_acc", "router_acc", "router_minus_frame"]].describe().to_string())

    print()
    print(f"Router beats frame: {(out['router_acc'] > out['frame_acc']).mean() * 100:.1f}%")
    print(f"Mean gain over frame: {out['router_minus_frame'].mean():.4f}")
    print(f"Median gain over frame: {out['router_minus_frame'].median():.4f}")
    print(f"Saved: {args.output_csv}")


if __name__ == "__main__":
    main()
