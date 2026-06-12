import argparse
import pandas as pd
import numpy as np


def get_preds(df, a_name, b_name):
    pred_a_options = [f"pred_{a_name}", f"prediction_{a_name}", f"{a_name}_pred", "pred_a"]
    pred_b_options = [f"pred_{b_name}", f"prediction_{b_name}", f"{b_name}_pred", "pred_b"]

    pred_a = next((c for c in pred_a_options if c in df.columns), None)
    pred_b = next((c for c in pred_b_options if c in df.columns), None)

    if pred_a is None or pred_b is None:
        print(df.columns.tolist())
        raise ValueError("Could not find prediction columns.")

    return df[pred_a].to_numpy(), df[pred_b].to_numpy()


def acc(pred, y):
    return float((pred == y).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison_csv", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--a_name", default="adaptive")
    parser.add_argument("--b_name", default="frame")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_repeats", type=int, default=100)
    parser.add_argument("--test_frac", type=float, default=0.5)
    args = parser.parse_args()

    df = pd.read_csv(args.comparison_csv)

    adaptive_pred, frame_pred = get_preds(df, args.a_name, args.b_name)
    labels = df["label"].to_numpy()
    qtypes = df["question_type"].to_numpy()

    rng = np.random.default_rng(args.seed)
    n = len(df)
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

            if len(cidx) == 0:
                type_choice[qt] = "adaptive"
                continue

            adaptive_acc = acc(adaptive_pred[cidx], labels[cidx])
            frame_acc = acc(frame_pred[cidx], labels[cidx])

            type_choice[qt] = "adaptive" if adaptive_acc >= frame_acc else "frame"

        routed_pred = []

        for i in test_idx:
            if type_choice[qtypes[i]] == "adaptive":
                routed_pred.append(adaptive_pred[i])
            else:
                routed_pred.append(frame_pred[i])

        routed_pred = np.array(routed_pred)

        frame_test = acc(frame_pred[test_idx], labels[test_idx])
        adaptive_test = acc(adaptive_pred[test_idx], labels[test_idx])
        routed_test = acc(routed_pred, labels[test_idx])

        row = {
            "repeat": r,
            "frame_acc": frame_test,
            "adaptive_acc": adaptive_test,
            "calibrated_type_router_acc": routed_test,
            "router_minus_frame": routed_test - frame_test,
            "router_minus_adaptive": routed_test - adaptive_test,
        }

        for qt, choice in type_choice.items():
            row[f"choice_{qt}"] = choice

        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(args.output_csv, index=False)

    print(out[[
        "frame_acc",
        "adaptive_acc",
        "calibrated_type_router_acc",
        "router_minus_frame",
        "router_minus_adaptive",
    ]].describe().to_string())

    print()
    print(f"Router beats frame: {(out['calibrated_type_router_acc'] > out['frame_acc']).mean() * 100:.1f}%")
    print(f"Router beats adaptive: {(out['calibrated_type_router_acc'] > out['adaptive_acc']).mean() * 100:.1f}%")
    print(f"Mean gain over frame: {out['router_minus_frame'].mean():.4f}")
    print(f"Mean gain over adaptive: {out['router_minus_adaptive'].mean():.4f}")
    print(f"Saved: {args.output_csv}")


if __name__ == "__main__":
    main()
