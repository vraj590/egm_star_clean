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

    print("Available columns:")
    print(df.columns.tolist())
    raise ValueError("Could not find logit_0..3 or prob_0..3 columns.")


def normalize_scores(scores, mode):
    if mode == "logits":
        return softmax(scores)
    return scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-8, None)


def predict_from_scores(scores, mode):
    probs = normalize_scores(scores, mode)
    return probs.argmax(axis=1)


def acc(preds, labels):
    return float((preds == labels).mean())


def type_rule_scores(A, B, qtypes, adaptive_types):
    """
    A = frame scores
    B = adaptive scores

    For qtypes in adaptive_types, use adaptive.
    Otherwise, use frame.
    """
    scores = np.zeros_like(A)

    adaptive_types = set(adaptive_types)

    for i, qt in enumerate(qtypes):
        if qt in adaptive_types:
            scores[i] = B[i]
        else:
            scores[i] = A[i]

    return scores


def alpha_scores(A, B, alpha):
    """
    alpha = weight for A/frame.
    1-alpha = weight for B/adaptive.
    """
    return alpha * A + (1.0 - alpha) * B


def learn_type_alphas(A, B, labels, qtypes, calib_idx, mode):
    alphas = np.linspace(0.0, 1.0, 41)
    type_to_alpha = {}

    for qt in sorted(set(qtypes)):
        idx = np.array([i for i in calib_idx if qtypes[i] == qt])

        if len(idx) == 0:
            type_to_alpha[qt] = 0.5
            continue

        best_alpha = None
        best_acc = -1.0

        for alpha in alphas:
            scores = alpha_scores(A[idx], B[idx], alpha)
            preds = predict_from_scores(scores, mode)
            cur_acc = acc(preds, labels[idx])

            if cur_acc > best_acc:
                best_acc = cur_acc
                best_alpha = float(alpha)

        type_to_alpha[qt] = best_alpha

    return type_to_alpha


def apply_type_alphas(A, B, qtypes, type_to_alpha):
    scores = np.zeros_like(A)

    for i, qt in enumerate(qtypes):
        alpha = type_to_alpha.get(qt, 0.5)
        scores[i] = alpha_scores(A[i:i+1], B[i:i+1], alpha)[0]

    return scores


def print_type_acc(name, df, preds, labels):
    temp = df.copy()
    temp[f"{name}_pred"] = preds
    temp[f"{name}_correct"] = (temp[f"{name}_pred"] == labels).astype(int)

    print(f"\n{name} by question type:")
    print(temp.groupby("question_type")[f"{name}_correct"].mean().to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="Frame prediction CSV")
    parser.add_argument("--b", required=True, help="Adaptive prediction CSV")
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

    print(f"Paired examples: {len(df)}")

    A, B, mode = get_scores(df, args.a_name, args.b_name)
    labels = df["label"].to_numpy()
    qtypes = df["question_type"].to_numpy()

    # Full validation diagnostics
    frame_preds_full = predict_from_scores(A, mode)
    adaptive_preds_full = predict_from_scores(B, mode)

    # Rule from observed type behavior:
    # adaptive better on Feasibility / Interaction / Prediction
    # frame better on Sequence
    adaptive_types = ["Feasibility", "Interaction", "Prediction"]
    rule_scores_full = type_rule_scores(A, B, qtypes, adaptive_types)
    rule_preds_full = predict_from_scores(rule_scores_full, mode)

    print("\n=== Full 1000 examples ===")
    print(f"Frame acc:           {acc(frame_preds_full, labels):.4f}")
    print(f"Adaptive acc:        {acc(adaptive_preds_full, labels):.4f}")
    print(f"Type-rule fusion acc:{acc(rule_preds_full, labels):.4f}")

    print_type_acc("type_rule_full", df, rule_preds_full, labels)

    # Calibration / held-out split
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)

    n_calib = int(len(df) * args.calib_frac)
    calib_idx = idx[:n_calib]
    test_idx = idx[n_calib:]

    print("\n=== Calibration / held-out split ===")
    print(f"Calibration examples: {len(calib_idx)}")
    print(f"Test examples: {len(test_idx)}")

    # Baselines on held-out test
    frame_preds_test = predict_from_scores(A[test_idx], mode)
    adaptive_preds_test = predict_from_scores(B[test_idx], mode)

    # Fixed question-type rule on held-out test
    rule_scores_test = type_rule_scores(
        A[test_idx],
        B[test_idx],
        qtypes[test_idx],
        adaptive_types,
    )
    rule_preds_test = predict_from_scores(rule_scores_test, mode)

    # Learned per-type alpha on calibration, evaluated on test
    type_to_alpha = learn_type_alphas(A, B, labels, qtypes, calib_idx, mode)
    learned_scores_test = apply_type_alphas(
        A[test_idx],
        B[test_idx],
        qtypes[test_idx],
        type_to_alpha,
    )
    learned_preds_test = predict_from_scores(learned_scores_test, mode)

    print("\nLearned type alphas from calibration:")
    for qt, alpha in sorted(type_to_alpha.items()):
        print(f"{qt}: alpha_frame={alpha:.3f}, alpha_adaptive={1-alpha:.3f}")

    print("\nHeld-out test results:")
    print(f"Frame test acc:              {acc(frame_preds_test, labels[test_idx]):.4f}")
    print(f"Adaptive test acc:           {acc(adaptive_preds_test, labels[test_idx]):.4f}")
    print(f"Fixed type-rule fusion acc:  {acc(rule_preds_test, labels[test_idx]):.4f}")
    print(f"Learned type-alpha fusion:   {acc(learned_preds_test, labels[test_idx]):.4f}")

    test_df = df.iloc[test_idx].copy()
    print_type_acc("fixed_type_rule_test", test_df, rule_preds_test, labels[test_idx])
    print_type_acc("learned_type_alpha_test", test_df, learned_preds_test, labels[test_idx])

    out = pd.DataFrame([{
        "seed": args.seed,
        "calib_frac": args.calib_frac,
        "n_total": len(df),
        "n_calib": len(calib_idx),
        "n_test": len(test_idx),
        "frame_full_acc": acc(frame_preds_full, labels),
        "adaptive_full_acc": acc(adaptive_preds_full, labels),
        "type_rule_full_acc": acc(rule_preds_full, labels),
        "frame_test_acc": acc(frame_preds_test, labels[test_idx]),
        "adaptive_test_acc": acc(adaptive_preds_test, labels[test_idx]),
        "fixed_type_rule_test_acc": acc(rule_preds_test, labels[test_idx]),
        "learned_type_alpha_test_acc": acc(learned_preds_test, labels[test_idx]),
        **{f"alpha_frame_{qt}": alpha for qt, alpha in type_to_alpha.items()},
    }])

    out.to_csv(args.output_csv, index=False)

    detailed_path = args.output_csv.replace(".csv", "_details.csv")
    details = test_df.copy()
    details["frame_pred"] = frame_preds_test
    details["adaptive_pred"] = adaptive_preds_test
    details["fixed_type_rule_pred"] = rule_preds_test
    details["learned_type_alpha_pred"] = learned_preds_test
    details.to_csv(detailed_path, index=False)

    print(f"\nSaved summary: {args.output_csv}")
    print(f"Saved details: {detailed_path}")


if __name__ == "__main__":
    main()
