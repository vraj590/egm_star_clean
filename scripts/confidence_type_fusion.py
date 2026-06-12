import argparse
import pandas as pd
import numpy as np


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def get_probs(df, a_name, b_name):
    logit_cols_a = [f"logit_{i}_{a_name}" for i in range(4)]
    logit_cols_b = [f"logit_{i}_{b_name}" for i in range(4)]

    prob_cols_a = [f"prob_{i}_{a_name}" for i in range(4)]
    prob_cols_b = [f"prob_{i}_{b_name}" for i in range(4)]

    if all(c in df.columns for c in logit_cols_a + logit_cols_b):
        A = softmax(df[logit_cols_a].to_numpy())
        B = softmax(df[logit_cols_b].to_numpy())
        return A, B

    if all(c in df.columns for c in prob_cols_a + prob_cols_b):
        A = df[prob_cols_a].to_numpy()
        B = df[prob_cols_b].to_numpy()
        A = A / np.clip(A.sum(axis=1, keepdims=True), 1e-8, None)
        B = B / np.clip(B.sum(axis=1, keepdims=True), 1e-8, None)
        return A, B

    print(df.columns.tolist())
    raise ValueError("Could not find logits/probs.")


def acc(preds, labels):
    return float((preds == labels).mean())


def margin(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def learn_type_alphas(A, B, labels, qtypes, calib_idx, alphas):
    out = {}

    for qt in sorted(set(qtypes)):
        idx = np.array([i for i in calib_idx if qtypes[i] == qt])
        if len(idx) == 0:
            out[qt] = 0.5
            continue

        best_alpha = 0.5
        best_acc = -1.0

        for alpha in alphas:
            probs = alpha * A[idx] + (1.0 - alpha) * B[idx]
            preds = probs.argmax(axis=1)
            cur = acc(preds, labels[idx])

            if cur > best_acc:
                best_acc = cur
                best_alpha = float(alpha)

        out[qt] = best_alpha

    return out


def apply_type_alpha(A, B, qtypes, type_alphas):
    probs = np.zeros_like(A)
    for i, qt in enumerate(qtypes):
        alpha = type_alphas.get(qt, 0.5)
        probs[i] = alpha * A[i] + (1.0 - alpha) * B[i]
    return probs


def apply_confidence_override(A, B, qtypes, type_alphas, tau):
    """
    A = frame probs
    B = adaptive probs

    Start with type-alpha fusion.
    If one model has margin advantage > tau, trust that model.
    """
    base = apply_type_alpha(A, B, qtypes, type_alphas)

    margin_a = margin(A)
    margin_b = margin(B)

    probs = base.copy()

    use_a = (margin_a - margin_b) > tau
    use_b = (margin_b - margin_a) > tau

    probs[use_a] = A[use_a]
    probs[use_b] = B[use_b]

    return probs


def fixed_type_rule(A, B, qtypes):
    adaptive_types = {"Feasibility", "Interaction", "Prediction"}
    probs = np.zeros_like(A)

    for i, qt in enumerate(qtypes):
        probs[i] = B[i] if qt in adaptive_types else A[i]

    return probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", required=True)
    parser.add_argument("--adaptive", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--a_name", default="frame")
    parser.add_argument("--b_name", default="adaptive")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_repeats", type=int, default=100)
    parser.add_argument("--test_frac", type=float, default=0.5)
    args = parser.parse_args()

    frame = pd.read_csv(args.frame)
    adaptive = pd.read_csv(args.adaptive)

    df = frame.merge(
        adaptive,
        on=["question_id", "question_type", "label"],
        suffixes=(f"_{args.a_name}", f"_{args.b_name}")
    )

    print(f"Paired examples: {len(df)}")

    A, B = get_probs(df, args.a_name, args.b_name)
    labels = df["label"].to_numpy()
    qtypes = df["question_type"].to_numpy()

    alphas = np.linspace(0.0, 1.0, 41)
    taus = np.linspace(0.0, 0.5, 26)

    rng = np.random.default_rng(args.seed)
    n = len(df)
    test_n = int(n * args.test_frac)

    rows = []

    for r in range(args.n_repeats):
        idx = np.arange(n)
        rng.shuffle(idx)

        test_idx = idx[:test_n]
        calib_idx = idx[test_n:]

        type_alphas = learn_type_alphas(A, B, labels, qtypes, calib_idx, alphas)

        # tune tau on calibration
        best_tau = 0.0
        best_calib = -1.0

        for tau in taus:
            calib_probs = apply_confidence_override(
                A[calib_idx],
                B[calib_idx],
                qtypes[calib_idx],
                type_alphas,
                tau,
            )
            calib_preds = calib_probs.argmax(axis=1)
            cur = acc(calib_preds, labels[calib_idx])

            if cur > best_calib:
                best_calib = cur
                best_tau = float(tau)

        frame_acc = acc(A[test_idx].argmax(axis=1), labels[test_idx])
        adaptive_acc = acc(B[test_idx].argmax(axis=1), labels[test_idx])

        fixed_probs = fixed_type_rule(A[test_idx], B[test_idx], qtypes[test_idx])
        fixed_acc = acc(fixed_probs.argmax(axis=1), labels[test_idx])

        soft_probs = apply_type_alpha(
            A[test_idx],
            B[test_idx],
            qtypes[test_idx],
            type_alphas,
        )
        soft_acc = acc(soft_probs.argmax(axis=1), labels[test_idx])

        conf_probs = apply_confidence_override(
            A[test_idx],
            B[test_idx],
            qtypes[test_idx],
            type_alphas,
            best_tau,
        )
        conf_acc = acc(conf_probs.argmax(axis=1), labels[test_idx])

        row = {
            "repeat": r,
            "frame_acc": frame_acc,
            "adaptive_acc": adaptive_acc,
            "fixed_type_acc": fixed_acc,
            "soft_type_alpha_acc": soft_acc,
            "confidence_type_acc": conf_acc,
            "soft_minus_frame": soft_acc - frame_acc,
            "conf_minus_frame": conf_acc - frame_acc,
            "conf_minus_fixed": conf_acc - fixed_acc,
            "conf_minus_soft": conf_acc - soft_acc,
            "best_tau": best_tau,
            "calib_acc_for_tau": best_calib,
        }

        for qt, alpha in type_alphas.items():
            row[f"alpha_frame_{qt}"] = alpha
            row[f"alpha_adaptive_{qt}"] = 1.0 - alpha

        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(args.output_csv, index=False)

    cols = [
        "frame_acc",
        "adaptive_acc",
        "fixed_type_acc",
        "soft_type_alpha_acc",
        "confidence_type_acc",
        "soft_minus_frame",
        "conf_minus_frame",
        "conf_minus_fixed",
        "conf_minus_soft",
        "best_tau",
    ]

    print("\nSummary:")
    print(out[cols].describe().to_string())

    print()
    print(f"Fixed beats frame: {(out['fixed_type_acc'] > out['frame_acc']).mean() * 100:.1f}%")
    print(f"Soft beats frame: {(out['soft_type_alpha_acc'] > out['frame_acc']).mean() * 100:.1f}%")
    print(f"Confidence beats frame: {(out['confidence_type_acc'] > out['frame_acc']).mean() * 100:.1f}%")
    print(f"Confidence beats fixed: {(out['confidence_type_acc'] > out['fixed_type_acc']).mean() * 100:.1f}%")
    print(f"Confidence beats soft: {(out['confidence_type_acc'] > out['soft_type_alpha_acc']).mean() * 100:.1f}%")

    print(f"\nSaved: {args.output_csv}")


if __name__ == "__main__":
    main()
