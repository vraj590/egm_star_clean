import argparse
import json
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F


def softmax_np(x):
    x = x - np.max(x, axis=1, keepdims=True)
    ex = np.exp(x)
    return ex / np.sum(ex, axis=1, keepdims=True)


def entropy_np(p):
    p = np.clip(p, 1e-8, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def margin_np(p):
    sorted_p = np.sort(p, axis=1)
    return sorted_p[:, -1] - sorted_p[:, -2]


def load_pair(frame_csv, adaptive_csv, frame_name="frame", adaptive_name="adaptive"):
    frame = pd.read_csv(frame_csv)
    adaptive = pd.read_csv(adaptive_csv)

    df = frame.merge(
        adaptive,
        on=["question_id", "question_type", "label"],
        suffixes=(f"_{frame_name}", f"_{adaptive_name}"),
    )

    frame_logit_cols = [f"logit_{i}_{frame_name}" for i in range(4)]
    adaptive_logit_cols = [f"logit_{i}_{adaptive_name}" for i in range(4)]

    frame_prob_cols = [f"prob_{i}_{frame_name}" for i in range(4)]
    adaptive_prob_cols = [f"prob_{i}_{adaptive_name}" for i in range(4)]

    if all(c in df.columns for c in frame_logit_cols + adaptive_logit_cols):
        frame_logits = df[frame_logit_cols].to_numpy(dtype=np.float32)
        adaptive_logits = df[adaptive_logit_cols].to_numpy(dtype=np.float32)
    elif all(c in df.columns for c in frame_prob_cols + adaptive_prob_cols):
        frame_probs = df[frame_prob_cols].to_numpy(dtype=np.float32)
        adaptive_probs = df[adaptive_prob_cols].to_numpy(dtype=np.float32)
        frame_logits = np.log(np.clip(frame_probs, 1e-8, 1.0))
        adaptive_logits = np.log(np.clip(adaptive_probs, 1e-8, 1.0))
    else:
        print("Available columns:")
        print(df.columns.tolist())
        raise ValueError("Could not find logits/probs columns.")

    labels = df["label"].to_numpy(dtype=np.int64)
    qtypes = df["question_type"].astype(str).to_numpy()

    return df, frame_logits, adaptive_logits, labels, qtypes


def build_gate_features(frame_logits, adaptive_logits, qtypes, qtype_to_idx):
    frame_probs = softmax_np(frame_logits)
    adaptive_probs = softmax_np(adaptive_logits)

    n = len(qtypes)
    num_types = len(qtype_to_idx)

    qtype_onehot = np.zeros((n, num_types), dtype=np.float32)
    for i, qt in enumerate(qtypes):
        qtype_onehot[i, qtype_to_idx.get(qt, 0)] = 1.0

    frame_conf = frame_probs.max(axis=1, keepdims=True)
    adaptive_conf = adaptive_probs.max(axis=1, keepdims=True)

    frame_margin = margin_np(frame_probs).reshape(-1, 1)
    adaptive_margin = margin_np(adaptive_probs).reshape(-1, 1)

    frame_ent = entropy_np(frame_probs).reshape(-1, 1)
    adaptive_ent = entropy_np(adaptive_probs).reshape(-1, 1)

    frame_pred = frame_probs.argmax(axis=1)
    adaptive_pred = adaptive_probs.argmax(axis=1)
    disagree = (frame_pred != adaptive_pred).astype(np.float32).reshape(-1, 1)

    # Features available at inference time.
    X = np.concatenate(
        [
            qtype_onehot,
            frame_conf,
            adaptive_conf,
            frame_margin,
            adaptive_margin,
            frame_ent,
            adaptive_ent,
            disagree,
        ],
        axis=1,
    ).astype(np.float32)

    return X


class GateNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        # alpha = frame weight
        return torch.sigmoid(self.net(x)).squeeze(-1)


def eval_gate(model, X, frame_logits, adaptive_logits, labels, qtypes=None):
    model.eval()

    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32)
        F_t = torch.tensor(frame_logits, dtype=torch.float32)
        A_t = torch.tensor(adaptive_logits, dtype=torch.float32)
        y_t = torch.tensor(labels, dtype=torch.long)

        alpha = model(X_t).unsqueeze(-1)
        logits = alpha * F_t + (1.0 - alpha) * A_t

        loss = F.cross_entropy(logits, y_t).item()
        preds = logits.argmax(dim=-1).cpu().numpy()
        acc = float((preds == labels).mean())
        alpha_np = alpha.squeeze(-1).cpu().numpy()

    type_acc = {}
    type_alpha = {}

    if qtypes is not None:
        for qt in sorted(set(qtypes)):
            idx = np.where(qtypes == qt)[0]
            type_acc[qt] = float((preds[idx] == labels[idx]).mean())
            type_alpha[qt] = float(alpha_np[idx].mean())

    return {
        "loss": loss,
        "acc": acc,
        "preds": preds,
        "alpha": alpha_np,
        "type_acc": type_acc,
        "type_alpha": type_alpha,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_frame", required=True)
    parser.add_argument("--train_adaptive", required=True)
    parser.add_argument("--val_frame", required=True)
    parser.add_argument("--val_adaptive", required=True)

    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--details_csv", required=True)

    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_df, train_F, train_A, train_y, train_qtypes = load_pair(
        args.train_frame,
        args.train_adaptive,
    )

    val_df, val_F, val_A, val_y, val_qtypes = load_pair(
        args.val_frame,
        args.val_adaptive,
    )

    qtypes = sorted(set(train_qtypes) | set(val_qtypes))
    qtype_to_idx = {qt: i for i, qt in enumerate(qtypes)}

    X_train = build_gate_features(train_F, train_A, train_qtypes, qtype_to_idx)
    X_val = build_gate_features(val_F, val_A, val_qtypes, qtype_to_idx)

    model = GateNet(input_dim=X_train.shape[1], hidden_dim=args.hidden_dim)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    F_train_t = torch.tensor(train_F, dtype=torch.float32)
    A_train_t = torch.tensor(train_A, dtype=torch.float32)
    y_train_t = torch.tensor(train_y, dtype=torch.long)

    best_val_acc = -1.0
    best_state = None
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()

        alpha = model(X_train_t).unsqueeze(-1)
        logits = alpha * F_train_t + (1.0 - alpha) * A_train_t

        loss = F.cross_entropy(logits, y_train_t)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == 1:
            train_metrics = eval_gate(model, X_train, train_F, train_A, train_y, train_qtypes)
            val_metrics = eval_gate(model, X_val, val_F, val_A, val_y, val_qtypes)

            if val_metrics["acc"] > best_val_acc:
                best_val_acc = val_metrics["acc"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch

            print(
                f"Epoch {epoch:03d} | "
                f"train loss {train_metrics['loss']:.4f} acc {train_metrics['acc']:.4f} | "
                f"val loss {val_metrics['loss']:.4f} acc {val_metrics['acc']:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    train_metrics = eval_gate(model, X_train, train_F, train_A, train_y, train_qtypes)
    val_metrics = eval_gate(model, X_val, val_F, val_A, val_y, val_qtypes)

    # Baselines
    frame_val_preds = val_F.argmax(axis=1)
    adaptive_val_preds = val_A.argmax(axis=1)

    frame_val_acc = float((frame_val_preds == val_y).mean())
    adaptive_val_acc = float((adaptive_val_preds == val_y).mean())

    print("\n=== Final ===")
    print(f"Best epoch: {best_epoch}")
    print(f"Frame val acc:    {frame_val_acc:.4f}")
    print(f"Adaptive val acc: {adaptive_val_acc:.4f}")
    print(f"Gate val acc:     {val_metrics['acc']:.4f}")

    print("\nMean frame weight alpha by question type:")
    for qt, alpha in val_metrics["type_alpha"].items():
        print(f"{qt}: alpha_frame={alpha:.3f}, alpha_adaptive={1-alpha:.3f}")

    print("\nGate accuracy by question type:")
    for qt, acc in val_metrics["type_acc"].items():
        print(f"{qt}: {acc:.4f}")

    summary = {
        "best_epoch": best_epoch,
        "frame_val_acc": frame_val_acc,
        "adaptive_val_acc": adaptive_val_acc,
        "gate_val_acc": val_metrics["acc"],
        "qtype_to_idx": json.dumps(qtype_to_idx),
    }

    for qt, alpha in val_metrics["type_alpha"].items():
        summary[f"alpha_frame_{qt}"] = alpha
        summary[f"alpha_adaptive_{qt}"] = 1.0 - alpha

    for qt, acc in val_metrics["type_acc"].items():
        summary[f"acc_{qt}"] = acc

    pd.DataFrame([summary]).to_csv(args.output_csv, index=False)

    details = val_df.copy()
    details["frame_pred"] = frame_val_preds
    details["adaptive_pred"] = adaptive_val_preds
    details["gate_pred"] = val_metrics["preds"]
    details["gate_alpha_frame"] = val_metrics["alpha"]
    details["gate_correct"] = (details["gate_pred"] == details["label"]).astype(int)

    details.to_csv(args.details_csv, index=False)

    print(f"\nSaved summary: {args.output_csv}")
    print(f"Saved details: {args.details_csv}")


if __name__ == "__main__":
    main()
