import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="First prediction CSV")
    parser.add_argument("--b", required=True, help="Second prediction CSV")
    parser.add_argument("--a_name", default="model_a")
    parser.add_argument("--b_name", default="model_b")
    parser.add_argument("--output_csv", required=True)
    args = parser.parse_args()

    a = pd.read_csv(args.a)
    b = pd.read_csv(args.b)

    merged = a.merge(
        b,
        on=["question_id", "question_type", "label"],
        suffixes=(f"_{args.a_name}", f"_{args.b_name}")
    )

    a_correct = f"correct_{args.a_name}"
    b_correct = f"correct_{args.b_name}"

    print("Total paired examples:", len(merged))

    print(f"{args.a_name} correct:", merged[a_correct].sum())
    print(f"{args.b_name} correct:", merged[b_correct].sum())

    print("\nCases where A correct, B wrong:")
    print(((merged[a_correct] == 1) & (merged[b_correct] == 0)).sum())

    print("\nCases where B correct, A wrong:")
    print(((merged[a_correct] == 0) & (merged[b_correct] == 1)).sum())

    print("\nBy question type:")
    for qtype, group in merged.groupby("question_type"):
        a_acc = group[a_correct].mean()
        b_acc = group[b_correct].mean()
        print(f"{qtype}: {args.a_name}={a_acc:.4f}, {args.b_name}={b_acc:.4f}, n={len(group)}")

    merged.to_csv(args.output_csv, index=False)
    print(f"\nSaved comparison to: {args.output_csv}")


if __name__ == "__main__":
    main()