import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_json", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--max_examples", type=int, default=12)
    args = parser.parse_args()

    with open(args.summary_json, "r") as f:
        rows = json.load(f)

    # Prefer Sequence and Interaction examples
    preferred = []
    for qtype in ["Sequence", "Interaction", "Prediction", "Feasibility"]:
        preferred.extend([r for r in rows if r["question_type"] == qtype])

    selected = preferred[:args.max_examples]

    out = []
    for r in selected:
        out.append({
            "question_id": r["question_id"],
            "question_type": r["question_type"],
            "question": r["question"],
            "correct_answer": r["correct_choice_text"],
            "predicted_answer": r["predicted_choice_text"],
            "num_events": r["num_events"],
            "attention_plot": r["correct_attention_plot"],
            "choices": " | ".join(r["choices"]),
        })

    df = pd.DataFrame(out)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)

    print(df.to_string(index=False))
    print(f"\nSaved: {args.output_csv}")


if __name__ == "__main__":
    main()