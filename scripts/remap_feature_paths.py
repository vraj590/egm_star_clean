import json
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--feature_dir", required=True)
    args = parser.parse_args()

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with open(args.input_jsonl, "r") as fin, open(out_path, "w") as fout:
        for line in fin:
            if not line.strip():
                continue

            row = json.loads(line)
            qid = row["question_id"]

            row["feature_path"] = str(Path(args.feature_dir) / f"{qid}.pt")

            fout.write(json.dumps(row) + "\n")
            count += 1

    print(f"Saved: {out_path}")
    print(f"Rows: {count}")


if __name__ == "__main__":
    main()