import json
import random
import argparse
from pathlib import Path


def get_question_type(question_id: str) -> str:
    # Example: Interaction_T1_4 -> Interaction
    return question_id.split("_")[0]


def find_label(choices, answer):
    for c in choices:
        if c["choice"].strip() == answer.strip():
            return int(c["choice_id"])

    # fallback if exact text mismatch
    answer_norm = answer.strip().lower()
    for c in choices:
        if c["choice"].strip().lower() == answer_norm:
            return int(c["choice_id"])

    return None


def convert_item(item):
    question_id = item["question_id"]
    video_id = item["video_id"]

    choices_text = [c["choice"] for c in item["choices"]]
    label = find_label(item["choices"], item["answer"])

    if label is None:
        return None

    return {
        "question_id": question_id,
        "video_id": video_id,
        "start": float(item["start"]),
        "end": float(item["end"]),
        "question": item["question"],
        "choices": choices_text,
        "label": label,
        "answer": item["answer"],
        "question_type": get_question_type(question_id),
        "clip_path": f"data/star/clips/{question_id}.mp4",
        "feature_path": f"data/star/features/{question_id}.pt",
    }


def build_subset(input_json, output_jsonl, max_samples, keep_types=None, seed=42):
    random.seed(seed)

    with open(input_json, "r") as f:
        data = json.load(f)

    rows = []

    for item in data:
        qtype = get_question_type(item["question_id"])

        if keep_types is not None and qtype not in keep_types:
            continue

        row = convert_item(item)
        if row is not None:
            rows.append(row)

    random.shuffle(rows)

    if max_samples is not None:
        rows = rows[:max_samples]

    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with open(output_jsonl, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    unique_videos = sorted(set(r["video_id"] for r in rows))

    print(f"Saved: {output_jsonl}")
    print(f"Samples: {len(rows)}")
    print(f"Unique videos: {len(unique_videos)}")
    print("Question type counts:")

    counts = {}
    for r in rows:
        counts[r["question_type"]] = counts.get(r["question_type"], 0) + 1

    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")

    video_list_path = output_jsonl.with_suffix(".videos.txt")
    with open(video_list_path, "w") as f:
        for vid in unique_videos:
            f.write(vid + "\n")

    print(f"Video list saved: {video_list_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", required=True)
    parser.add_argument("--output_jsonl", required=True)
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--types",
        nargs="*",
        default=["Interaction", "Sequence", "Prediction", "Feasibility"]
    )
    args = parser.parse_args()

    build_subset(
        input_json=args.input_json,
        output_jsonl=args.output_jsonl,
        max_samples=args.max_samples,
        keep_types=set(args.types) if args.types else None,
        seed=args.seed,
)