import argparse
import subprocess
from pathlib import Path


def run(cmd):
    print("\nRunning:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_n", type=int, default=3000)
    parser.add_argument("--val_n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--archive", type=str, default="../Charades_v1_480.zip")
    args = parser.parse_args()

    train_json = f"data/star/subsets/train_subset_{args.train_n}.jsonl"
    val_json = f"data/star/subsets/val_subset_{args.val_n}.jsonl"
    needed_txt = f"data/star/subsets/needed_videos_{args.train_n}.txt"

    # 1. Make subsets
    run([
        "python3", "scripts/make_star_subset.py",
        "--input_json", "data/star/annotations/STAR_train.json",
        "--output_jsonl", train_json,
        "--max_samples", str(args.train_n),
        "--seed", str(args.seed),
    ])

    run([
        "python3", "scripts/make_star_subset.py",
        "--input_json", "data/star/annotations/STAR_val.json",
        "--output_jsonl", val_json,
        "--max_samples", str(args.val_n),
        "--seed", str(args.seed),
    ])

    # 2. Combine needed video IDs
    train_videos = Path(train_json).with_suffix(".videos.txt")
    val_videos = Path(val_json).with_suffix(".videos.txt")

    needed = sorted(
        set(train_videos.read_text().splitlines())
        | set(val_videos.read_text().splitlines())
    )

    Path(needed_txt).write_text("\n".join(needed) + "\n")
    print(f"\nSaved needed video list: {needed_txt}")
    print(f"Needed videos: {len(needed)}")

    # 3. Extract raw videos
    run([
        "python3", "scripts/extract_needed_charades.py",
        "--archive", args.archive,
        "--needed", needed_txt,
        "--output_dir", "data/star/raw_videos",
    ])

    # 4. Cut clips
    run([
        "python3", "scripts/cut_star_clips.py",
        "--manifest", train_json,
        "--raw_dir", "data/star/raw_videos",
        "--clip_dir", "data/star/clips",
        "--reencode",
    ])

    run([
        "python3", "scripts/cut_star_clips.py",
        "--manifest", val_json,
        "--raw_dir", "data/star/raw_videos",
        "--clip_dir", "data/star/clips",
        "--reencode",
    ])

    # 5. Extract CLIP features
    run([
        "python3", "scripts/extract_clip_features.py",
        "--manifest", train_json,
        "--num_frames", "32",
    ])

    run([
        "python3", "scripts/extract_clip_features.py",
        "--manifest", val_json,
        "--num_frames", "32",
    ])

    print("\nDone.")
    print(f"Train manifest: {train_json}")
    print(f"Val manifest:   {val_json}")


if __name__ == "__main__":
    main()