import json
import argparse
import subprocess
from pathlib import Path
from tqdm import tqdm


def load_jsonl(path):
    rows = []
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def find_raw_video(raw_dir: Path, video_id: str):
    candidates = [
        raw_dir / f"{video_id}.mp4",
        raw_dir / f"{video_id}.avi",
        raw_dir / f"{video_id}.mov",
        raw_dir / "Charades_v1_480" / f"{video_id}.mp4",
        raw_dir / "Charades" / f"{video_id}.mp4",
    ]

    for c in candidates:
        if c.exists():
            return c

    hits = list(raw_dir.rglob(f"{video_id}.mp4"))
    if hits:
        return hits[0]

    return None


def cut_clip(input_video, output_clip, start, end, reencode=False):
    output_clip.parent.mkdir(parents=True, exist_ok=True)

    if output_clip.exists() and output_clip.stat().st_size > 0:
        return True, ""

    duration = max(0.1, float(end) - float(start))

    if reencode:
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-i", str(input_video),
            "-t", str(duration),
            "-vf", "scale=320:-2",
            "-r", "8",
            "-an",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            str(output_clip),
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-i", str(input_video),
            "-t", str(duration),
            "-c", "copy",
            str(output_clip),
        ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    ok = result.returncode == 0 and output_clip.exists() and output_clip.stat().st_size > 0

    if not ok:
        return False, result.stderr[-1000:]

    return True, ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw_dir", default="data/star/raw_videos")
    parser.add_argument("--clip_dir", default="data/star/clips")
    parser.add_argument("--reencode", action="store_true")
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)
    raw_dir = Path(args.raw_dir)
    clip_dir = Path(args.clip_dir)

    missing = []
    failed = []
    success = 0

    print(f"Loaded rows: {len(rows)}")
    print(f"Raw video dir: {raw_dir.resolve()}")
    print(f"Clip output dir: {clip_dir.resolve()}")
    print(f"Reencode: {args.reencode}")

    for row in tqdm(rows):
        video_id = row["video_id"]
        raw_video = find_raw_video(raw_dir, video_id)

        if raw_video is None:
            missing.append(video_id)
            continue

        output_clip = clip_dir / f"{row['question_id']}.mp4"

        ok, err = cut_clip(
            input_video=raw_video,
            output_clip=output_clip,
            start=row["start"],
            end=row["end"],
            reencode=args.reencode,
        )

        if ok:
            success += 1
        else:
            failed.append((row["question_id"], err))

    print("\nDone.")
    print(f"Total rows: {len(rows)}")
    print(f"Successful clips: {success}")
    print(f"Missing raw videos: {len(set(missing))}")
    print(f"Failed clips: {len(failed)}")

    if missing:
        print("\nFirst missing raw video IDs:")
        for vid in sorted(set(missing))[:20]:
            print(vid)

    if failed:
        print("\nFirst failed clips:")
        for qid, err in failed[:5]:
            print("QUESTION:", qid)
            print(err)
            print("-" * 60)


if __name__ == "__main__":
    main()