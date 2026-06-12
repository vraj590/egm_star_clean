import json
import argparse
from pathlib import Path

import cv2
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel


def load_jsonl(path):
    rows = []
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sample_frames(video_path, num_frames=32):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        raise ValueError(f"No frames found in video: {video_path}")

    indices = torch.linspace(0, total_frames - 1, steps=num_frames).long().tolist()

    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = cap.read()

        if not success:
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame))

    cap.release()

    if len(frames) == 0:
        raise ValueError(f"No readable frames from video: {video_path}")

    return frames


@torch.no_grad()
def extract_features(video_path, model, processor, device, num_frames):
    frames = sample_frames(video_path, num_frames=num_frames)

    inputs = processor(
        images=frames,
        return_tensors="pt",
        padding=True,
    ).to(device)

    features = model.get_image_features(**inputs)

    features = features / features.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    return features.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--clip_dir", default="data/star/clips")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", default="openai/clip-vit-large-patch14")
    parser.add_argument("--num_frames", type=int, default=32)
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cpu" and torch.backends.mps.is_available():
        device = "mps"

    print(f"Using device: {device}")
    print(f"Model: {args.model_name}")
    print(f"Rows loaded: {len(rows)}")
    print(f"Output dir: {args.output_dir}")

    model = CLIPModel.from_pretrained(args.model_name).to(device)
    processor = CLIPProcessor.from_pretrained(args.model_name)
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    success = 0
    missing = []
    failed = []

    for row in tqdm(rows):
        qid = row["question_id"]

        clip_path = Path(row.get("clip_path", Path(args.clip_dir) / f"{qid}.mp4"))
        feature_path = output_dir / f"{qid}.pt"

        if feature_path.exists() and feature_path.stat().st_size > 0:
            success += 1
            continue

        if not clip_path.exists():
            missing.append(str(clip_path))
            continue

        try:
            feats = extract_features(
                video_path=clip_path,
                model=model,
                processor=processor,
                device=device,
                num_frames=args.num_frames,
            )

            torch.save(feats, feature_path)
            success += 1

        except Exception as e:
            failed.append((str(clip_path), str(e)))

    print("\nDone.")
    print(f"Total rows: {len(rows)}")
    print(f"Successful feature files: {success}")
    print(f"Missing clips: {len(missing)}")
    print(f"Failed: {len(failed)}")

    if missing:
        print("\nFirst missing:")
        for x in missing[:10]:
            print(x)

    if failed:
        print("\nFirst failures:")
        for path, err in failed[:5]:
            print(path)
            print(err)
            print("-" * 60)


if __name__ == "__main__":
    main()