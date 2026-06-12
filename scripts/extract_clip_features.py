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
        raise ValueError(f"No readable frames extracted from: {video_path}")

    return frames


@torch.no_grad()
def extract_features(video_path, model, processor, device, num_frames=32):
    frames = sample_frames(video_path, num_frames=num_frames)

    inputs = processor(
        images=frames,
        return_tensors="pt",
        padding=True
    ).to(device)

    features = model.get_image_features(**inputs)

    # normalize CLIP features
    features = features / features.norm(dim=-1, keepdim=True)

    return features.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--num_frames", type=int, default=32)
    args = parser.parse_args()

    rows = load_jsonl(args.manifest)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Apple Silicon acceleration if available
    if device == "cpu" and torch.backends.mps.is_available():
        device = "mps"

    print(f"Using device: {device}")
    print(f"Rows loaded: {len(rows)}")

    model_name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()

    success = 0
    missing_clips = []
    failed = []

    for row in tqdm(rows):
        clip_path = Path(row["clip_path"])
        feature_path = Path(row["feature_path"])

        feature_path.parent.mkdir(parents=True, exist_ok=True)

        if feature_path.exists() and feature_path.stat().st_size > 0:
            success += 1
            continue

        if not clip_path.exists():
            missing_clips.append(str(clip_path))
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
    print(f"Missing clips: {len(missing_clips)}")
    print(f"Failed extractions: {len(failed)}")

    if missing_clips:
        print("\nFirst missing clips:")
        for x in missing_clips[:10]:
            print(x)

    if failed:
        print("\nFirst failures:")
        for path, err in failed[:5]:
            print(path)
            print(err)
            print("-" * 60)


if __name__ == "__main__":
    main()