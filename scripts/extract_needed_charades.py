import argparse
import zipfile
import tarfile
from pathlib import Path


def load_needed(path):
    return set(Path(path).read_text().splitlines())


def is_needed_file(name, needed):
    filename = Path(name).name
    stem = Path(filename).stem
    suffix = Path(filename).suffix.lower()
    return stem in needed and suffix in {".mp4", ".avi", ".mov", ".mkv"}


def extract_from_zip(archive_path, needed, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as z:
        members = z.namelist()
        selected = [m for m in members if is_needed_file(m, needed)]

        print(f"Archive files: {len(members)}")
        print(f"Selected videos: {len(selected)}")

        for member in selected:
            filename = Path(member).name
            target = output_dir / filename

            if target.exists() and target.stat().st_size > 0:
                continue

            with z.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())

        return selected


def extract_from_tar(archive_path, needed, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    mode = "r:gz" if str(archive_path).endswith((".tar.gz", ".tgz")) else "r"

    selected = []

    with tarfile.open(archive_path, mode) as tar:
        members = tar.getmembers()

        for member in members:
            if member.isfile() and is_needed_file(member.name, needed):
                selected.append(member)

        print(f"Archive files: {len(members)}")
        print(f"Selected videos: {len(selected)}")

        for member in selected:
            filename = Path(member.name).name
            target = output_dir / filename

            if target.exists() and target.stat().st_size > 0:
                continue

            extracted = tar.extractfile(member)
            if extracted is None:
                continue

            with extracted as src, open(target, "wb") as dst:
                dst.write(src.read())

        return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True)
    parser.add_argument("--needed", default="EGM_STAR/data/star/subsets/needed_videos_small.txt")
    parser.add_argument("--output_dir", default="EGM_STAR/data/star/raw_videos")
    args = parser.parse_args()

    archive_path = Path(args.archive)
    output_dir = Path(args.output_dir)
    needed = load_needed(args.needed)

    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    if archive_path.suffix == ".zip":
        selected = extract_from_zip(archive_path, needed, output_dir)
    elif archive_path.suffix in {".tar", ".tgz", ".gz"}:
        selected = extract_from_tar(archive_path, needed, output_dir)
    else:
        raise ValueError(f"Unsupported archive type: {archive_path}")

    found_ids = {Path(s.name if hasattr(s, 'name') else s).stem for s in selected}
    missing = sorted(needed - found_ids)

    print("\nDone.")
    print(f"Needed: {len(needed)}")
    print(f"Extracted/found in archive: {len(found_ids)}")
    print(f"Missing from archive: {len(missing)}")

    if missing:
        print("\nFirst missing:")
        for x in missing[:30]:
            print(x)


if __name__ == "__main__":
    main()