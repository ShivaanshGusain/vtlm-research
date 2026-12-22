"""Deterministic, image-disjoint yes/no pilot from official VQA v2 files."""
import argparse
import hashlib
import json
import random
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

BASE = "https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/"
FILES = ("v2_Questions_Val_mscoco.zip", "v2_Annotations_Val_mscoco.zip",
         "v2_Complementary_Pairs_Val_mscoco.zip")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path):
    if path.exists():
        return
    tmp = path.with_suffix(".part")
    print(f"Downloading {url}", flush=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
                size = src.headers.get("Content-Length")
                if size and tmp.stat().st_size != int(size):
                    raise ConnectionError("Truncated download")
            if path.suffix == ".zip" and not zipfile.is_zipfile(tmp):
                raise ValueError(f"Expected a zip from {url}")
            if path.suffix == ".jpg":
                with tmp.open("rb") as f:
                    if f.read(2) != bytes.fromhex("ffd8"):
                        raise ValueError(f"Expected a JPEG from {url}")
            tmp.replace(path)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        name, = [n for n in z.namelist() if n.endswith(".json") and not n.startswith("__")]
        with z.open(name) as f:
            return json.load(f)


def select(questions, annotations, pairs, count, seed):
    q = {x["question_id"]: x for x in questions}
    labels = {}
    for item in annotations:
        if item["answer_type"] != "yes/no" or len(item["answers"]) != 10:
            continue
        votes = Counter(a["answer"].strip().lower().rstrip(".!") for a in item["answers"])
        for label in ("yes", "no"):
            if votes[label] >= 8:
                key = item["question_id"]
                if q[key]["image_id"] != item["image_id"]:
                    raise ValueError(f"Image mismatch for {key}")
                labels[key] = dict(q[key], label=label, votes=votes[label])
    rng = random.Random(seed)
    order = list(pairs)
    rng.shuffle(order)
    seen, chosen = set(), []
    for left, right in order:
        if left not in labels or right not in labels:
            continue
        a, b = labels[left], labels[right]
        ids = {a["image_id"], b["image_id"]}
        if (len(ids) != 2 or seen & ids or a["label"] == b["label"]
                or a["question"].strip() != b["question"].strip()):
            continue
        seen.update(ids)
        chosen.append([a, b] if rng.randrange(2) else [b, a])
        if len(chosen) == count:
            return chosen
    raise ValueError(f"Only {len(chosen)} eligible pairs for {count} requested")


def image_name(row):
    return f"COCO_val2014_{row['image_id']:012d}.jpg"


def validate(m):
    seen = set()
    for group in ("calibration", "replay", "evaluation"):
        if not m[group]:
            raise ValueError(f"Empty {group}")
        for a, b in m[group]:
            if {a["label"], b["label"]} != {"yes", "no"} or a["question"].strip() != b["question"].strip():
                raise ValueError("Invalid complementary pair")
            for row in (a, b):
                if row["image_id"] in seen:
                    raise ValueError("Image overlap")
                seen.add(row["image_id"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--download", action="store_true", help="Fetch missing official VQA archives")
    ap.add_argument("--images", choices=["local", "selected", "archive"], default="local",
                    help="Use existing val2014, fetch selected JPEGs, or use/download full zip")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    root = args.directory
    photos = root / "val2014"
    photos.mkdir(parents=True, exist_ok=True)
    if args.download:
        for name in FILES:
            fetch(BASE + name, root / name)
    seed = 1729
    # Smoke uses only the beginning of pilot calibration, never locked evaluation.
    # Amendment 1 (before any outcome): 1,000 evaluation pairs; 200 gave about ±6-point intervals.
    cal, replay, test = (2, 1, 2) if args.smoke else (64, 4, 1000)
    pairs = select(read_zip(root / FILES[0])["questions"],
                   read_zip(root / FILES[1])["annotations"], read_zip(root / FILES[2]),
                   cal + replay + test, seed)
    m = dict(seed=seed, smoke=args.smoke, calibration=pairs[:cal],
             replay=pairs[cal:cal+replay], evaluation=pairs[cal+replay:],
             archives={name: digest(root / name) for name in FILES})
    validate(m)
    if args.images == "archive":
        archive = root / "val2014.zip"
        fetch("https://s3.amazonaws.com/images.cocodataset.org/zips/val2014.zip", archive)
        with zipfile.ZipFile(archive) as z:
            for pair in pairs:
                for row in pair:
                    name = image_name(row)
                    if not (photos / name).exists():
                        (photos / name).write_bytes(z.read("val2014/" + name))
    for pair in pairs:
        for row in pair:
            path = photos / image_name(row)
            if args.images == "selected":
                fetch("https://s3.amazonaws.com/images.cocodataset.org/val2014/" + path.name, path)
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing {path}. Supply COCO val2014 or use --images archive")
            row["sha256"] = digest(path)
    out = root / ("smoke.json" if args.smoke else "pilot.json")
    out.write_text(json.dumps(m, indent=2))
    print(f"{out}: {2*cal} calibration images, {2*replay} replay images, {test} test pairs")


if __name__ == "__main__":
    main()
