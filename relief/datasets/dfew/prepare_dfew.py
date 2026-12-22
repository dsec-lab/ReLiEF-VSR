"""Prepare official DFEW clip folds and read on-demand controlled x4 RGB pairs."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from relief.data.video_data import image_files


CLASSES = ("happy", "sad", "neutral", "angry", "surprise", "disgust", "fear")
IMAGES = {".jpg", ".jpeg", ".png"}
FIELDS = ("clip_id", "split", "label", "frames_dir", "fold", "n_frames")
REFERENCE_SIZE = (224, 224)
SOURCE_SIZES = {REFERENCE_SIZE, (256, 256)}
REFERENCE_PREPROCESSING = ("Keep native 224x224 RGB pixels. Resize aligned 256x256 RGB8 to 224x224 "
                           "with Pillow BICUBIC over the full frame before the 4x4 block mean.")


def frame_paths(frames_dir):
    return tuple(image_files(Path(frames_dir)).values())


def check_source_frame(image, path):
    if image.size not in SOURCE_SIZES:
        raise ValueError(f"{path}: expected an aligned 224x224 or 256x256 source frame, got {image.size}")
    if image.mode not in ("RGB", "L"):
        raise ValueError(f"{path}: expected an 8-bit RGB or grayscale source frame, got {image.mode}")


def load_pair(paths):
    """Read the common 224x224 RGB reference, then generate the corresponding 56x56 LR."""
    pixels = []
    for path in paths:
        with Image.open(path) as image:
            check_source_frame(image, path)
            rgb = image.convert("RGB")
            if rgb.size != REFERENCE_SIZE:
                rgb = rgb.resize(REFERENCE_SIZE, resample=Image.Resampling.BICUBIC)
            pixels.append(np.asarray(rgb).transpose(2, 0, 1))
    if not pixels:
        raise ValueError("Empty frame window")
    source = np.ascontiguousarray(np.stack(pixels), dtype=np.float32) / 255
    low = source.reshape(len(pixels), 3, 56, 4, 56, 4).mean(axis=(3, 5))
    return np.ascontiguousarray(low), source


def normalized(name):
    return name.lower().replace("×", "x")


def frame_source(root, supplied):
    if supplied:
        source = Path(supplied).resolve()
        if not source.is_dir() and not (source.is_file() and source.suffix.lower() == ".zip"):
            raise ValueError(f"Expected a frame directory or ZIP, got {source}")
        return source
    clip = root / "Clip"
    if not clip.is_dir():
        raise ValueError(f"Missing {clip}; give --frames-root for another aligned 224x224 layout")
    matches = [p for p in clip.iterdir() if normalized(p.name) == "clip_224x224" and p.is_dir()]
    if not matches:
        matches = [p for p in clip.glob("*.zip") if normalized(p.stem) == "clip_224x224"]
    if len(matches) != 1:
        layout = ", ".join(sorted(x.name for x in clip.iterdir())[:20])
        raise ValueError(f"Select one aligned 224x224 input with --frames-root; {clip} contains: {layout}. "
                         "For other archive formats, unpack the aligned frames first.")
    return matches[0]


def split_key(path):
    """Identify only fold split tables, ignoring vote/distribution and macOS sidecar files."""
    parts = [part.lower() for part in path.parts]
    if any(part.startswith(".") or part == "__macosx" or "multi-label" in part
           or "distribution" in part or "vote" in part for part in parts):
        return None
    name = path.stem.lower()
    for split in ("train", "test"):
        flat = re.fullmatch(rf"(?:single[-_]?)?{split}(?:\(single-labeled\))?[-_]?(?:set[-_]?)?0?([1-5])", name)
        nested = re.fullmatch(r"set[-_]?0?([1-5])", name)
        target_folder = any(p in {split, f"{split}(single-labeled)", f"single_{split}"} for p in parts[:-1])
        match = flat or (nested if target_folder else None)
        if match:
            return int(match.group(1)), split
    return None


def archive_tables(archive, prefix, wanted):
    pwd = os.environ.get("DFEW_ZIP_PASSWORD", "").encode() or None
    for item in archive.infolist():
        path = prefix / PurePosixPath(item.filename.replace("\\", "/"))
        if item.is_dir() or any(p.startswith(".") or p.lower() == "__macosx" for p in path.parts):
            continue
        if path.suffix.lower() == ".csv" and split_key(path) in wanted:
            yield path, archive.read(item, pwd=pwd)
        elif path.suffix.lower() == ".zip":
            with ZipFile(io.BytesIO(archive.read(item, pwd=pwd))) as nested:
                yield from archive_tables(nested, path.with_suffix(""), wanted)


def split_tables(root, folds):
    wanted = {(fold, split) for fold in folds for split in ("train", "test")}
    tables, origins = {}, {}
    def add(path, data):
        key = split_key(path)
        rows = {}
        handle = io.StringIO(data.decode("utf-8-sig"), newline="")
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"video_name", "label"} <= set(reader.fieldnames):
            raise ValueError(f"{path}: expected video_name,label header, got {reader.fieldnames}")
        for row in reader:
            video, label = int(row["video_name"]), int(row["label"])
            if not (0 < video <= 99999 and 1 <= label <= 7):
                raise ValueError(f"{path}:{reader.line_num}: invalid clip or label {row}")
            clip = f"{video:05d}"
            if clip in rows:
                raise ValueError(f"{path}: duplicate clip {clip}")
            rows[clip] = (key[1], label - 1)
        if not rows:
            raise ValueError(f"{path}: empty split")
        if key in tables and rows != tables[key]:
            raise ValueError(f"Conflicting official split candidates for {key}: {origins[key]} vs {path}")
        tables[key], origins[key] = rows, path

    paths = sorted(root.rglob("*")) if root.is_dir() else [root]
    for path in paths:
        rel = path.relative_to(root if root.is_dir() else root.parent)
        if not path.is_file() or any(part.startswith(".") or part == "__MACOSX" for part in rel.parts):
            continue
        if path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                for label_path, data in archive_tables(archive, rel.with_suffix(""), wanted):
                    add(label_path, data)
        elif path.suffix.lower() == ".csv" and split_key(rel) in wanted:
            add(rel, path.read_bytes())
    missing = wanted - tables.keys()
    if missing:
        raise ValueError(f"Missing official single-label split(s) {sorted(missing)} under {root}. "
                         "Specify the released split directory or .zip with --splits-root.")
    result = {}
    for fold in folds:
        train, test = tables[(fold, "train")], tables[(fold, "test")]
        overlap = train.keys() & test.keys()
        if overlap:
            raise ValueError(f"Fold {fold} official train/test overlap: {sorted(overlap)[:10]}")
        result[fold] = {**train, **test}
    return result


def index_source(source, wanted):
    """Index clip folders and split ZIPs without extracting unrelated clips or raw movies."""
    folders = {}
    archives = [source] if source.is_file() else []
    if source.is_dir():
        for parent, dirs, files in os.walk(source):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__MACOSX")
            folder = Path(parent)
            if any(not f.startswith(".") and Path(f).suffix.lower() in IMAGES for f in files):
                if folder.name.isascii() and folder.name.isdigit():
                    clip = f"{int(folder.name):05d}"
                    if clip in wanted:
                        if clip in folders:
                            raise ValueError(f"Ambiguous frames for {clip}: {folders[clip]} and {folder}")
                        folders[clip] = folder
                dirs.clear()
            else:
                archives.extend(folder / f for f in sorted(files) if not f.startswith(".") and f.lower().endswith(".zip"))
    # Prefer the existing, already extracted per-clip folder. Where both exist,
    # verify its frame roster against the archive so partial extracts cannot silently pass.
    zipped = defaultdict(list)
    for archive in sorted(archives):
        with ZipFile(archive) as z:
            for member in z.infolist():
                path = PurePosixPath(member.filename.replace("\\", "/"))
                if (path.suffix.lower() not in IMAGES or path.name.startswith(".") or
                        "__MACOSX" in path.parts or not path.parent.name.isascii() or not path.parent.name.isdigit()):
                    continue
                clip = f"{int(path.parent.name):05d}"
                if clip in wanted:
                    zipped[clip].append((archive, member))
    return folders, zipped


def clip_folder(clip, folder, items, cache, archives):
    names = [PurePosixPath(m.filename.replace("\\", "/")).name for _, m in items]
    if len(set(names)) != len(names):
        raise ValueError(f"{clip}: duplicate frame names in ZIP inputs. Select one aligned frame variant")
    if folder is not None:
        files = frame_paths(folder)
        if items and set(names) != {p.name for p in files}:
            raise ValueError(f"{folder}: extracted and archived frame lists disagree")
        return folder, files
    sig = sha256()
    for (archive, member), name in sorted(zip(items, names), key=lambda item: item[1]):
        sig.update(f"{name}\t{member.CRC}\t{member.file_size}\n".encode())
    dest = cache / clip / sig.hexdigest()
    if not dest.is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            ready = Path(tmp) / "frames"
            ready.mkdir()
            password = os.environ.get("DFEW_ZIP_PASSWORD", "").encode() or None
            for (archive, member), name in zip(items, names):
                if archive not in archives:
                    archives[archive] = ZipFile(archive)
                with archives[archive].open(member, pwd=password) as src, (ready/name).open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            try:
                ready.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    files = frame_paths(dest)
    if set(names) != {p.name for p in files}:
        raise ValueError(f"{dest}: incomplete shared frame cache")
    return dest, files


def validation_ids(records, fraction, fold, seed):
    by_class = defaultdict(list)
    for clip, (split, label) in records.items():
        if split == "train":
            by_class[label].append(clip)
    dev = set()
    for clips in by_class.values():
        ranking = sorted(clips, key=lambda c: sha256(f"{seed}:{fold}:{c}".encode()).digest())
        n = min(len(clips)-1, max(1, round(fraction*len(clips))))
        dev.update(ranking[:n])
    if not dev:
        raise ValueError("Official training split is too small for an inner validation split")
    return dev


def write_manifest(path, rows):
    data = io.StringIO(newline="")
    fields = FIELDS + (("source_sizes", "reference_preprocessing") if "source_sizes" in rows[0] else ())
    writer = csv.DictWriter(data, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    expected = data.getvalue().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "manifest.csv"
        staged.write_bytes(expected)
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.read_bytes() != expected:
                raise ValueError(f"{path}: existing manifest differs; choose a new output root")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "prepare"):
        p = commands.add_parser(name)
        p.add_argument("root", type=Path)
        p.add_argument("--frames-root", type=Path, help="aligned 224x224 or 256x256 clip directories or ZIP")
        p.add_argument("--splits-root", type=Path, help="official EmoLabel_DataSplit directory or ZIP")
        p.add_argument("--fold", choices=["1", "2", "3", "4", "5", "all"], default="1")
        if name == "prepare":
            p.add_argument("out", type=Path)
            p.add_argument("--dev-fraction", type=float, default=.1)
            p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "inspect":
        for name in ("Clip", "EmoLabel_DataSplit"):
            folder = root / name
            if folder.is_dir():
                print(f"{folder}: {', '.join(sorted(p.name for p in folder.iterdir())[:24])}")
        weight_dir = root / "pretrained_weight"
        if weight_dir.is_dir():
            weights = sorted(str(p.relative_to(weight_dir)) for p in weight_dir.rglob("*")
                             if p.is_file() and p.suffix.lower() in {".pth", ".pt", ".tar", ".zip", ".ckpt"})
            print(f"pretrained_weight: {len(weights)} checkpoint/archive filenames, first 30: {weights[:30]}")
    split_root = (args.splits_root or root/"EmoLabel_DataSplit").resolve()
    if not args.splits_root and not split_root.exists() and split_root.with_suffix(".zip").is_file():
        split_root = split_root.with_suffix(".zip")
    source = frame_source(root, args.frames_root)
    folds = list(range(1, 6)) if args.fold == "all" else [int(args.fold)]
    splits = split_tables(split_root, folds)
    wanted = set.union(*(set(records) for records in splits.values()))
    if len(folds) == 5:
        tests = Counter(clip for records in splits.values() for clip, (s, _) in records.items() if s == "test")
        if any(set(records) != wanted for records in splits.values()) or any(tests[c] != 1 for c in wanted):
            raise ValueError("Official five-fold roster mismatch: each clip must occur once in held-out folds")
        for clip in wanted:
            if len({records[clip][1] for records in splits.values()}) != 1:
                raise ValueError(f"{clip}: inconsistent labels between folds")
    folders, zipped = index_source(source, wanted)
    missing = sorted(wanted - folders.keys() - zipped.keys())
    zipped_only = zipped.keys() - folders.keys()
    selected_bytes = sum(member.file_size for clip in zipped_only for _, member in zipped[clip])
    print(f"aligned_input={source} official_clips={len(wanted)} extracted={len(folders)} "
          f"available_only_in_zip={len(zipped_only)} missing={len(missing)}", flush=True)
    print(f"selected_ZIP_only_frame_files_uncompressed={selected_bytes / 2**30:.2f} GiB "
          "(shared across folds; an existing frame cache may already contain these files)", flush=True)
    for fold, records in splits.items():
        print(f"fold={fold} official={dict(Counter(s for s, _ in records.values()))}")
    if missing:
        raise ValueError(f"Missing {len(missing)} official clips, first IDs: {', '.join(missing[:20])}. "
                         "Check --frames-root or unpack the remaining aligned frame archives.")
    if args.command == "inspect":
        return
    if not 0 < args.dev_fraction < 1:
        raise ValueError("--dev-fraction must be between zero and one")
    out = args.out.resolve()
    prepared = {}
    size_counts = Counter()
    archives = {}
    try:
        for index, clip in enumerate(sorted(wanted), start=1):
            folder, files = clip_folder(clip, folders.get(clip), zipped.get(clip, ()), out/"frames", archives)
            clip_sizes = set()
            for path in files:
                with Image.open(path) as im:
                    check_source_frame(im, path)
                    clip_sizes.add(im.size)
                    size_counts[im.size] += 1
            prepared[clip] = (folder, len(files), "|".join(f"{w}x{h}" for w, h in sorted(clip_sizes)))
            if index % 500 == 0:
                print(f"Prepared {index}/{len(wanted)} clips", flush=True)
    finally:
        for archive in archives.values():
            archive.close()
    print(f"Source frame counts by native size: {dict(sorted(size_counts.items()))}. "
          "All methods use a common 224x224 reference and 56x56 input.", flush=True)
    for fold, records in splits.items():
        dev = validation_ids(records, args.dev_fraction, fold, args.seed)
        rows = []
        for clip, (s, label) in sorted(records.items()):
            folder, count, sizes = prepared[clip]
            row = dict(clip_id=clip, split="dev" if clip in dev else s, label=label,
                       frames_dir=str(folder), fold=fold, n_frames=count)
            # Existing all-224 manifests and their checkpoint hashes stay byte-identical.
            if (256, 256) in size_counts:
                row.update(source_sizes=sizes, reference_preprocessing=REFERENCE_PREPROCESSING)
            rows.append(row)
        manifest = out / f"fold_{fold}" / "manifest.csv"
        write_manifest(manifest, rows)
        print(f"{manifest} {dict(Counter(r['split'] for r in rows))} "
              f"classes_0_to_6={','.join(CLASSES)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error
