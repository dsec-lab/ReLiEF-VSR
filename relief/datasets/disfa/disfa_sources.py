"""Locate DISFA or unpack only the required left videos and AU text files from ZIPs."""
import argparse
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def files_in(root):
    archives, left = [], set()
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith('.')
                   and not d.casefold().startswith(('dfew', 'vfhq', 'ravdess'))
                   and d.casefold() not in {'calibration', 'actionunit_labels'}
                   and 'landmark' not in d.casefold()]
        here = Path(folder)
        if any(re.fullmatch(r'LeftVideoSN\d+(?:_comp)?\.avi', f, re.I) for f in files):
            left.add(here)
        archives.extend(here / f for f in files if f.lower().endswith('.zip') and not f.startswith('.'))
    return archives, left


def member_target(name):
    path = PurePosixPath(name.replace('\\', '/'))
    if '..' in path.parts or any(x == '__MACOSX' for x in path.parts):
        return None
    match = re.fullmatch(r'LeftVideo(SN\d+)(?:_comp)?\.avi', path.name, re.I)
    if match:
        return Path('Video_LeftCamera') / ('LeftVideo' + match[1].upper() + '_comp.avi')
    match = re.fullmatch(r'(SN\d+)_au(\d+)\.txt', path.name, re.I)
    if match and match[2] in {'1', '2', '4', '6', '9', '12', '25', '26'}:
        subject = match[1].upper()
        return Path('ActionUnit_Labels') / subject / f'{subject}_au{match[2]}.txt'
    return None


def collect(root, destination):
    if not root.exists():
        raise ValueError(f'DISFA path does not exist: {root}. Set DISFA_RAW to the server directory or ZIP.')
    if root.is_file():
        archives, videos = [root], set()
    else:
        archives, videos = files_in(root)
    if videos:
        candidates = set()
        for v in videos:
            for p in (v, v.parent, v.parent.parent):
                label_dirs = [d for d in p.iterdir() if d.is_dir() and d.name.lower() == 'actionunit_labels']
                if label_dirs:
                    candidates.add(p)
                    break
        if len(candidates) == 1:
            return candidates.pop()
        if len(candidates) > 1:
            raise ValueError(f'Multiple extracted DISFA copies. Set DISFA_RAW to one of {sorted(candidates)}')
    inventory = {}
    for archive in sorted(archives):
        with ZipFile(archive) as z:
            for member in z.infolist():
                target = member_target(member.filename)
                if not target:
                    continue
                if target in inventory:
                    prev = inventory[target][1]
                    if (prev.CRC, prev.file_size) != (member.CRC, member.file_size):
                        raise ValueError(f'Conflicting copies of {target}. Set DISFA_RAW to one release.')
                else:
                    inventory[target] = archive, member
    if not any(p.suffix == '.avi' for p in inventory) or not any(p.suffix == '.txt' for p in inventory):
        raise ValueError(f'No standard DISFA left-video and AU release found under {root}. '
                         'Set DISFA_RAW to the extracted DISFA root or the folder containing the release ZIPs.')
    vids = {re.fullmatch(r'LeftVideo(SN\d+)_comp', p.stem)[1] for p in inventory if p.suffix == '.avi'}
    for subject in vids:
        for au in (1, 2, 4, 6, 9, 12, 25, 26):
            if Path('ActionUnit_Labels', subject, f'{subject}_au{au}.txt') not in inventory:
                raise ValueError(f'Archive missing AU{au} for {subject}')
    if destination.exists():
        # An explicitly requested archive is reused only if every extracted member matches.
        from zlib import crc32
        for path, (_, m) in inventory.items():
            out = destination / path
            if not out.is_file() or out.stat().st_size != m.file_size:
                raise ValueError(f'Existing extraction differs from {root}: {out}')
            with out.open('rb') as stream:
                crc = 0
                for block in iter(lambda: stream.read(1 << 20), b''):
                    crc = crc32(block, crc)
            if crc != m.CRC:
                raise ValueError(f'Existing extraction differs from {root}: {out}')
        return destination
    print(f'Extracting {len(vids)} left videos and selected AU labels to {destination}', file=sys.stderr)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        ready = Path(tmp) / 'DISFA'
        for archive in sorted({entry[0] for entry in inventory.values()}):
            with ZipFile(archive) as z:
                for path, (source, m) in inventory.items():
                    if source != archive:
                        continue
                    out = ready / path
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(m) as src, out.open('xb') as dst:
                        shutil.copyfileobj(src, dst)
        ready.rename(destination)
    return destination


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    a = p.parse_args()
    try:
        print(collect(a.source.resolve(), a.destination.resolve()))
    except (ValueError, OSError) as exc:
        p.exit(2, f'{exc}\n')
