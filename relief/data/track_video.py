"""Construct low-resolution iBUG landmark tracks and a ready-to-run subset manifest."""
import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from relief.data.align_window import get_points, TrackError
from relief.data.video_data import load_samples, read_sample


def track_one(sample, detector, destination, estimator='external'):
    """Inspect only LR frames; the source frame IDs accompany all coordinates, including failures."""
    ids = sample.frame_ids
    points = np.full((len(ids),68,2), np.nan, np.float32)
    valid = np.zeros(len(ids), bool)
    failures = {}
    dims = None
    for i, frame_id in enumerate(ids):
        clip, _, _ = read_sample(sample, need_hr=False, start=i, length=1)
        if dims is None:
            dims = tuple(clip.shape[-2:])
        if dims != tuple(clip.shape[-2:]):
            raise ValueError(f'{sample.clip}: LR dimensions change within a clip')
        pixels = np.ascontiguousarray(np.rint(clip[0].transpose(1,2,0) * 255).astype(np.uint8))
        try:
            points[i] = get_points(detector, pixels, frame_id, 'native LR RGB crop')
            valid[i] = True
        except TrackError as exc:
            failures[str(frame_id)] = str(exc)
    np.savez_compressed(destination, frame_ids=np.asarray(ids), points=points, valid=valid, lr_hw=dims,
                        dataset=sample.dataset, source=sample.source, clip=sample.clip, protocol=sample.protocol,
                        estimator=estimator, failures_json=json.dumps(failures))
    return int(valid.sum())


def create_tracked_manifest(manifest_path, out, detector, filters=None, estimator='external'):
    """Save only selected rows, with paths relocated to a new manifest; abort on a partial run."""
    if out.exists():
        raise FileExistsError(out)
    filters = filters or {}
    rows = [s for s in load_samples(manifest_path)
            if all(value is None or getattr(s, key) == value for key,value in filters.items())]
    if not rows:
        raise ValueError('no video matches the selection')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        ready = Path(tmp)/'track_bundle'
        ready.mkdir()
        records = []
        for i,sample in enumerate(rows):
            name = f'track_{i:06d}.npz'
            count = track_one(sample, detector, ready/name, estimator)
            row = dict(sample.source_row)
            # Retain old training/evaluation references when relocating the public or legacy schema.
            for key in ('lr','hr','au','raw','x0','brow'):
                if row.get(key):
                    row[key] = os.path.relpath(sample.base_dir/row[key], out.resolve())
            row.update(mouth='',brow_mask='',landmarks=name,tracked_frames=count,
                       frame_ids=json.dumps(sample.frame_ids,separators=(',',':')))
            records.append(row)
        with (ready/'manifest.csv').open('w',newline='',encoding='utf-8') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        ready.rename(out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('out',type=Path,help='new directory containing tracks and manifest.csv')
    p.add_argument('--device',default='cuda')
    for name in ('dataset','split','subject','source','clip','protocol'):
        p.add_argument('--'+name)
    args=p.parse_args()
    import face_alignment
    model=face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, face_detector='sfd',
                                       device=args.device,flip_input=False)
    create_tracked_manifest(args.manifest,args.out,model.get_landmarks_from_image,
                            {k:getattr(args,k) for k in ('dataset','split','subject','source','clip','protocol')},
                            'FAN-2D + SFD face-alignment ' + version('face-alignment'))
