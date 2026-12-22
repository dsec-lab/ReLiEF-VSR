"""Apply the released blind DicFace model to the exact RGB8 LR used by dfew_sr."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from relief.baselines.vfhq_recent_infer import (REVISION, WEIGHTS_SHA256, clip_files, file_digest,
                               official_modules, restore_clip)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('native', type=Path, help='dfew_sr evaluate --export directory')
    p.add_argument('out', type=Path, help='clip directories of restored RGB PNGs')
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--weights', required=True, type=Path)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    info = json.loads((a.native / 'run.json').read_text())
    sizes = info['clip_lengths']
    src = a.native / 'lr_native'
    if (info.get('input') != 'mean4-rgb8' or not info.get('saved_pngs') or
            {x.name for x in src.iterdir()} != set(sizes)):
        p.error('Expected an exported native DFEW fold with an exact LR roster')
    low_hw, ref_hw = tuple(info['lr_hw']), tuple(info['reference_hw'])
    if tuple(4*n for n in low_hw) != ref_hw:
        p.error('Inconsistent LR and reference dimensions')
    if file_digest(a.weights) != WEIGHTS_SHA256:
        p.error('DicFace requires the official bfr_100k.pth checkpoint')
    model_type, helpers = official_modules(a.repo.resolve())
    model = model_type(dim_embed=512, n_head=8, n_layers=9, codebook_size=1024,
                       connect_list=['32', '64', '128', '256'], frame_length=5)
    weights = torch.load(a.weights, map_location='cpu', weights_only=True)
    model.load_state_dict(weights['params_ema'], strict=True)
    del weights
    model.eval().to(a.device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(method='DicFace', revision=REVISION, weights=WEIGHTS_SHA256,
                native_sha256=file_digest(a.native/'run.json'),
                window=5, device=a.device, lr_hw=low_hw, reference_hw=ref_hw,
                resize='OpenCV LINEAR to 512, restore, round to RGB8, AREA to reference',
                seed='first four SHA256 bytes of clip ID, big endian')
    metadata = a.out.with_name(a.out.name + '.run.json')
    body = json.dumps(meta, indent=2, sort_keys=True) + '\n'
    if not metadata.exists():
        if a.out.exists():
            p.error('Existing output directory lacks provenance')
        with metadata.open('x') as f:
            f.write(body)
    elif metadata.read_text() != body:
        p.error('Existing output belongs to another run')
    a.out.mkdir(exist_ok=True)
    if not {d.name for d in a.out.iterdir()} <= set(sizes):
        p.error('Unrecognized clip directories in output')
    for i, clip in enumerate(sorted(sizes), start=1):
        names = [f'{n:08d}.png' for n in range(sizes[clip])]
        target = a.out/clip
        if [f.name for f in clip_files(src/clip)] != names:
            raise ValueError(f'{clip}: incomplete native LR export')
        if target.is_dir() and [f.name for f in clip_files(target)] == names:
            continue
        torch.manual_seed(int.from_bytes(sha256(clip.encode()).digest()[:4], 'big'))
        with TemporaryDirectory(dir=a.out.parent) as tmp:
            ready = Path(tmp)/clip
            restore_clip(model, helpers, src/clip, ready, a.device, window=5,
                         lr_hw=low_hw, out_hw=ref_hw)
            ready.rename(target)
        print(f'{i}/{len(sizes)} {clip}', flush=True)


if __name__ == '__main__':
    main()
