"""Evaluate the released DicFace BFR generator on native float DISFA block means."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from relief.data.video_data import load_samples, read_sample
from relief.baselines.vfhq_recent_infer import REVISION, WEIGHTS_SHA256, file_digest, official_modules


@torch.inference_mode()
def restore(low, net, helpers, device):
    if low.shape[1:] != (3, 128, 128):
        raise ValueError('Expected 128x128 aligned floating-point DISFA inputs')
    inputs, gray = [], []
    for frame in low:
        rgb = cv2.resize(frame.transpose(1, 2, 0), (512, 512), interpolation=cv2.INTER_LINEAR)
        byte_bgr = np.ascontiguousarray(np.rint(rgb[:, :, ::-1] * 255), dtype=np.uint8)
        gray.append(helpers.is_gray(byte_bgr, threshold=10))
        inputs.append(torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).mul_(2).sub_(1))
    inputs = torch.stack(inputs).to(device)
    for t, gray_frame in enumerate(gray):
        ids = [min(max(i, 0), len(low) - 1) for i in range(t - 2, t + 3)]
        output = net(inputs[ids], w=1.0)[0]
        if output.shape != (5, 3, 512, 512) or not torch.isfinite(output[2]).all():
            raise ValueError('DicFace returned an invalid center frame')
        rgb = output[2].float().clamp(-1, 1).add(1).mul_(0.5).cpu().numpy()
        if gray_frame:
            rgb = helpers.bgr2gray(rgb[::-1].transpose(1, 2, 0)).transpose(2, 0, 1)
        yield rgb


def run(args):
    samples = [row for row in load_samples(args.manifest) if row.split == 'test']
    if not samples or any((r.dataset.casefold(), r.protocol) != ('disfa', 'blockmean4') for r in samples):
        raise ValueError('Expected held-out DISFA blockmean4 clips')
    if file_digest(args.weights) != WEIGHTS_SHA256:
        raise ValueError('Unexpected DicFace weights')
    model_type, helpers = official_modules(args.repo.resolve())
    net = model_type(dim_embed=512, n_head=8, n_layers=9, codebook_size=1024,
                     connect_list=['32', '64', '128', '256'], frame_length=5)
    payload = torch.load(args.weights, map_location='cpu', weights_only=True)
    net.load_state_dict(payload['params_ema'], strict=True)
    del payload
    net.eval().to(args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent) as scratch:
        dest = Path(scratch) / 'predictions'
        dest.mkdir()
        index = []
        for i, row in enumerate(samples):
            low, _, ids = read_sample(row)
            identity = {k:getattr(row, k) for k in ('dataset', 'protocol', 'split', 'fold', 'source', 'subject', 'clip')}
            case = dest / f'{i:06d}'
            case.mkdir()
            seed = int.from_bytes(sha256(f'{row.subject}/{row.clip}'.encode()).digest()[:4], 'big')
            torch.manual_seed(seed)
            output = np.lib.format.open_memmap(case / 'frames.npy', mode='w+', dtype=np.float32,
                                               shape=(len(ids), 3, 512, 512))
            for t, frame in enumerate(restore(low, net, helpers, args.device)):
                output[t] = frame
            output.flush()
            del output
            (case / 'trace.json').write_text(json.dumps(dict(identity, frame_ids=ids, seed=seed)))
            index.append(dict(identity, method='DicFace', output=f'{case.name}/frames.npy',
                              trace=f'{case.name}/trace.json'))
            print(f'DicFace {i+1}/{len(samples)} {row.subject}/{row.clip}', flush=True)
        with (dest / 'index.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(index[0]))
            writer.writeheader()
            writer.writerows(index)
        meta = dict(mode='DicFace', models={'DicFace':WEIGHTS_SHA256}, revision=REVISION,
                    manifest_sha256=sha256(bytes.fromhex(file_digest(args.manifest))).hexdigest(),
                    frames_per_window=5, device=args.device, float_range=[0, 1],
                    adapter='Common float block means. Float32 bilinear resize to 512. Five-frame centered '
                            'windows with endpoint replication. RGB8 used only for upstream grayscale detection. '
                            'Float32 center output with upstream grayscale conversion when applicable.',
                    adapter_sha256=file_digest(Path(__file__)))
        (dest / 'run.json').write_text(json.dumps(meta, indent=2))
        dest.rename(args.out)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    run(p.parse_args())
