"""Evaluate the released CVPR 2025 BFVR-STC model on the frozen VFHQ blind-x4 run."""
import argparse
from functools import partial
from hashlib import sha256
import importlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType


REVISION = '9ac481b410920fa78b3ce0fa77be451044d65989'
WEIGHT_URL = 'https://github.com/Dixin-Lab/BFVR-STC/releases/download/init/ckpt-bfvr.pth'
SOURCES = {
    'basicsr/archs/codeformer3D_arch.py': 'b2914fa20676e3abad1bd5b4028688a63c3e8c13ee2a0f21ab50953c64c43503',
    'basicsr/archs/vqgan3D_arch.py': 'd7a821f9e53fc60687b8582ceaa410258c08141ddb7d2e98e797154605246ab9',
    'basicsr/utils/registry.py': '6f7d2c1fb928b4d88a7003774f682be1b0a0af040e11164137b4e9d3e0012442',
    'scripts/infer_bfvr.py': '96359b26dcb744b87ec9cbb281baf26477f942b439daa66f7e2b93df4e8ad101',
}
WINDOW = 24


def checksum(path):
    hasher = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(block)
    return hasher.hexdigest()


def verify_sources(repo):
    for relative, expected in SOURCES.items():
        if checksum(repo / relative) != expected:
            raise ValueError(f'{repo / relative}: expected official BFVR-STC source at {REVISION}')


def architecture(repo):
    """Load only the authors' architecture dependencies in the isolated model worker."""
    verify_sources(repo)
    if 'basicsr' in sys.modules:
        raise RuntimeError('BFVR-STC requires its own Python process for its BasicSR checkout')
    for name in ('basicsr', 'basicsr.utils', 'basicsr.archs'):
        module = ModuleType(name)
        module.__path__ = [str(repo.joinpath(*name.split('.')))]
        sys.modules[name] = module
        parent, _, child = name.rpartition('.')
        if parent:
            setattr(sys.modules[parent], child, module)
    sys.modules['basicsr.utils'].get_root_logger = logging.getLogger
    return importlib.import_module('basicsr.archs.codeformer3D_arch').CodeFormer3D


def chunked_attention(block, query_chunk, x):
    """Compute the released AttnBlock a few query rows at a time, with all keys."""
    import torch
    normalized = block.norm(x)
    query = block.q(normalized).flatten(2).transpose(1, 2)
    key = block.k(normalized).flatten(2)
    value = block.v(normalized).flatten(2)
    del normalized
    channels = key.shape[1]
    result = torch.empty_like(value)
    for start in range(0, query.shape[1], query_chunk):
        end = min(start + query_chunk, query.shape[1])
        logits = torch.bmm(query[:, start:end], key)
        logits.mul_(channels ** -0.5)
        weights = logits.softmax(dim=-1)
        del logits
        result[:, :, start:end] = torch.bmm(value, weights.transpose(1, 2))
        del weights
    return x + block.proj_out(result.reshape_as(x))


def use_chunked_attention(net, query_chunk):
    if query_chunk < 0:
        raise ValueError('query chunk size must be nonnegative')
    if query_chunk:
        block_type = importlib.import_module('basicsr.archs.vqgan3D_arch').AttnBlock
        for block in net.modules():
            if isinstance(block, block_type):
                block.forward = partial(chunked_attention, block, query_chunk)


def windows(n):
    """Return the input indices and the slice of decoded frames to emit once."""
    if n < 1:
        raise ValueError('Empty source clip')
    for first in range(0, n, WINDOW):
        end = min(first + WINDOW, n)
        start = max(0, end - WINDOW)
        indices = list(range(start, end))
        # Temporal downsampling halves the input length. Duplicate only an odd
        # short clip's final frame and omit that extra prediction.
        if len(indices) % 2:
            indices.append(end - 1)
        yield indices, slice(first - start, end - start)


def read_video(folder, names):
    import cv2
    import numpy as np
    import torch
    images = []
    for name in names:
        frame = cv2.imread(str(folder / name), cv2.IMREAD_UNCHANGED)
        if frame is None or frame.dtype != np.uint8 or frame.shape not in ((128, 128), (128, 128, 3)):
            raise ValueError(f'{folder / name}: expected a 128x128 RGB8 or grayscale LR image')
        frame = cv2.resize(frame, (512, 512), interpolation=cv2.INTER_LINEAR)
        transform = cv2.COLOR_GRAY2RGB if frame.ndim == 2 else cv2.COLOR_BGR2RGB
        images.append(cv2.cvtColor(frame, transform))
    video = np.stack(images).astype(np.float32) / 255.0
    return torch.from_numpy(video.transpose(3, 0, 1, 2)).unsqueeze(0)


def rgb_frames(output, length):
    import numpy as np
    if tuple(output.shape) != (1, 3, length, 512, 512):
        raise ValueError(f'Unexpected BFVR-STC output {tuple(output.shape)} for {length} frames')
    frames = output[0].permute(1, 2, 3, 0).detach().float().cpu()
    low, high = frames.aminmax()
    if not np.isfinite([low.item(), high.item()]).all() or not high > low:
        raise ValueError('BFVR-STC output has non-finite or constant range')
    # The released inference script rescales the entire inferred video jointly.
    values = ((frames - low) / (high - low)).numpy()
    return np.rint(values * 255.0).astype(np.uint8)


def predict(net, device, source, output_dir, names):
    import cv2
    import torch
    if (not names or any(not re.fullmatch(r'[0-9]{8}\.png', name) for name in names)
            or names != sorted(set(names))):
        raise ValueError('Expected ordered unique eight-digit PNG filenames')
    with torch.no_grad():
        for indices, keep in windows(len(names)):
            selected = [names[i] for i in indices]
            video = read_video(source, selected).to(device)
            frames = rgb_frames(net(video)[0], len(selected))
            for name, frame in zip(selected[keep], frames[keep]):
                if not cv2.imwrite(str(output_dir / name), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
                    raise OSError(f'Could not write {output_dir / name}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # The external BFVR worker runs this file directly without importing ReLiEF.
    override = os.environ.get('RELIEF_PROJECT')
    project = Path(override).expanduser().resolve() if override else Path(__file__).resolve().parents[4]
    p.add_argument('--repo', type=Path, default=project / 'external/BFVR-STC')
    p.add_argument('--weights', type=Path, help='default: REPO/weights/STC/ckpt-bfvr.pth')
    p.add_argument('--device', default='cuda')
    p.add_argument('--query-chunk', type=int, default=256,
                   help='queries per full-key VQ attention pass, or 0 for original dense attention')
    p.add_argument('--arm', type=Path, default=project / 'runs/vfhq_blind4_source_holdout/full_accepted')
    p.add_argument('--manifest', type=Path, help='default: sibling split/manifest.csv of ARM')
    p.add_argument('--out', type=Path, help='default: ARM/bfvr_stc_cvpr2025')
    p.add_argument('--model-python', default=sys.executable)
    p.add_argument('--worker', type=Path, nargs=2, metavar=('LR', 'SR'), help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.query_chunk < 0:
        p.error('--query-chunk must be nonnegative')
    repo = a.repo.resolve()
    weights = (a.weights or repo / 'weights/STC/ckpt-bfvr.pth').resolve()
    if not weights.is_file():
        p.error(f'missing official checkpoint {weights}')
    if a.worker:
        import torch
        net = architecture(repo)(n_head=2, n_layers=9)
        state = torch.load(str(weights), map_location='cpu', weights_only=True)['params_ema']
        net.load_state_dict(state, strict=True)
        del state
        use_chunked_attention(net, a.query_chunk)
        predict(net.eval().to(a.device), a.device, *a.worker, json.load(sys.stdin))
        return

    from relief.datasets.vfhq.vfhq_keep_compare import compare
    verify_sources(repo)
    checkpoint_hash = checksum(weights)

    def infer(row, lr_dir, names, output_dir):
        print(f'BFVR-STC: {row.clip}, {len(names)} frames, window={WINDOW}, '
              f'query_chunk={a.query_chunk}', flush=True)
        args = [a.model_python, str(Path(__file__).resolve()), '--worker', str(lr_dir), str(output_dir),
                '--repo', str(repo), '--weights', str(weights), '--device', a.device,
                '--query-chunk', str(a.query_chunk)]
        subprocess.run(args, input=json.dumps(names), text=True, check=True)

    def provenance():
        if checksum(weights) != checkpoint_hash:
            raise ValueError('BFVR-STC checkpoint changed during evaluation')
        return dict(model='BFVR-STC', reference_revision=REVISION, source_sha256=SOURCES,
                    weight_url=WEIGHT_URL, checkpoint=str(weights), checkpoint_sha256=checkpoint_hash,
                    checkpoint_key='params_ema', device=a.device, model_python=a.model_python,
                    attention_query_chunk=a.query_chunk, adapter_sha256=checksum(Path(__file__)),
                    input='CV2 INTER_LINEAR to 512; RGB float32 / 255', max_frames=WINDOW,
                    tail='end-aligned last window, discard overlap; pad odd short clips by one final frame',
                    output='joint min-max per model window, nearest RGB8 PNG, all source frames')

    compare('BFVR-STC', a.manifest or a.arm.parent / 'split/manifest.csv', a.arm,
            a.out or a.arm / 'bfvr_stc_cvpr2025', infer, provenance)


if __name__ == '__main__':
    main()
