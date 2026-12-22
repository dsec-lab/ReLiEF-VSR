"""Run the released DicFace blind restorer on prealigned VFHQ blind-x4 LR PNGs.

Example (use a dedicated Python process with torch, numpy, cv2, Pillow and einops):
    python run.py vfhq_recent_infer --repo /models/DicFace --weights /models/bfr_100k.pth \
        --input /runs/vfhq/lr --output /runs/vfhq/dicface_png --device cuda
"""
import argparse
import fcntl
from functools import lru_cache
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

import cv2
import numpy as np
import torch


REVISION = 'df08bb76d0512899d24dad2732fcb1adb79433a4'
WEIGHTS_SHA256 = 'fb14b9d74f6b629d0b3f1f824cc7213eaa68a4759fbf2aa6a559a58cd7e297af'
WEIGHTS_URL = ('https://huggingface.co/fudan-generative-ai/DicFace_model/resolve/'
               '165124a7c51e74d191ae9bbafec8eb80d4a6f81b/CodeFormer/bfr_100k.pth')
SOURCES = {
    'basicsr/archs/dir_dist_codeformer_multiscale_arch.py': '4972ef7483542ebc8f76a4528711aa4e7fadcdbc9fc988669dff5afedcbc8914',
    'basicsr/archs/vqgan_arch.py': '5ef00125ce448e34c9c02655bdebff5dca51589597c7c43a0b4bf2326d32e8cb',
    'basicsr/utils/dist_util.py': 'b6230812547536df25c8255c44e86699cb74c9829ae96288db5b420d78c24a25',
    'basicsr/utils/logger.py': '2893bcf62daadaa3b79d802f5a24278016a1c00ea2f832f86b29aac95d841718',
    'basicsr/utils/registry.py': '21c23bd3bf727eb2decd99035120fc47316db92486d73116cca18e9fa8b6c854',
    'facelib/utils/misc.py': '31262d15e083acbad86956ac08b5cb7a5765edf7fec6ce38206102353fcbaec1',
    'scripts/inference.py': '14cd56cc97846db351ea6c3667d79e90893daf0071c09d56ece771c45533c029',
}
PAPER_WINDOW = 5


def file_digest(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def official_modules(repo):
    for name, expected in SOURCES.items():
        if file_digest(repo / name) != expected:
            raise ValueError(f'{repo / name}: expected the DicFace source from commit {REVISION}')
    # The checkout's package initializers import training datasets, video codecs and
    # detectors. Attach only the upstream source directories used by aligned inference.
    packages = ('basicsr', 'basicsr.utils', 'basicsr.archs', 'facelib', 'facelib.utils')
    if any(n.split('.')[0] in ('basicsr', 'facelib') for n in sys.modules):
        raise RuntimeError('Start this adapter in its own Python process to isolate the DicFace checkout')
    for name in packages:
        pkg = ModuleType(name)
        pkg.__path__ = [str(repo.joinpath(*name.split('.')))]
        sys.modules[name] = pkg
        if '.' in name:
            parent, _, attr = name.rpartition('.')
            setattr(sys.modules[parent], attr, pkg)
    sys.modules['basicsr.utils'].get_root_logger = importlib.import_module('basicsr.utils.logger').get_root_logger
    arch = importlib.import_module('basicsr.archs.dir_dist_codeformer_multiscale_arch')
    return arch.TemporalCodeFormerDirDistMultiScale, importlib.import_module('facelib.utils.misc')


def clip_files(clip):
    frames = sorted(clip.iterdir())
    if not frames or any(not p.is_file() or not re.fullmatch(r'[0-9]{8}\.png', p.name) for p in frames):
        raise ValueError(f'{clip}: expected exactly the staged eight-digit source-frame PNG files')
    return frames


def frame_tensor(path, is_gray, lr_hw=(128, 128)):
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.dtype != np.uint8 or bgr.shape not in (lr_hw, (*lr_hw, 3)):
        raise ValueError(f'{path}: expected uint8 grayscale or color input of size {lr_hw}')
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    bgr = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
    # Match upstream uint8/255.0 then float32, RGB CHW, channelwise normalization.
    rgb = cv2.cvtColor((bgr / 255.).astype(np.float32), cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).sub_(0.5).div_(0.5)
    return tensor, is_gray(bgr, threshold=10)


def save_frame(path, restored, gray, bgr2gray, out_hw=(512, 512)):
    if restored.shape != (3, 512, 512) or not torch.isfinite(restored).all().item():
        raise ValueError(f'{path}: model returned an invalid 512x512 RGB prediction')
    rgb = ((restored.detach().cpu().float().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy()
    bgr = cv2.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if gray:
        # Upstream's add_restored_face uses BGR luminance, then PNG encodes to uint8.
        bgr = np.rint(bgr2gray(bgr)).astype(np.uint8)
    if out_hw != (512, 512):
        bgr = cv2.resize(bgr, out_hw[::-1], interpolation=cv2.INTER_AREA)
        if bgr.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f'Could not save {path}')


@torch.no_grad()
def restore_clip(net, helpers, clip, dest, device, window=PAPER_WINDOW, *, lr_hw=(128, 128), out_hw=(512, 512)):
    if window not in (5, 10):
        raise ValueError('DicFace supports the paper window of 5 or the README example window of 10')
    frames = clip_files(clip)
    selected = window // 2
    dest.mkdir()

    @lru_cache(maxsize=window)
    def read(index):
        return frame_tensor(frames[index], helpers.is_gray, lr_hw)

    for center, path in enumerate(frames):
        # Upstream endpoints repeat. Clamping both ends also defines the short-clip
        # case omitted by upstream's mutually exclusive leading/trailing pad branches.
        indices = [max(0, min(len(frames) - 1, t)) for t in range(center - selected, center - selected + window)]
        batch = torch.stack([read(i)[0] for i in indices]).to(device)
        restored = net(batch, w=1.0)[0]
        if restored.shape != (window, 3, 512, 512):
            raise ValueError(f'{clip}: model returned an unexpected window shape {tuple(restored.shape)}')
        save_frame(dest / path.name, restored[selected], read(center)[1], helpers.bgr2gray, out_hw)
        del restored, batch
    return len(frames)


def run(args):
    import einops

    source = args.input.resolve()
    output = args.output.parent.resolve() / args.output.name
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Input and output trees must be separate')
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'{output} already exists. Choose a new predictions directory.')
    folders = sorted(source.iterdir())
    if not folders or any(not folder.is_dir() for folder in folders):
        raise ValueError(f'{source}: expected a directory containing the held-out clip folders')
    if file_digest(args.weights) != WEIGHTS_SHA256:
        raise ValueError('Weights do not match the official bfr_100k.pth SHA-256')
    architecture, helpers = official_modules(args.repo.resolve())
    net = architecture(dim_embed=512, n_head=8, n_layers=9, codebook_size=1024,
                       connect_list=['32', '64', '128', '256'], frame_length=5)
    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=True)
    net.load_state_dict(checkpoint['params_ema'], strict=True)
    del checkpoint
    device = torch.device(args.device)
    net = net.eval().to(device)
    torch.manual_seed(args.seed)
    output.parent.mkdir(exist_ok=True, parents=True)
    meta_path = output.with_name(output.name + '.provenance.json')
    with TemporaryDirectory(prefix='.' + output.name + '-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'frames'
        stage.mkdir()
        lengths = {}
        for index, folder in enumerate(folders):
            lengths[folder.name] = restore_clip(net, helpers, folder, stage / folder.name, device, args.window)
            print(f'{index + 1}/{len(folders)} {folder.name}: {lengths[folder.name]} frames', flush=True)
        provenance = dict(method='DicFace', task='blind face restoration', source_repo='https://github.com/fudan-generative-vision/DicFace',
                          revision=REVISION, source_sha256=SOURCES, checkpoint_url=WEIGHTS_URL, checkpoint_sha256=WEIGHTS_SHA256,
                          checkpoint_key='params_ema', w=1., frame_length=5, outer_window=args.window, selected_index_zero_based=args.window // 2,
                          padding='Endpoint replication; both endpoints clamped for short clips.',
                          preprocess='Prealigned 128x128 LR, OpenCV INTER_LINEAR to 512x512, RGB [-1,1].',
                          postprocess='Rounded RGB8, official grayscale detection and BGR luminance conversion, lossless PNG.',
                          random_seed=args.seed, rng_order='Single torch seed after loading weights; sorted clips, then sorted source frame IDs.',
                          device=str(device), torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                          opencv=cv2.__version__, einops=einops.__version__, frames_per_clip=lengths,
                          adapter_sha256=file_digest(Path(__file__)))
        roster = source.parent / 'inputs.json'
        if roster.is_file():
            provenance['lr_roster_sha256'] = file_digest(roster)
        meta = Path(tmp) / 'metadata.json'
        meta.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        # The JSON and frame tree are siblings because the scorer checks an exact
        # PNG tree. Serialize publication and publish the complete tree last.
        directory_fd = os.open(output.parent, os.O_RDONLY)
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX)
            if output.exists() or output.is_symlink():
                raise FileExistsError(f'{output}: another process already published predictions')
            meta.replace(meta_path)
            stage.rename(output)
        finally:
            os.close(directory_fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'weights', 'input', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--window', type=int, choices=(5, 10), default=PAPER_WINDOW,
                        help='5 uses the ICCV paper’s centered 5-frame window; 10 reproduces the README example')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=0, help='PyTorch seed for the released model’s Dirichlet sampling')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
