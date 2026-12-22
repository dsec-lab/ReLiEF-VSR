"""Independent baseline process. Restore the same LR, or verify an existing BFVR export."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from relief.baselines.vfhq_recent_infer import (official_modules, restore_clip, REVISION, WEIGHTS_SHA256)
from relief.datasets.disfa.disfa_dicface import restore as float_dicface
from relief.datasets.vfhq.vfhq_external_score import filename, staged_inputs, check_tree
from relief.evaluation.experiment import digest


class DicFace:

    def __init__(self, a):
        repo = a.dicface / 'DicFace'
        weights = a.dicface / 'bfr_100k.pth'
        if digest(weights) != WEIGHTS_SHA256:
            raise ValueError('unexpected DicFace checkpoint')
        arch, self.helpers = official_modules(repo)
        self.net = arch(dim_embed=512,
                        n_head=8,
                        n_layers=9,
                        codebook_size=1024,
                        connect_list=['32', '64', '128', '256'],
                        frame_length=5)
        state = torch.load(weights, map_location='cpu', weights_only=True)
        self.net.load_state_dict(state['params_ema'], strict=True)
        self.device = a.device
        self.net.eval().to(a.device)

    @torch.inference_mode()
    def clip(self, c):
        seed = f'{c.group}/{c.name}' if c.domain == 'disfa' else c.name
        torch.manual_seed(int.from_bytes(sha256(seed.encode()).digest()[:4], 'big'))
        if c.domain == 'disfa':
            low, _ = c.pair(0, c.length)
            yield from float_dicface(low, self.net, self.helpers, self.device)
            return
        with TemporaryDirectory() as temp:
            src = Path(temp) / 'low'
            dest = Path(temp) / 'output'
            src.mkdir()
            for start in range(0, c.length, 16):
                low, _ = c.pair(start, min(16, c.length - start))
                for j, frame in enumerate(low, start):
                    rgb = np.rint(frame.transpose(1, 2, 0) * 255).astype('uint8')
                    Image.fromarray(rgb).save(src / f'{j:08d}.png')
            h, w = low.shape[-2:]
            restore_clip(self.net,
                         self.helpers,
                         src,
                         dest,
                         self.device,
                         window=5,
                         lr_hw=(h, w),
                         out_hw=(4 * h, 4 * w))
            for path in sorted(dest.iterdir()):
                with Image.open(path) as im:
                    yield np.asarray(im.convert('RGB')).transpose(2, 0, 1).astype('float32') / 255


def bfvr_source(a, clips):
    """Verify identities and content, including GT and every original LR, before reuse."""
    out = a.bfvr
    info = json.loads((out / 'run.json').read_text())
    if (info.get('method'), info.get('manifest_sha256'),
            info.get('pixel_precision')) != ('BFVR-STC', digest(a.paths['vfhq']), 'rgb8'):
        raise ValueError('BFVR export protocol/manifest mismatch')
    reference = Path(info['reference'])
    for path, key in [(reference / 'run.json', 'reference_metadata_sha256'),
                      (reference / 'clips.csv', 'reference_clips_sha256')]:
        if digest(path) != info[key]:
            raise ValueError('BFVR reference chain mismatch')
    matched = json.loads((reference.parent / 'comparison/run.json').read_text())
    stage = Path(matched['predictions']).parent
    if digest(stage / 'inputs.json') != info['lr_roster_sha256']:
        raise ValueError('BFVR LR roster mismatch')
    rows = [c.row for c in clips if c.domain == 'vfhq' and c.split == 'test']
    staged_inputs(
        stage, rows,
        dict(dataset='vfhq-custom', protocol='blind4', split='test', manifest_sha256=digest(a.paths['vfhq'])))
    root = out / 'predictions'
    check_tree(root, rows)
    hashes = {k: sha256() for k in ('gt', 'predictions')}
    for row in rows:
        for i in row.frame_ids:
            name = filename(i)
            prefix = f'{row.clip}/{name}'.encode() + b'\0'
            for key, path in [('gt', row.hr_files[i]), ('predictions', root / row.clip / name)]:
                hashes[key].update(prefix + bytes.fromhex(digest(path)))
    if {k: h.hexdigest() for k, h in hashes.items()} != info['content_sha256']:
        raise ValueError('BFVR prediction/GT hashes disagree with completed run')
    return root


def bfvr_frames(root, c):
    for i in c.row.frame_ids:
        with Image.open(root / c.name / filename(i)) as im:
            yield np.asarray(im.convert('RGB')).transpose(2, 0, 1).astype('float32') / 255


@torch.inference_mode()
def gan_frames(net, c, a):
    from relief.training.basicvsr_run import windows
    for start, n, skip in windows(c.length, a.frames):
        low, _ = c.pair(start, n)
        frames = net(torch.from_numpy(low).to(a.device).unsqueeze(0))[0, skip:].clamp(0, 1)
        yield from frames.cpu().numpy()


def existing_dfew(a):
    """Allow reuse only of the official adapter's matching fold/native export."""
    from relief.datasets.dfew import dfew_sr
    arm = a.project / f'runs/dfew_mean4/fold_{a.fold}'
    root = arm / 'dicface'
    side = arm / 'dicface.run.json'
    if not (root.is_dir() and side.is_file() and (arm / 'export/run.json').is_file()):
        return None
    meta = json.loads(side.read_text())
    native = json.loads((arm / 'export/run.json').read_text())
    if (meta.get('revision'), meta.get('weights'), meta.get('window'), meta.get('native_sha256'),
            native.get('stage'), native.get('manifest_sha256'), native.get('split'),
            native.get('input')) != (REVISION, WEIGHTS_SHA256, 5, digest(arm / 'export/run.json'),
                                     dfew_sr.STAGE, digest(a.paths['dfew']), 'test', 'mean4-rgb8'):
        return None
    return arm


def cached_dfew(arm, c):
    """Compare actual LR/reference pixels; require one correctly sized prediction per frame."""
    from relief.datasets.vfhq.vfhq_external_score import png
    pred = arm / 'dicface' / c.name
    names = [f'{i:08d}.png' for i in range(c.length)]
    if {p.name for p in pred.iterdir()} != set(names):
        raise ValueError(f'{pred}: mismatched prediction frame IDs')
    for start in range(0, c.length, 16):
        low, ref = c.pair(start, min(16, c.length - start))
        for j, (x, y) in enumerate(zip(low, ref), start):
            name = names[j]
            for folder, expected in [('lr_native', x), ('ref', y)]:
                path = arm / 'export' / folder / c.name / name
                saved = png(path, path.read_bytes(), decode=True)
                if not np.array_equal(saved, expected):
                    raise ValueError(f'{path}: exported pixels differ from current shared experiment')
            path = pred / name
            saved = png(path, path.read_bytes(), decode=True)
            if saved.shape != y.shape:
                raise ValueError(f'{path}: invalid output grid')
            yield saved
