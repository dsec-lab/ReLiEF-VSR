"""Matched seven-class DFEW readout with a shared ResNet18 and temporal mean pooling."""
import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import statistics
import tempfile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18

from relief.evaluation.experiment import digest
from relief.datasets.dfew.prepare_dfew import frame_paths, load_pair


@dataclass(frozen=True)
class Clip:
    clip_id: str
    split: str
    label: int
    fold: int
    frames_dir: Path
    n_frames: int = 0


def load_manifest(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = [Clip(r['clip_id'], r['split'], int(r['label']), int(r['fold']),
                     Path(r['frames_dir']), int(r['n_frames'])) for r in csv.DictReader(stream)]
    if (not rows or len({r.fold for r in rows}) != 1 or rows[0].fold not in range(1, 6)
            or set(r.split for r in rows) != {'train', 'dev', 'test'}
            or len({r.clip_id for r in rows}) != len(rows)):
        raise ValueError(f'{path}: expected one fold with unique clip IDs and train/dev/test')
    for r in rows:
        if (len(r.clip_id) != 5 or not r.clip_id.isascii() or not r.clip_id.isdigit()
                or r.label not in range(7) or r.n_frames < 2 or not r.frames_dir.is_dir()):
            raise ValueError(f'{path}: invalid clip, label or directory: {r}')
    return rows


def sample_indices(length, count):
    if min(length, count) < 1:
        raise ValueError('Positive frame length and sample count required')
    return tuple((2*i + 1) * length // (2*count) for i in range(count))


@lru_cache(maxsize=1024)
def condition_paths(clip, root):
    native = tuple(frame_paths(clip.frames_dir))
    if not native or (clip.n_frames and len(native) != clip.n_frames):
        raise ValueError(f'{clip.frames_dir}: empty clip or frame count differs from the manifest')
    if root is None:
        return native
    folder = Path(root) / clip.clip_id
    paths = tuple(folder / f'{i:08d}.png' for i in range(len(native)))
    if {p.name for p in folder.iterdir()} != {p.name for p in paths}:
        raise ValueError(f'{folder}: expected exactly {len(native)} sequential RGB8 PNG frames')
    return paths


def condition_frames(clip, root, count, index_fn=sample_indices, image_size=224):
    if not isinstance(image_size, int) or image_size < 1:
        raise ValueError('positive integer reader image_size required')
    paths = condition_paths(clip, root)
    ids = tuple(index_fn(len(paths), count))
    if len(ids) != count or any(i < 0 or i >= len(paths) for i in ids):
        raise ValueError(f'{clip.clip_id}: temporal sampler returned invalid indices')
    chosen = [paths[i] for i in ids]
    if root is None:
        _, ref = load_pair(chosen)
        if image_size == 224:
            return torch.from_numpy(ref)
        pixels = np.rint(ref.transpose(0, 2, 3, 1)*255).astype(np.uint8)
        frames = [Image.fromarray(x).resize((image_size, image_size), Image.Resampling.BILINEAR) for x in pixels]
        return torch.from_numpy(np.stack([np.array(x) for x in frames])).permute(0, 3, 1, 2).float().div_(255)
    values = []
    for path in chosen:
        with path.open('rb') as stream:
            header = stream.read(26)
            if len(header) < 26 or header[24] != 8 or header[25] not in (0, 2):
                raise ValueError(f'{path}: expected an 8-bit RGB or grayscale PNG')
            stream.seek(0)
            with Image.open(stream) as image:
                if (image.format != 'PNG' or image.size != (224, 224) or image.n_frames != 1
                        or 'transparency' in image.info):
                    raise ValueError(f'{path}: expected a single opaque 224x224 PNG')
                rgb = image.convert('RGB')
                if image_size != 224:
                    rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
                values.append(np.array(rgb))
    return torch.from_numpy(np.stack(values)).permute(0, 3, 1, 2).float().div_(255)


class Clips(Dataset):
    def __init__(self, rows, root, frames, index_fn=sample_indices, image_size=224):
        self.rows = rows
        self.root = root
        self.frames = frames
        self.index_fn = index_fn
        self.image_size = image_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        return condition_frames(r, self.root, self.frames, self.index_fn, self.image_size), r.label, r.clip_id


class Reader(nn.Module):
    def __init__(self, imagenet=None):
        super().__init__()
        self.encoder = resnet18(weights=None)
        if imagenet is not None:
            self.encoder.load_state_dict(torch.load(imagenet, map_location='cpu', weights_only=True))
        self.encoder.fc = nn.Linear(self.encoder.fc.in_features, 7)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, video):
        b, t, c, h, w = video.shape
        logits = self.encoder((video.reshape(b*t, c, h, w) - self.mean) / self.std)
        return logits.reshape(b, t, 7).mean(1)


def metrics(targets, preds):
    y = np.asarray(targets, dtype=np.int64)
    p = np.asarray(preds, dtype=np.int64)
    if y.ndim != 1 or p.shape != y.shape or (p < 0).any() or (p >= 7).any() or set(y.tolist()) != set(range(7)):
        raise ValueError('Scoring requires seven represented ground-truth classes and one valid prediction per clip')
    cm = np.bincount(7*y + p, minlength=49).reshape(7, 7)
    tp = cm.diagonal()
    return dict(war=float(tp.sum()/len(y)), uar=float((tp/cm.sum(1)).mean()),
                macro_f1=float((2*tp/(cm.sum(1) + cm.sum(0))).mean()))


def loader(rows, root, a, frames, shuffle=False, index_fn=sample_indices, image_size=224):
    return DataLoader(Clips(rows, root, frames, index_fn, image_size), batch_size=a.batch_size, shuffle=shuffle,
                      num_workers=a.workers, pin_memory=str(a.device).startswith('cuda'))


@torch.inference_mode()
def read(net, batches, device):
    net.eval()
    result = []
    for inputs, target, ids in batches:
        logits = net(inputs.to(device, non_blocking=True))
        if logits.shape != (len(target), 7) or not torch.isfinite(logits).all():
            raise ValueError('Expected one finite seven-class logits vector per clip')
        prob = logits.softmax(1).cpu()
        for clip, truth, probs in zip(ids, target.tolist(), prob.tolist()):
            result.append(dict(clip_id=clip, label=truth, pred=int(np.argmax(probs)),
                               **{f'p{k}': p for k,p in enumerate(probs)}))
    return result


def scores(records):
    return metrics([i['label'] for i in records], [i['pred'] for i in records])


def paired_vs_base(predictions, base):
    if len(predictions) != len(base) or any(
            (r['clip_id'], r['label']) != (b['clip_id'], b['label']) for r,b in zip(predictions, base)):
        raise ValueError('Paired readouts require the same ordered test clips and labels')
    improved = worsened = 0
    for r,b in zip(predictions, base):
        now, before = r['pred'] == r['label'], b['pred'] == b['label']
        improved += int(now and not before)
        worsened += int(before and not now)
    new_scores, base_scores = scores(predictions), scores(base)
    return dict(wrong_to_correct=improved, correct_to_wrong=worsened,
                **{f'delta_{k}': v-base_scores[k] for k,v in new_scores.items()})


def save_csv(path, records):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def train(a):
    rows = load_manifest(a.manifest)
    train_rows = [r for r in rows if r.split == 'train']
    dev_rows = [r for r in rows if r.split == 'dev']
    for subset in [train_rows, dev_rows]:
        if {r.label for r in subset} != set(range(7)):
            raise ValueError('This expression training/selection split needs examples of all seven classes')
    torch.manual_seed(a.seed)
    net = Reader(a.imagenet_weights).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.01)
    train_batches = loader(train_rows, None, a, a.frames, shuffle=True)
    dev_batches = loader(dev_rows, None, a, a.frames)
    meta = dict(method='resnet18-temporal-mean-v1', fold=rows[0].fold,
                manifest_sha256=digest(a.manifest), frames=a.frames, seed=a.seed,
                lr=a.lr, batch_size=a.batch_size, epochs=a.epochs,
                imagenet_sha256=digest(a.imagenet_weights) if a.imagenet_weights else None,
                training_input='native reference', selection='max native dev UAR; earliest tie')
    a.out.mkdir(exist_ok=False, parents=True)
    save_json(a.out/'run.json', meta)
    best = -1.
    history = []
    for epoch in range(1, a.epochs+1):
        net.train()
        total = 0.
        for inputs, target, _ in train_batches:
            target = target.to(a.device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(inputs.to(a.device, non_blocking=True)), target)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            opt.step()
            total += loss.item() * target.numel()
        dev = scores(read(net, dev_batches, a.device))
        history.append(dict(epoch=epoch, train_ce=total/len(train_rows), **dev))
        if dev['uar'] > best:
            best = dev['uar']
            with tempfile.TemporaryDirectory(dir=a.out) as tmp:
                pending = Path(tmp)/'best.pt'
                torch.save(dict(meta=meta, epoch=epoch, dev=dev, model=net.state_dict()), pending)
                pending.replace(a.out/'best.pt')
        save_csv(a.out/'history.csv', history)
        print(f'epoch={epoch} train_ce={total/len(train_rows):.4f} dev_UAR={dev["uar"]:.2%}', flush=True)


def score(a):
    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    meta = ckpt['meta']
    rows = load_manifest(a.manifest)
    if (meta['manifest_sha256'], meta['fold']) != (digest(a.manifest), rows[0].fold):
        raise ValueError('Reader belongs to a different fold or manifest')
    net = Reader()
    net.load_state_dict(ckpt['model'])
    score_frozen(a, net, frames=meta['frames'], method=meta['method'], training_meta=meta,
                 selected_epoch=ckpt['epoch'])


def score_frozen(a, net, *, frames, method, training_meta, selected_epoch=None, index_fn=sample_indices,
                 image_size=224):
    """Score a fixed reader taking B,T,3,H,W unit-range RGB and returning B,7 class logits."""
    rows = load_manifest(a.manifest)
    test = [r for r in rows if r.split == 'test']
    stamp = digest(a.manifest)
    export = json.loads((a.restored/'run.json').read_text())
    if (export['manifest_sha256'], int(export['fold']), export['split']) != (stamp, rows[0].fold, 'test'):
        raise ValueError('Restored clips belong to a different fold, manifest, or split')
    if not export['saved_pngs'] or export['clip_lengths'] != {r.clip_id: r.n_frames for r in test}:
        raise ValueError('Export does not contain the matching test frame roster')
    conditions = {key:a.restored/key for key in ('ref','lr','basicvsr','relief')}
    extra_provenance = {}
    for value in a.condition:
        key, sep, path = value.partition('=')
        if not sep or not key.strip() or not path.strip() or key in conditions:
            raise ValueError('--condition requires a unique NAME=DIR')
        conditions[key] = Path(path)
        sidecar = conditions[key].with_name(conditions[key].name + '.run.json')
        if sidecar.is_file() or key.casefold() == 'dicface':
            source = json.loads(sidecar.read_text())
            if (str(source['method']).casefold() != key.casefold()
                    or source['native_sha256'] != digest(a.restored/'run.json')):
                raise ValueError(f'{sidecar}: different external method or source export')
            extra_provenance[key] = source
    expected_ids = {r.clip_id for r in test}
    for root in conditions.values():
        if {p.name for p in root.iterdir()} != expected_ids:
            raise ValueError(f'{root}: unexpected or missing test clips')
    net.to(a.device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.out.exists():
        raise FileExistsError(a.out)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        ready = Path(tmp)/'report'
        ready.mkdir()
        details, summary, by_condition = [], [], {}
        for key, root in conditions.items():
            preds = read(net, loader(test, root, a, frames, index_fn=index_fn, image_size=image_size), a.device)
            stats = scores(preds)
            by_condition[key] = preds
            summary.append(dict(fold=rows[0].fold, condition=key, n=len(preds), **stats))
            details.extend(dict(fold=rows[0].fold, condition=key, **r) for r in preds)
            print(key, ' '.join(f'{name}={v:.2%}' for name,v in stats.items()), flush=True)
        save_csv(ready/'predictions.csv', details)
        save_csv(ready/'metrics.csv', summary)
        save_csv(ready/'paired_vs_basicvsr.csv', [
            dict(fold=rows[0].fold, condition=k, n=len(v), **paired_vs_base(v, by_condition['basicvsr']))
            for k,v in by_condition.items() if k != 'basicvsr'])
        save_json(ready/'run.json', dict(method=method, fold=rows[0].fold, frames=frames, image_size=image_size,
                  manifest_sha256=stamp, reader_sha256=digest(a.checkpoint),
                  reader_training=training_meta, selected_epoch=selected_epoch,
                  restoration_metadata=export, external_provenance=extra_provenance,
                  conditions={k:str(v.resolve()) for k,v in conditions.items()},
                  units='fraction', sampling=(f'{index_fn.__module__}.{index_fn.__name__}')))
        ready.rename(a.out)


def aggregate(a):
    per_fold = {}
    tested_ids = set()
    common_conditions = None
    reader_settings = None
    for root in a.results:
        run = json.loads((root/'run.json').read_text())
        fold = int(run['fold'])
        if fold in per_fold or fold not in range(1,6):
            raise ValueError(f'{root}: unexpected or repeated fold')
        train_settings = {k:v for k,v in run['reader_training'].items() if k not in ('fold','manifest_sha256')}
        restore = run['restoration_metadata']
        sr_settings = {k:restore.get(k) for k in ('stage','settings','base_sha256','init_vfhq_sha256',
                       'max_train_clips','max_dev_clips','input','reference_hw','lr_hw','pixel_precision','selection',
                       'reference_preprocessing')}
        extras = {name:{k:v for k,v in obj.items() if k not in ('native_sha256','device')}
                  for name,obj in run.get('external_provenance',{}).items()}
        settings = (run['method'], run.get('frames'), run.get('image_size', 224), run['sampling'],
                    train_settings, sr_settings, extras)
        if reader_settings is not None and reader_settings != settings:
            raise ValueError('Reader or restoration protocols differ across folds')
        reader_settings = settings
        by_cond = {}
        with (root/'predictions.csv').open() as f:
            for row in csv.DictReader(f):
                clip = row['clip_id']
                records = by_cond.setdefault(row['condition'], {})
                if clip in records or int(row['fold']) != fold:
                    raise ValueError(f'{root}: duplicated clip or erroneous fold')
                records[clip] = (int(row['label']), int(row['pred']))
        if not by_cond or set(by_cond) != set(run['conditions']):
            raise ValueError('Conditions missing from prediction table')
        if common_conditions is not None and common_conditions != set(by_cond):
            raise ValueError('Conditions differ across folds')
        common_conditions = set(by_cond)
        roster = None
        per_fold[fold] = {}
        for condition, records in by_cond.items():
            current = {k:v[0] for k,v in records.items()}
            if roster is not None and roster != current:
                raise ValueError('Clips or labels differ across conditions in the same fold')
            roster = current
            targets, preds = zip(*records.values())
            per_fold[fold][condition] = metrics(targets,preds)
        if tested_ids.intersection(roster):
            raise ValueError(f'{root}: a test clip occurs in multiple official folds')
        tested_ids.update(roster)
    if set(per_fold) != set(range(1,6)):
        raise ValueError('Provide one independent score directory for each of the five folds')
    result = []
    for condition in sorted(common_conditions):
        values = {k:statistics.mean(x[condition][k] for x in per_fold.values())
                  for k in ('war','uar','macro_f1')}
        result.append(dict(condition=condition, folds=5, **values))
    a.out.mkdir(parents=True, exist_ok=False)
    save_csv(a.out/'five_fold_mean.csv', result)
    for record in result:
        print(record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='task', required=True)
    t = sub.add_parser('train')
    s = sub.add_parser('score')
    for cli in (t,s):
        cli.add_argument('manifest', type=Path)
    t.add_argument('out', type=Path)
    t.add_argument('--frames', type=int, default=8)
    t.add_argument('--epochs', type=int, default=10)
    t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--seed', type=int, default=42)
    t.add_argument('--imagenet-weights', type=Path,
                   help='optional local torchvision ImageNet ResNet18 state dict, loaded before replacing head')
    s.add_argument('checkpoint', type=Path)
    s.add_argument('restored', type=Path, help='dfew_sr test export')
    s.add_argument('out', type=Path)
    s.add_argument('--condition', action='append', default=[], help='extra matched RGB8 condition, NAME=DIR')
    for cli in (t,s):
        cli.add_argument('--device', default='cuda')
        cli.add_argument('--batch-size', type=int, default=4)
        cli.add_argument('--workers', type=int, default=2)
    ag = sub.add_parser('aggregate', help='unweighted mean of per-fold metrics for a common set of image conditions')
    ag.add_argument('out', type=Path)
    ag.add_argument('results', type=Path, nargs=5)
    args = p.parse_args()
    if args.task != 'aggregate' and (args.batch_size <= 0 or args.workers < 0):
        p.error('positive batch size and nonnegative workers required')
    if args.task == 'train' and (args.frames <= 0 or args.epochs <= 0 or not math.isfinite(args.lr) or args.lr <= 0):
        p.error('positive frames, epochs and finite positive learning rate required')
    {'train': train, 'score': score, 'aggregate': aggregate}[args.task](args)


if __name__ == '__main__':
    main()
