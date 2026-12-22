"""Optional frozen-restoration DFEW readout with ordered images, AU evidence and language LoRA."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from relief.core.shared_refinement import POLICIES, project, restore, rgb8_codes
from relief.data.clips import AUS
from relief.datasets.dfew.prepare_dfew import CLASSES
from relief.datasets.dfew.dfew_expression import metrics
from relief.evaluation.experiment import digest
from relief.study.fit import System, checked_metadata, json_write
from relief.training.basicvsr_run import safe_torch_save
from relief.training.train import seed_all

CONDITIONS = ('lr', 'projected', 'dense_uniform', 'full', 'DicFace')
ATTRIBUTION = {
    'lr_srtable': ('lr', 'sr'),
    'full_srtable': ('full', 'sr'),
    'full_video_only': ('full', 'none'),
    'lr_video_only': ('lr', 'none'),
    'lr_table_only': ('none', 'lr')
}


class LanguageLoRA(nn.Module):

    def __init__(self, linear, rank=8):
        super().__init__()
        self.base = linear
        self.left = nn.Linear(linear.in_features, rank, bias=False, device=linear.weight.device)
        self.right = nn.Linear(rank, linear.out_features, bias=False, device=linear.weight.device)
        nn.init.zeros_(self.right.weight)
        self.scale = 2.

    def forward(self, x):
        return self.base(x) + (self.right(self.left(x.float())) * self.scale).to(x.dtype)


def attach(model):
    model.requires_grad_(False)
    names = [
        n for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and '.language_model.' in n and n.endswith(('.self_attn.q_proj',
                                                                                '.self_attn.v_proj'))
    ]
    if not names:
        raise ValueError('no Qwen3-VL language self-attention projections found')
    for name in names:
        parent, child = name.rsplit('.', 1)
        layer = model.get_submodule(parent)
        setattr(layer, child, LanguageLoRA(getattr(layer, child)))
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def starts(length):
    span = max(0, length - 16)
    return tuple(dict.fromkeys([span // 3, (2 * span) // 3]))


def evidence_views(system, c, start, conditions, dic_cache):
    n = min(16, c.length)
    low, _, raw, masks, motion = system.window(c, start, n)
    box = system.evidence(c, start, low, False)
    frames = {}
    with torch.no_grad():
        au_lr = system.lr_reader(low)[0].cpu().numpy()
        au_sr = None
        for cond in conditions:
            if cond == 'lr':
                x = F.interpolate(low, scale_factor=4, mode='bicubic', align_corners=False)
            elif cond == 'projected':
                x = project(raw, low, c.protocol)
            elif cond == 'DicFace':
                continue
            else:
                x, _ = restore(raw, low, box, system.reader, system.model, masks, c.protocol, system.a.cfg,
                               POLICIES[cond], motion=motion)
            codes = rgb8_codes(x)
            if cond == 'full':
                au_sr = system.reader(codes.float().div(255)).cpu().numpy()
            arr = codes.permute(0, 2, 3, 1).cpu().numpy()
            frames[cond] = [Image.fromarray(f) for f in arr]
        if 'DicFace' in conditions:
            with np.load(dic_cache / c.split / (c.name + '.npz'), allow_pickle=False) as record:
                if str(record['lr_' + str(start)].item()) != digest_array(low.cpu().numpy()):
                    raise ValueError('DicFace readout window differs from current LR')
                frames['DicFace'] = [Image.fromarray(f) for f in record['x_' + str(start)]]
    return frames, au_lr, au_sr


def digest_array(x):
    return sha256(np.ascontiguousarray(x, dtype='<f4').tobytes()).hexdigest()


def dicface_cache(a, clips):
    """Separate process to isolate upstream DicFace imports. Store only prespecified windows."""
    import os, tempfile
    from relief.study.baselines import DicFace, WEIGHTS_SHA256, REVISION, existing_dfew, cached_dfew
    net = DicFace(a)
    previous = existing_dfew(a)
    root = a.out / 'reader_dicface'
    checked_metadata(
        root / 'settings.json',
        dict(weights=WEIGHTS_SHA256,
             revision=REVISION,
             manifest=digest(a.paths['dfew']),
             fold=a.fold,
             device=a.device))
    for c in clips:
        if c.domain != 'dfew':
            continue
        dest = root / c.split / (c.name + '.npz')
        if dest.exists():
            continue
        offsets = starts(c.length)
        n = min(16, c.length)
        wanted = {i for s in offsets for i in range(s, s + n)}
        keep = {}
        for i, frame in enumerate(
                cached_dfew(previous, c) if previous and c.split == 'test' else net.clip(c)):
            if i in wanted:
                keep[i] = np.rint(frame.transpose(1, 2, 0) * 255).astype('uint8')
        data = {}
        for s in offsets:
            data['x_' + str(s)] = np.stack([keep[i] for i in range(s, s + n)])
            data['lr_' + str(s)] = digest_array(c.pair(s, n)[0])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            np.savez_compressed(f, **data)
        os.replace(f.name, dest)
    json_write(root / 'complete.json', dict(clips=sum(c.domain == 'dfew' for c in clips)))


def prompt(processor, images, table, device):
    desc = 'Choose one visible facial expression: ' + ', '.join(CLASSES) + '.'
    if images:
        desc += ' The face crops appear in chronological order.'
    if table is not None:
        values = [' '.join(f'{v:.2f}' for v in row) for row in table]
        desc += '\nEstimated intensities [0,1], chronological rows, AU columns ' + ','.join(map(
            str, AUS)) + ':\n' + '\n'.join(values)
    content = [{'type': 'image'} for _ in images] + [{'type': 'text', 'text': desc}]
    template = processor.apply_chat_template([{
        'role': 'user',
        'content': content
    }],
                                             tokenize=False,
                                             add_generation_prompt=True)
    # Equal spatial and token budget across image conditions. Short clips supply their actual frames.
    pics = [im.resize((160, 160), Image.Resampling.BILINEAR) for im in images]
    inputs = processor(text=[template], images=pics or None, return_tensors='pt')
    return inputs.to(device)


def label_logp(model, inputs, ids):
    if not ids:
        raise ValueError('empty class tokenization')
    kw = dict(inputs)
    prefix = kw['input_ids']
    tail = prefix.new_tensor([ids])
    kw['input_ids'] = torch.cat([prefix, tail], 1)
    for k in ('attention_mask', 'token_type_ids', 'mm_token_type_ids'):
        if k in kw:
            kw[k] = torch.cat([kw[k], torch.full_like(tail, int(k == 'attention_mask'))], 1)
    scores = model(**kw, use_cache=False, logits_to_keep=len(ids) + 1).logits[0, -len(ids) - 1:-1].float()
    return scores.log_softmax(-1).gather(1, tail.T).mean()


def run(a, clips):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from relief.study.runner import csv_atomic, verify_frozen
    verify_frozen(a)
    root = a.out / 'multimodal'
    cache = a.out / 'reader_dicface'
    if not (cache / 'complete.json').is_file():
        raise ValueError('complete the DicFace readout window cache first')
    folder = a.qwen_model.resolve(strict=True)
    model_paths = sorted([
        *folder.glob('*.safetensors'), *folder.glob('*.json'), *folder.glob('*.jinja'), *folder.glob('*.txt')
    ])
    if not any(x.suffix == '.safetensors' for x in model_paths):
        raise ValueError('provide the local Qwen3-VL-2B-Instruct snapshot')
    config = json.loads((folder / 'config.json').read_text())
    if config.get('model_type') != 'qwen3_vl' or config['text_config']['hidden_size'] != 2048:
        raise ValueError('expected Qwen3-VL-2B model configuration')
    study = dict(fold=a.fold,
                 snapshot={x.name: digest(x)
                           for x in model_paths},
                 epochs=a.reader_epochs,
                 train_clips_per_epoch=a.reader_steps,
                 lr=1e-4,
                 rank=8,
                 seed=a.seed,
                 dev_clips_per_class=8,
                 frozen=digest(a.out / 'frozen.json'),
                 conditions=list(CONDITIONS),
                 frames='ordered images at 160x160',
                 labels=list(CLASSES),
                 common_table='frozen DISFA LR reader',
                 audio=False)
    checked_metadata(root / 'design.json', study)
    rows = [c for c in clips if c.domain == 'dfew']
    system = System(a, clips)
    system.freeze_for_test()
    seed_all(a.seed)
    dtype = torch.bfloat16 if str(
        a.device).startswith('cuda') and torch.cuda.is_bf16_supported() else torch.float32
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(folder,
                                                            local_files_only=True,
                                                            dtype=dtype,
                                                            attn_implementation='sdpa').to(a.device)
    params = attach(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    vocab = [processor.tokenizer.encode(label, add_special_tokens=False) for label in CLASSES]
    opt = torch.optim.AdamW(list(params.values()), lr=1e-4)
    best = -1
    best_state = None
    first = 0
    last = root / 'last.pt'
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(saved['current'][k])
        opt.load_state_dict(saved['optimizer'])
        best, best_state, first = saved['best_uar'], saved['best'], saved['epoch']

    @torch.inference_mode()
    def score(c, primary_only=False):
        specs = {
            'full': ('full', 'lr')
        } if primary_only else {
            **{
                v: (v, 'lr')
                for v in CONDITIONS
            },
            **ATTRIBUTION
        }
        probs = {k: [] for k in specs}
        for s in starts(c.length):
            needed = list(dict.fromkeys(v for v, _ in specs.values() if v != 'none'))
            frames, lr, sr = evidence_views(system, c, s, needed, cache)
            for key, (view, table) in specs.items():
                inp = prompt(processor, frames.get(view, []), {
                    'lr': lr,
                    'sr': sr,
                    'none': None
                }[table], a.device)
                vals = torch.stack([label_logp(model, inp, y) for y in vocab]).softmax(0)
                probs[key].append(vals.cpu().numpy())
        return [
            dict(condition=k, clip=c.name, label=int(c.row['label']), pred=int(np.mean(v, axis=0).argmax()))
            for k, v in probs.items()
        ]

    trainrows = [c for c in rows if c.split == 'train']
    dev = []
    for j in range(7):
        pool = [c for c in rows if c.split == 'dev' and int(c.row['label']) == j]
        random.Random(a.seed + j).shuffle(pool)
        dev.extend(pool[:8])
    for epoch in range(first, a.reader_epochs):
        rng = random.Random(a.seed + epoch)
        picks = rng.sample(trainrows, min(a.reader_steps, len(trainrows)))
        model.train()
        for i, c in enumerate(picks):
            cond = CONDITIONS[(i + epoch) % len(CONDITIONS)]
            s = rng.choice(starts(c.length))
            frames, lr, _ = evidence_views(system, c, s, [cond], cache)
            inp = prompt(processor, frames[cond], lr, a.device)
            opt.zero_grad(set_to_none=True)
            loss = -label_logp(model, inp, vocab[int(c.row['label'])])
            if not loss.isfinite(): raise FloatingPointError('nonfinite LoRA loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            opt.step()
        model.eval()
        vals = [score(c, True)[0] for c in dev]
        uar = metrics([r['label'] for r in vals], [r['pred'] for r in vals])['uar']
        current = {k: p.detach().cpu().clone() for k, p in params.items()}
        if uar > best:
            best, best_state = uar, current
        safe_torch_save(
            last,
            dict(epoch=epoch + 1, current=current, best=best_state, best_uar=best,
                 optimizer=opt.state_dict()))
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(best_state[k])
    if not (root / 'best_lora.pt').is_file():
        safe_torch_save(root / 'best_lora.pt',
                        dict(adapter=best_state, design_sha256=digest(root / 'design.json'), dev_uar=best))
    model.eval()
    records = []
    for c in rows:
        if c.split == 'test':
            f = root / 'predictions' / (c.name + '.json')
            if not f.exists():
                json_write(f, score(c))
            records.extend(json.loads(f.read_text()))
    csv_atomic(root / 'per_clip.csv', records)
    summary = []
    for cond in dict.fromkeys(r['condition'] for r in records):
        part = [r for r in records if r['condition'] == cond]
        summary.append(
            dict(condition=cond,
                 clips=len(part),
                 **metrics([r['label'] for r in part], [r['pred'] for r in part])))
    csv_atomic(root / 'summary.csv', summary)
