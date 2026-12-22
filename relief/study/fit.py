"""One joint proposer per DFEW fold; AU supervision and calibration come from DISFA."""
import json
import math
from pathlib import Path
import random

import numpy as np
import torch

from relief.core.basicvsr_backbone import load_basicvsr
from relief.core.models import Proposer
from relief.core.motion_detail import PhaseProposer, motion_evidence
from relief.core.shared_refinement import FULL, POLICIES, project, restore, rgb8_codes, rollout
from relief.data.clips import labels
from relief.evaluation.experiment import digest, load_model
from relief.training.basicvsr_run import checkpoint_groups, check_holdout, safe_torch_save
from relief.training.train import seed_all
from relief.training.train_relief import launch
from relief.study.data import Tracks, balanced_epoch


def json_write(path, obj):
    import os, tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        print(file=f)
    os.replace(f.name, path)


def checked_metadata(path, obj):
    if path.is_file():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f'{path}: inputs or configuration changed; use a new --out')
    else:
        json_write(path, obj)


def auxiliary(a):
    out = a.out / 'aux'
    out.mkdir(exist_ok=True)
    ops = [('lr-au', 'lr_au.pt', a.seed), ('hr-au', 'hr_au.pt', a.seed), ('crossfit', 'boxes', a.seed),
           ('hr-au', 'probe.pt', a.seed + 101)]
    for command, name, seed in ops:
        if not (out / name).exists():
            launch('train', command, a.paths['disfa'], out / name, '--device', a.device, '--epochs',
                   a.au_epochs, '--seed', seed, '--folds', 3, '--alpha', a.alpha)
    return out


def as_tensor(x, device):
    if isinstance(x, np.ndarray) and not x.flags.writeable:
        x = x.copy()
    return torch.as_tensor(x, device=device, dtype=torch.float32)


class System:

    def __init__(self, a, clips):
        self.a = a
        self.tracks = Tracks(a.out / 'tracks', a.device)
        trained = checkpoint_groups(a.base)
        for c in clips:
            if c.domain != 'dfew':
                check_holdout(c.row, trained)
            elif c.split != 'train' and ('dfew', c.group) in trained:
                raise ValueError('backbone trained on held-out DFEW clips')
        self.base = load_basicvsr(a.base, device=a.device, backend='upstream').eval().requires_grad_(False)
        aux = a.out / 'aux'
        self.lr_reader, seen = load_model(aux / 'lr_au.pt', 'lr-au', a.device)
        self.reader, seen2 = load_model(aux / 'hr_au.pt', 'hr-au', a.device)
        train_subjects = {c.group for c in clips if c.domain == 'disfa' and c.split == 'train'}
        if seen != train_subjects or seen2 != seen:
            raise ValueError('AU readers must match the current DISFA train split')
        self.lr_reader.requires_grad_(False)
        self.reader.requires_grad_(False)
        audit = json.loads((aux / 'boxes/crossfit.json').read_text())
        if audit['manifest_hash'] != digest(a.paths['disfa']):
            raise ValueError('crossfit manifest mismatch')
        held = []
        for g in audit['groups']:
            if set(g['target']) & (set(g['fit']) | set(g['width'])):
                raise ValueError('out-of-fold leakage')
            held.extend(g['target'])
        if sorted(held) != sorted(seen):
            raise ValueError('out-of-fold subject roster mismatch')
        # Training-only widths keep the final calibration subjects out of model selection.
        self.provisional = float(np.median([g['multiplier'] for g in audit['groups']]))
        self.cal = None
        if a.network == 'legacy':
            self.model = Proposer().to(a.device)
        else:
            self.model = PhaseProposer(uses_motion=a.network == 'motion-phase').to(a.device)
        torch.nn.init.zeros_(self.model.out.bias)
        torch.nn.init.zeros_(self.model.out.weight)

    def freeze_for_test(self, checkpoint=None, design_file=None):
        aux = self.a.out / 'aux'
        best = checkpoint or self.a.out / 'best.pt'
        state = torch.load(best, map_location='cpu', weights_only=True)
        if state['config_sha256'] != digest(design_file or self.a.out / 'design.json'):
            raise ValueError('checkpoint belongs to a different design')
        if state['network'] != self.a.network:
            raise ValueError('checkpoint and requested proposer architectures differ')
        self.model.load_state_dict(state['model'], strict=True)
        cal = json.loads((aux / 'calibration.json').read_text())
        if cal['reader_sha256'] != digest(aux / 'lr_au.pt'):
            raise ValueError('calibration and reader mismatch')
        self.cal = cal
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def evidence(self, c, start, low, train):
        if c.domain == 'disfa' and train:
            boxes = np.load(self.a.out / 'aux/boxes' / c.group / (c.name + '.npy'),
                            allow_pickle=False,
                            mmap_mode='r')
            return tuple(as_tensor(v, self.a.device) for v in boxes[:, start:start + len(low)])
        q = self.cal['multiplier'] if self.cal else self.provisional
        if q is None:
            return low.new_zeros((len(low), 8)), low.new_ones((len(low), 8))
        mu, scale = self.lr_reader(low)
        return (mu - q * scale).clamp(0, 1), (mu + q * scale).clamp(0, 1)

    def window(self, c, start, n):
        low, ref = c.pair(start, n)
        masks = self.tracks.get(c, start, low)
        low, ref = (as_tensor(x, self.a.device) for x in (low, ref))
        with torch.no_grad():
            motion = None
            if self.a.network == 'motion-phase':
                restored, prev, nxt = self.base(low.unsqueeze(0), return_flows=True)
                raw = restored[0]
                motion = motion_evidence(low, project(raw, low, c.protocol), prev[0], nxt[0])
            else:
                raw = self.base(low.unsqueeze(0))[0]
        masks = tuple(as_tensor(m, self.a.device) if m is not None else None for m in masks)
        return low, ref, raw, masks, motion


@torch.no_grad()
def validate(sys, clips, policy, probe):
    a = sys.a
    data = {}
    for domain in a.paths:
        subset = sorted((c for c in clips if c.split == 'dev' and c.domain == domain),
                        key=lambda c: (c.group, c.name))
        random.Random(f'{a.seed}/dev/{domain}').shuffle(subset)
        vals = {}
        changed = active = count = 0
        widths = []
        probe_mae = {}
        for c in subset[:a.dev_clips or None]:
            n = min(c.length, a.frames)
            start = (c.length - n) // 2
            low, ref, raw, masks, motion = sys.window(c, start, n)
            box = sys.evidence(c, start, low, False)
            x, trace = restore(raw, low, box, sys.reader, sys.model, masks, c.protocol, a.cfg, policy, motion=motion)
            x0 = project(raw, low, c.protocol)
            if c.domain != 'disfa':
                x, x0 = (rgb8_codes(v).float().div(255) for v in (x, x0))
            else:
                y = as_tensor(labels(c.row.au, c.length)[start:start + n], a.device)
                known = y.isfinite()
                if known.any():
                    errors = [5 * (probe(v.float()) - y)[known].abs().mean().item() for v in (x, x0)]
                    probe_mae.setdefault(c.group, []).append(errors)
            changed += int(not torch.equal(x, x0))
            active += int(trace[0]['active_pairs'] > 0)
            count += 1
            widths.append((box[1] - box[0]).mean().item())
            err = (x.float() - ref).square().mean().item()
            init = (x0.float() - ref).square().mean().item()
            vals.setdefault(c.group, []).append((err, init))
        current, base = np.mean([np.mean(v, axis=0) for v in vals.values()], axis=0)
        data[domain] = dict(mse=float(current), initial_mse=float(base), groups=len(vals), windows=count,
                            changed_windows=changed, nonzero_fraction=changed / count,
                            active_windows=active, mean_au_interval_width=float(np.mean(widths)))
        if probe_mae:
            final, initial = np.mean([np.mean(v, axis=0) for v in probe_mae.values()], axis=0)
            data[domain].update(probe_au_mae=float(final), initial_probe_au_mae=float(initial))
    return data


def selection_score(domains, tolerance):
    ratios = []
    eligible = True
    for domain in domains.values():
        mse, initial = domain['mse'], domain['initial_mse']
        if not (math.isfinite(mse) and math.isfinite(initial) and min(mse, initial) >= 0):
            raise ValueError('invalid development MSE')
        ratios.append(math.log(max(mse, 1e-15) / max(initial, 1e-15)))
        eligible = eligible and mse <= (1 + tolerance) * initial
    return float(np.mean(ratios)), eligible


def train(a, clips, control=False, arm=None):
    aux = auxiliary(a)
    # Bind the exact auxiliary evidence and base used to produce this checkpoint.
    files = [a.base, aux / 'lr_au.pt', aux / 'hr_au.pt', aux / 'probe.pt', aux / 'boxes/crossfit.json']
    checked_metadata(a.out / 'weights.json', {str(p): digest(p) for p in files})
    seed_all(a.seed)
    sys = System(a, clips)
    probe, subjects = load_model(aux / 'probe.pt', 'hr-au', a.device)
    if subjects != {c.group for c in clips if c.domain == 'disfa' and c.split == 'train'}:
        raise ValueError('development AU probe must be fitted on training subjects only')
    probe.requires_grad_(False)
    opt = torch.optim.AdamW(sys.model.parameters(), lr=a.lr)
    work = a.out / 'uncapped_training' if control else a.out
    if arm:
        work = a.out / 'architecture' / arm
    work.mkdir(exist_ok=True, parents=True)
    training_policy = POLICIES['uncapped_fixed'] if control else FULL
    policy_name = 'uncapped_fixed' if control else 'full'
    last = work / 'last.pt'
    stamp = digest(a.out / 'design.json')
    if arm:
        policy_name = 'grid_only'
        training_policy = POLICIES[policy_name]
        checked_metadata(work / 'arm.json', dict(parent=stamp, network=a.network, policy=policy_name))
        stamp = digest(work / 'arm.json')
    # The zero-initialized head reproduces the projected initializer (dev log ratio 0).
    best_score, best_epoch, first = 0., 0, 1
    best_state = {k: v.detach().cpu().clone() for k, v in sys.model.state_dict().items()}
    if last.is_file():
        old = torch.load(last, map_location='cpu', weights_only=True)
        if old['config_sha256'] != stamp:
            raise ValueError('resume configuration mismatch')
        sys.model.load_state_dict(old['model'])
        opt.load_state_dict(old['optimizer'])
        best_score, best_epoch, best_state, first = old['best_score'], old['best_epoch'], old[
            'best_model'], old['epoch'] + 1
        del old
    for epoch in range(first, a.epochs + 1):
        seed_all(a.seed + epoch)
        rng = random.Random(a.seed + epoch)
        sys.model.train()
        losses = []
        visited_rounds, block_wins = {}, {}
        visited = {domain: set() for domain in a.paths}
        changed_windows = dict.fromkeys(a.paths, 0)
        for c in balanced_epoch(clips, a.steps, epoch, a.seed):
            n = min(c.length, a.frames)
            start = rng.randrange(c.length - n + 1)
            visited[c.domain].add((c.group, c.name, start, n))
            low, ref, raw, masks, motion = sys.window(c, start, n)
            box = sys.evidence(c, start, low, True)
            opt.zero_grad(set_to_none=True)
            _, trace, objective = rollout(raw,
                               low,
                               box,
                               sys.reader,
                               sys.model,
                               masks,
                               c.protocol,
                               a.cfg,
                               policy=training_policy,
                               target=ref,
                               motion=motion,
                               rounds=a.train_rounds)
            for row in trace:
                if 'loss' in row:
                    number = row['round'] + 1
                    visited_rounds[number] = visited_rounds.get(number, 0) + 1
                    block_wins[number] = block_wins.get(number, 0) + int(row['selected_budget'])
            changed_windows[c.domain] += int(any(r['event'] == 'accepted' for r in trace))
            if objective is None:
                raise ValueError(
                    'training stopped before the first proposal; revise the tail thresholds on development')
            losses.append(objective.detach().item())
            objective.backward()
            del objective, _
            torch.nn.utils.clip_grad_norm_(sys.model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if len(losses) % 50 == 0:
                print(
                    f'epoch={epoch}/{a.epochs} updates={len(losses)}/{3*a.steps} '
                    f'mean_loss={np.mean(losses):.7g}',
                    flush=True)
        sys.model.eval()
        domains = validate(sys, clips, training_policy, probe)
        val, eligible = selection_score(domains, a.max_dev_regression)
        if eligible and val < best_score:
            best_score, best_epoch = val, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in sys.model.state_dict().items()}
        record = dict(epoch=epoch,
                      loss=float(np.mean(losses)), visited_training_rounds=visited_rounds,
                      selected_block_updates=block_wins,
                      dev_log_ratio=val,
                      dev_eligible=eligible,
                      validation_policy=policy_name,
                      provisional_au_multiplier=sys.provisional,
                      sampling={d: dict(windows=a.steps, unique_clips=len({k[:2] for k in seen}),
                                        unique_windows=len(seen), windows_with_updates=changed_windows[d])
                                for d, seen in visited.items()},
                      dev=domains,
                      best_epoch=best_epoch)
        json_write(work / 'history' / f'{epoch:04d}.json', record)
        safe_torch_save(
            last,
            dict(model=sys.model.state_dict(),
                 optimizer=opt.state_dict(),
                 epoch=epoch,
                 config_sha256=stamp,
                 best_model=best_state,
                 best_epoch=best_epoch,
                 best_score=best_score))
        print(json.dumps(record), flush=True)
    if best_state is None:
        raise ValueError('no finite validation checkpoint')
    if not (work / 'best.pt').exists():
        safe_torch_save(work / 'best.pt',
                        dict(model=best_state, epoch=best_epoch, config_sha256=stamp, best_score=best_score,
                             network=a.network, proposer_parameters=sum(p.numel() for p in sys.model.parameters()),
                             validation_policy=policy_name, selected_initializer=(best_epoch == 0)))
    if best_epoch == 0:
        print(f'{policy_name}: development selection retained the projected initializer (epoch 0).', flush=True)
    if control or arm:
        return
    if not (aux / 'calibration.json').is_file():
        launch('experiment', 'calibrate', a.paths['disfa'], aux / 'calibration.json', '--lr-au',
               aux / 'lr_au.pt', '--alpha', a.alpha, '--device', a.device)
    checked_metadata(
        a.out / 'frozen.json', {
            p.name: digest(p)
            for p in
            [a.out / 'best.pt', a.out / 'design.json', a.out / 'weights.json', aux / 'calibration.json']
        })
    print('Frozen restoration checkpoint:', a.out / 'best.pt', 'epoch', best_epoch, flush=True)


class Stage3System:
    """Frozen balanced judges + independent SPyNet + three-round PhaseProposer."""

    def __init__(self, a, clips):
        from relief.core.phase_loss import pretrained_lpips
        from relief.baselines.keep_bridge import keep_cache_identity
        self.a = a
        self.tracks = Tracks(a.out/'tracks', a.device)
        self.lock = json.loads(Path(a.lock).read_text())
        if self.lock.get('schema') != 1:
            raise ValueError('unrecognized fixed stage-2 calibration schema')
        anchor, local = self.lock['anchor'],self.lock['local']
        if (anchor['method'] != 'joint_absolute' or anchor['alpha'] != .1 or
                not 0 <= anchor['q'] <= 1 or local['method'] != 'signed_delta' or
                local['h'] not in (4,8) or not 0 <= local['q'] <= 2 or
                not math.isfinite(local['slope']) or local['slope'] < 0 or
                local['au_index'] != a.cfg.au12_index):
            raise ValueError('invalid stage-2 anchor or local AU12 rule')
        roster = json.loads((Path(__file__).parents[1]/'datasets/disfa/stage2_split.json').read_text())
        for kind, attribute in [('hr-au','reader'),('lr-au','lr_reader')]:
            entry = self.lock['weights'][kind]
            path = Path(entry['path'])
            if digest(path) != entry['sha256']:
                raise ValueError(f'{kind} checkpoint differs from frozen stage-2 artifact')
            model, seen = load_model(path,kind,a.device)
            if seen != set(roster['train']) or not hasattr(model,'features'):
                raise ValueError(f'{kind}: unexpected training subjects or reader architecture')
            setattr(self,attribute,model.eval().requires_grad_(False))
        trained = checkpoint_groups(a.base)
        for clip in clips:
            if clip.split != 'train' and (clip.domain,clip.group) in trained:
                raise ValueError(f'backbone saw held-out {clip.domain}/{clip.group}')
        if a.backbone not in ('basicvsr','keep') or a.cfg.horizon < 3:
            raise ValueError('Stage 3 requires a supported initializer and a three-round horizon')
        self.base = load_basicvsr(a.base,device='cpu',backend='upstream').eval().requires_grad_(False)
        if a.backbone=='keep':
            self.keep_identity = keep_cache_identity(a.keep_cache)
            self.flow = self.base.spynet.to(a.device)
            del self.base
        else:
            self.base.to(a.device)
        self.model = PhaseProposer(width=a.width,uses_motion=True,checkpoint_blocks=True).to(a.device)
        self.metric = pretrained_lpips(a.device)
        # Fingerprint the actual calibration, full LPIPS-Squeeze weights and learned
        # linear metric, including RGB normalization buffers, for resume/profiling.
        import hashlib
        acc=hashlib.sha256()
        for name,t in sorted(self.metric.state_dict().items()):
            acc.update(name.encode())
            acc.update(t.detach().cpu().contiguous().numpy().tobytes())
        self.lpips_sha256 = acc.hexdigest()

    @torch.no_grad()
    def window(self, c, start, n):
        lr, reference = c.pair(start,n)
        mask_arrays = self.tracks.get(c,start,lr)
        low,raw,masks,motion,bounds,band=self._inputs(lr,mask_arrays,c.protocol)
        return low,as_tensor(reference,self.a.device),raw,masks,motion,bounds,band

    @torch.no_grad()
    def _inputs(self, lr, mask_arrays, protocol):
        from relief.baselines.keep_bridge import read_keep_window
        masks = tuple(as_tensor(m,self.a.device) if m is not None else None for m in mask_arrays)
        low=as_tensor(lr,self.a.device)
        if self.a.backbone=='basicvsr':
            batch, previous, nxt = self.base(low[None],return_flows=True)
            raw = batch[0]
            previous,nxt=previous[0],nxt[0]
        else:
            raw=as_tensor(read_keep_window(self.a.keep_cache,lr),self.a.device)
            previous=self.flow(low[1:],low[:-1])
            nxt=self.flow(low[:-1],low[1:])
        motion=motion_evidence(low,project(raw,low,protocol),previous,nxt)
        mu,_=self.lr_reader(low)
        anchor = self.lock['anchor']
        bounds = ((mu-anchor['q']).clamp(0,1),(mu+anchor['q']).clamp(0,1))
        local = self.lock['local']
        j,h=local['au_index'],local['h']
        center=(local['slope']*(mu[h:,j]-mu[:-h,j])).clamp(-1,1)
        band=(h,(center-local['q']).clamp(-1,1),(center+local['q']).clamp(-1,1),local.get('strict_tol',0.))
        return low,raw,masks,motion,bounds,band

    @torch.no_grad()
    def infer_lr(self, lr, masks, protocol):
        """Restore one ordered native LR window. No HR target, expression label or evaluator input."""
        low,raw,masks,motion,bounds,band=self._inputs(lr,masks,protocol)
        restored,trace,_=rollout(raw,low,bounds,self.reader,self.model,masks,protocol,self.a.cfg,
                                 rounds=3,motion=motion,local_band=band)
        return restored,trace

    def step(self, c, start, n, stress=False):
        from relief.core.phase_loss import WindowLoss
        if c.split != 'train':
            raise ValueError('stage-3 training accepts training windows only')
        low,ref,raw,masks,motion,bounds,band=self.window(c,start,n)
        criterion=WindowLoss(ref,self.reader,self.metric)
        _,trace,objective=rollout(raw,low,bounds,self.reader,self.model,masks,c.protocol,self.a.cfg,
                                  target=ref,rounds=3,motion=motion,criterion=criterion,
                                  local_band=band,profile_stress=stress,train_full_depth=True)
        return objective,trace

    @torch.no_grad()
    def _predict(self, c, start,n):
        low,ref,raw,masks,motion,bounds,band=self.window(c,start,n)
        result,trace,_=rollout(raw,low,bounds,self.reader,self.model,masks,c.protocol,self.a.cfg,
                               rounds=3,motion=motion,local_band=band)
        return result,trace,project(raw,low,c.protocol),ref

    @torch.no_grad()
    def infer(self,c,start,n):
        output,trace,_,_=self._predict(c,start,n)
        return output,trace

    @torch.no_grad()
    def validation(self,c,start,n):
        if c.split != 'dev':
            raise ValueError('stage-3 validation accepts development windows only')
        return self._errors(c,start,n)

    @torch.no_grad()
    def profile_evaluation(self,c,start,n):
        if c.split != 'train':
            raise ValueError('profile timing uses training windows only')
        return self._errors(c,start,n)

    def _errors(self,c,start,n):
        output,_,initial,ref=self._predict(c,start,n)
        return (output-ref).square().mean().item(),(initial-ref).square().mean().item()
