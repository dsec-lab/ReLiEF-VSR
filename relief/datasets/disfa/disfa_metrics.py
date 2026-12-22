"""Paired RGB and held-out probe scores for the controlled DISFA experiment."""
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import tempfile

import numpy as np
import torch

from relief.evaluation.basicvsr_compare import FIELDS, checked_result, load_run
from relief.data.clips import AUS, labels
from relief.evaluation.experiment import digest, load_model
from relief.evaluation.rgb_ssim import ssim_rgb
from relief.data.video_data import load_samples, read_sample


@torch.inference_mode()
def read_au(reader,frames,device):
    blocks = []
    for start in range(0,len(frames),4):
        data = torch.from_numpy(np.array(frames[start:start+4],dtype=np.float32,copy=True)).to(device)
        blocks.append(reader(data).cpu().numpy())
    return np.concatenate(blocks) * 5


def au_scores(prediction,truth):
    if prediction.shape!=truth.shape or not np.isfinite(prediction).all():
        raise ValueError('invalid evaluation-probe output')
    error = np.abs(prediction-truth)
    au = AUS.index(12)
    target_delta, predicted_delta = np.diff(truth[:,au]), np.diff(prediction[:,au])
    mask = np.isfinite(target_delta) & (np.abs(target_delta)>=.99)
    signed = np.sign(target_delta[mask])*predicted_delta[mask]
    au12_error = error[:, au]
    return dict(au_mae_0_5=float(np.nanmean(error)),
                au12_mae_0_5=float(np.nanmean(au12_error)) if np.isfinite(au12_error).any() else None,
                changing_pairs=int(mask.sum()),au12_reversed_pairs=int((signed < -1e-6).sum()),
                au12_flat_pairs=int((np.abs(signed) <= 1e-6).sum()))


def write_table(path,records):
    with tempfile.NamedTemporaryFile('w',encoding='utf-8',newline='',dir=path.parent,delete=False) as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        temp = Path(stream.name)
    temp.replace(path)


def report(manifest,run_dirs,probe_path,out,device,split='test'):
    stamp = hashlib.sha256(bytes.fromhex(digest(manifest))).hexdigest()
    indices = {name:load_run(folder,stamp) for name,folder in run_dirs.items()}
    samples = {tuple(getattr(s,k) for k in FIELDS):s for s in load_samples(manifest) if s.split==split}
    if not samples or any(set(idx)!=set(samples) for idx in indices.values()):
        raise ValueError(f'comparison requires exactly the same {split} subjects, clips and protocols for every method')
    reader, seen = load_model(probe_path,'hr-au',device)
    if seen & {s.subject for s in samples.values()}:
        raise ValueError(f'{split} subjects occur in evaluation-probe training')
    clips = []
    for key,s in sorted(samples.items()):
        _,hr,_ = read_sample(s,need_hr=True)
        target = 5*labels(s.au,len(hr))
        outputs = {name:checked_result(run_dirs[name],idx[key],s) for name,idx in indices.items()}
        for name,x in [('Reference-HR',hr),*outputs.items()]:
            if x.shape!=hr.shape or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
                raise ValueError(f'{key}: invalid float RGB output for {name}')
            probe = read_au(reader,x,device)
            mse = mean_frame_psnr = ssim = None
            if name!='Reference-HR':
                frame_mse = [np.mean(np.square(np.subtract(xx,yy,dtype=np.float64))) for xx,yy in zip(x,hr)]
                mse = float(np.mean(frame_mse))
                mean_frame_psnr = float(np.mean([-10*np.log10(v) if v else float('inf') for v in frame_mse]))
                ssim = float(np.mean([ssim_rgb(xx,yy) for xx,yy in zip(x,hr)]))
            clips.append(dict(method=name,subject=s.subject,clip=s.clip,frames=s.length,mse_rgb=mse,
                              mean_frame_psnr_db=mean_frame_psnr,ssim_rgb=ssim,**au_scores(probe,target)))
    summary = []
    for name in ['Reference-HR',*indices]:
        rows = [r for r in clips if r['method']==name]
        subjects = defaultdict(list)
        for r in rows:
            subjects[r['subject']].append(r)
        def mean(col):
            values = [[v[col] for v in windows if v[col] is not None] for windows in subjects.values()]
            available = [np.mean(v) for v in values if v]
            return float(np.mean(available)) if available else None
        denominator = sum(v['changing_pairs'] for v in rows)
        opposite = sum(v['au12_reversed_pairs'] for v in rows)
        flat = sum(v['au12_flat_pairs'] for v in rows)
        mse = mean('mse_rgb') if name!='Reference-HR' else None
        summary.append(dict(method=name,subjects=len(subjects),clips=len(rows),frames=sum(v['frames'] for v in rows),
                      subject_balanced_mse_rgb=mse,psnr_of_subject_balanced_mse_db=(
                      float('inf') if mse==0 else -10*np.log10(mse)) if mse is not None else None,
                      subject_balanced_mean_frame_psnr_db=mean('mean_frame_psnr_db') if mse is not None else None,
                      subject_balanced_ssim_rgb=mean('ssim_rgb') if mse is not None else None,
                      probe_au_mae_0_5=mean('au_mae_0_5'),probe_au12_mae_0_5=mean('au12_mae_0_5'),
                      pooled_au12_changing_pairs=denominator,pooled_reversed_pairs=opposite,pooled_flat_pairs=flat,
                      pooled_reverse_fraction=opposite/denominator if denominator else None,
                      pooled_direction_accuracy=(denominator-opposite-flat)/denominator if denominator else None))
    write_table(out/'clips.csv',clips)
    write_table(out/'summary.csv',summary)
    print((out/'summary.csv').read_text(),end='')
