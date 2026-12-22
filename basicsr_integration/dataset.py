"""Adapt our grouped paired-video manifests for BasicSR's native training loader."""
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import Dataset

from relief.training.basicvsr_run import selected_data, training_pair
from relief.data.video_data import read_sample


def selected_manifest_rows(opt):
    paths = opt['manifests']
    if not isinstance(paths, list) or not paths:
        raise ValueError('manifests must be a list of CSV paths')
    files = [Path(p).expanduser() for p in paths]
    return selected_data(SimpleNamespace(manifest=files[0], add_manifest=files[1:],
                                         dataset=opt.get('select_datasets')))


class ReLiEFPairedVideoDataset(Dataset):
    """Train with random aligned crops; validate/test with complete paired sequences."""
    def __init__(self, opt):
        phase = opt.get('phase')
        split = {'train':'train', 'val':'dev', 'test':'test'}.get(phase)
        if split is None:
            raise ValueError(f'unsupported BasicSR dataset phase: {phase}')
        if opt.get('scale', 4) != 4:
            raise ValueError('ReLiEF requires scale=4')
        self.opt = opt
        rows, _ = selected_manifest_rows(opt)
        self.rows = [r for r in rows if r.split == split]
        if not self.rows or any(r.hr is None for r in self.rows):
            raise ValueError(f'the {split} selection must contain paired LR/HR videos')
        if phase == 'train':
            self.frames, self.patch = int(opt['num_frame']), int(opt['lr_patch'])
            if self.frames < 2 or self.patch <= 32:
                raise ValueError('num_frame must be at least 2; lr_patch must exceed 32')
            if any(r.length < self.frames for r in self.rows):
                raise ValueError('a training clip is shorter than num_frame; lower it or change the selection')
        else:
            self.folders = ['~'.join((r.dataset,r.protocol,r.group,r.clip)) for r in self.rows]
            self.data_info = dict(folder=[folder for folder,row in zip(self.folders,self.rows)
                                         for _ in row.frame_ids])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.opt['phase'] != 'train':
            lr, hr, _ = read_sample(row, need_hr=True)
            return dict(lq=torch.from_numpy(lr), gt=torch.from_numpy(hr),
                        folder=self.folders[index], lq_path=str(row.lr))
        _, lr, hr = training_pair(row, random, self.frames, self.patch)
        return dict(lq=torch.from_numpy(lr).contiguous(), gt=torch.from_numpy(hr).contiguous())
