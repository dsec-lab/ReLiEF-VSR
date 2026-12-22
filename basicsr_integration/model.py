"""Preserve training provenance on native BasicSR manifest checkpoints."""
from pathlib import Path

import torch
from basicsr.models.video_recurrent_model import VideoRecurrentModel
from basicsr.utils.dist_util import master_only

from relief.training.basicvsr_run import check_holdout, checkpoint_groups, safe_torch_save, train_group_ids
from relief.evaluation.experiment import digest
from .dataset import selected_manifest_rows


class ReLiEFManifestVideoModel(VideoRecurrentModel):
    """Use the stock optimizer/loss/model; record grouped origins for later holdout checks."""
    def __init__(self, opt):
        init_path = opt['path'].get('pretrain_network_g')
        groups = checkpoint_groups(init_path) if init_path else set()
        manifest_hashes = {}
        grouped_rows = []
        for name, dataset in opt['datasets'].items():
            if dataset['type'] != 'ReLiEFPairedVideoDataset':
                raise ValueError('use ReLiEFPairedVideoDataset for each split of ReLiEFManifestVideoModel')
            rows, manifest_hashes[name] = selected_manifest_rows(dataset)
            if dataset['phase'] == 'train':
                groups.update(train_group_ids([row for row in rows if row.split == 'train']))
            grouped_rows.extend(rows)
        for row in grouped_rows:
            check_holdout(row, groups)
        self.manifest_meta = dict(stage='basicvsr', basicvsr_backend='upstream',
                                  groups=sorted(groups), manifest_hashes=manifest_hashes,
                                  initial_weights_sha256=digest(init_path) if init_path else None)
        super().__init__(opt)

    def feed_data(self, data):
        super().feed_data(data)
        # Upstream validation unsqueezes then immediately squeezes the loader's tensors
        # in place. On CPU, Tensor.to('cpu') gives the very same object. Keep independent
        # shape metadata for the model while sharing the underlying pixel storage.
        if self.device.type == 'cpu':
            self.lq = self.lq.view_as(self.lq)
            if 'gt' in data:
                self.gt = self.gt.view_as(self.gt)

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        # Upstream's allocation hardcodes CUDA and retains the first dataset's folders.
        # Allocate from the active manifest on the model device, keeping native scoring.
        metrics = self.opt['val'].get('metrics')
        if metrics:
            ds = dataloader.dataset
            center_only = self.opt['val'].get('center_frame_only', False)
            self.metric_results = {
                folder: torch.zeros(1 if center_only else row.length, len(metrics), device=self.device)
                for folder,row in zip(ds.folders,ds.rows)
            }
            self._initialize_best_metric_results(ds.opt['name'])
        return super().dist_validation(dataloader, current_iter, tb_logger, save_img)

    @master_only
    def save_network(self, net, net_label, current_iter, param_key='params'):
        networks = net if isinstance(net, list) else [net]
        names = param_key if isinstance(param_key, list) else [param_key]
        if len(networks) != len(names):
            raise ValueError('every model in a native checkpoint must have a parameter key')
        payload = {'meta': self.manifest_meta}
        for name, network in zip(names, networks):
            weights = self.get_bare_model(network).state_dict()
            payload[name] = {key:value.detach().cpu() for key,value in weights.items()}
        step = 'latest' if current_iter == -1 else current_iter
        safe_torch_save(Path(self.opt['path']['models']) / f'{net_label}_{step}.pth', payload)
