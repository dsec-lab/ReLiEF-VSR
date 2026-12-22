"""Evaluate the single unselected proposer update on the pilot's held-out actor."""
import argparse
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from relief import project_root
from relief.core.basicvsr_backbone import load_basicvsr
from relief.core.basicvsr_pipeline import observation_for
from relief.training.basicvsr_run import check_holdout, initial, psnr, selected_data, to_tensor, windows
from relief.evaluation.experiment import digest
from relief.core.models import Proposer
from relief.core.relief_vsr_core import project_observation
from relief.data.video_data import read_sample


@torch.inference_mode()
def score_clip(sample, base, proposer, frame_window, device):
    errors = np.zeros(3, dtype=np.float64)
    elements = 0
    for start, length, discard in windows(sample.length, frame_window):
        lr, hr, _ = read_sample(sample, need_hr=True, start=start, length=length)
        raw = initial(base, lr, device)
        x0 = to_tensor(project_observation(raw, lr, 4, observation_for(sample.protocol)), device)
        lower = torch.zeros(length, 8, device=device)
        update = proposer(to_tensor(lr, device), x0, lower, torch.ones_like(lower))
        candidate = (x0 + update).clamp(0, 1)
        reference = hr[discard:]
        for i, pred in enumerate((raw, x0.cpu().numpy(), candidate.cpu().numpy())):
            error = np.subtract(pred[discard:], reference, dtype=np.float64)
            errors[i] += np.square(error).sum()
        elements += reference.size
    if not np.isfinite(errors).all():
        raise ValueError(f"Nonfinite reconstruction for {sample.clip}")
    return errors, elements


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=project_root())
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--checkpoint", type=Path, help="trained proposer last.pt; defaults to the original pilot run")
    a = p.parse_args()
    manifest = a.root / "data/ravdess_pilot_6/manifest.csv"
    weights = a.root / "weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth"
    checkpoint = a.checkpoint or a.root / "runs/relief_ravdess_pilot_6/last.pt"
    rows, stamp = selected_data(SimpleNamespace(manifest=manifest, add_manifest=[], dataset=None))
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = ck["meta"]
    settings = meta["settings"]
    if (meta["stage"] != "proposal" or meta["manifest_sha256"] != stamp
            or settings["base_sha256"] != digest(weights) or settings["train_rounds"] != 1
            or settings["crossfit_sha256"] is not None or settings["reader_sha256"] is not None):
        raise ValueError("Expected the one-round pilot checkpoint and its original manifest and backbone")
    dev = [s for s in rows if s.split == "dev"]
    if len(dev) != 2 or any((s.subject, s.dataset, s.protocol) !=
                             ("Actor_03", "ravdess-speech", "blockmean4") for s in dev):
        raise ValueError("Expected the two Actor_03 development clips from the pilot")
    groups = {tuple(group) for group in meta["groups"]}
    for sample in dev:
        check_holdout(sample, groups)
    base = load_basicvsr(weights, device=a.device, backend=meta["basicvsr_backend"])
    proposer = Proposer().eval().to(a.device)
    proposer.load_state_dict(ck["model"], strict=True)
    print(f"Evaluating epoch {ck['epoch']} from {checkpoint.resolve()}", file=sys.stderr)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["clip", "frames", "base_db", "projected_base_db", "one_step_db", "delta_vs_projected_db"])
    total = np.zeros(3, dtype=np.float64)
    count = 0

    def report(label, frames, errors, elements):
        raw, projected, candidate = (psnr(mse) for mse in errors / elements)
        writer.writerow([label, frames, *(f"{x:.5f}" for x in (raw, projected, candidate, candidate - projected))])

    for sample in dev:
        errors, elements = score_clip(sample, base, proposer, meta["temporal_window"], a.device)
        report(sample.clip, sample.length, errors, elements)
        total += errors
        count += elements
    report("ALL_POOLED_RGB", sum(s.length for s in dev), total, count)


if __name__ == "__main__":
    main()
