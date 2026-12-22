"""CPU integration checks using disposable synthetic clips only."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from relief.data.clips import AUS, labels, manifest
from relief.core.models import ActionReader, Proposer
from relief.data.prepare_clip import prepare
from relief.training.train import train


class TrainingChecks(unittest.TestCase):
    def test_preparation_uses_source_frame_ids_and_preserves_intensity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for index, intensity in [(42, 153), (41, 102)]:
                image = np.full((512, 512, 3), intensity, dtype=np.uint8)
                Image.fromarray(image).save(root / f"{index:08}.png")
            (root / "S_au12.txt").write_text("42,2\n40,0\n41,4\n")
            clip = root / "clip"
            prepare(root, root, "S", 41, clip, length=2)
            metadata = json.loads((clip / "frames.json").read_text())
            self.assertEqual(metadata["frame_ids"], [41, 42])
            self.assertEqual(metadata["au_order"], list(AUS))
            normalized = labels(clip / "au.npy", 2)
            np.testing.assert_allclose(normalized[:, AUS.index(12)], [.8, .4])
            self.assertTrue(np.isnan(normalized[:, AUS.index(1)]).all())
            lr = np.load(clip / "lr.npy")
            self.assertEqual(lr.shape, (2, 3, 128, 128))
            np.testing.assert_allclose(lr[:, 0, 0, 0], [.4, .6], atol=1e-6)

    def test_subject_leakage_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.csv"
            path.write_text("subject,clip,split,lr\ns1,a,train,a.npy\ns1,b,test,b.npy\n")
            with self.assertRaisesRegex(ValueError, "leakage"):
                manifest(path)

    def test_train_readers_crossfit_and_proposal(self):
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(17)
            manifest_file = root / "manifest.csv"
            subjects = ["s0", "s1", "s2"]
            with manifest_file.open("w", newline="") as stream:
                fields = ["subject", "clip", "split", "lr", "hr", "x0", "au", "reference_window"]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for subject in subjects:
                    directory = root / subject
                    directory.mkdir()
                    hr = rng.uniform(0, 1, (2, 3, 16, 16)).astype(np.float32)
                    lr = hr.reshape(2, 3, 4, 4, 4, 4).mean(axis=(3, 5))
                    x0 = lr.repeat(4, axis=2).repeat(4, axis=3)
                    au = rng.integers(0, 6, (2, 8)).astype(np.float32)
                    au[:, AUS.index(12)] = [4, 2]
                    row = dict(subject=subject, clip="a", split="train", reference_window="1")
                    for key, tensor in dict(lr=lr, hr=hr, x0=x0, au=au).items():
                        row[key] = f"{subject}/{key}.npy"
                        np.save(root / row[key], tensor)
                    writer.writerow(row)
                # The training workflow must never open a held-out subject's files.
                writer.writerow(dict(subject="outside", clip="b", split="calibration", lr="absent.npy"))

            boxes = root / "boxes"
            for stage in ("lr-au", "hr-au", "crossfit", "proposal"):
                out = boxes if stage == "crossfit" else root / (stage + ".pt")
                train(SimpleNamespace(manifest=manifest_file, stage=stage, out=out, seed=17,
                                      epochs=1, rate=1e-4, alpha=.1, folds=3, boxes=boxes,
                                      feature_weight=0., change_weight=1., imagenet=False, device="cpu"))
                if stage == "crossfit":
                    audit = json.loads((out / "crossfit.json").read_text())
                    self.assertEqual(audit["subjects"], subjects)
                    targets = []
                    for group in audit["groups"]:
                        combined = group["fit"] + group["width"] + group["target"]
                        self.assertCountEqual(combined, subjects)
                        targets.extend(group["target"])
                    self.assertCountEqual(targets, subjects)
                    for subject in subjects:
                        box = np.load(boxes / subject / "a.npy")
                        self.assertEqual(box.shape, (2, 2, 8))
                        self.assertTrue(np.all((0 <= box[0]) & (box[0] <= box[1]) & (box[1] <= 1)))
                else:
                    state = torch.load(out, map_location="cpu", weights_only=True)
                    self.assertEqual(state["meta"]["subjects"], subjects)
                    model = Proposer() if stage == "proposal" else ActionReader(stage == "lr-au")
                    model.load_state_dict(state["model"])
                    self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
