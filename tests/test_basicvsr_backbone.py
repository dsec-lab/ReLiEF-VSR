import tempfile
import unittest
from pathlib import Path

import torch

from relief.core.basicvsr_backbone import build_basicvsr, load_basicvsr, load_basicvsr_checkpoint


class BasicVSRBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_train_save_and_restore_predicts_identically(self):
        model = build_basicvsr(4, 1)
        x = torch.rand(1, 2, 3, 33, 35)
        target = torch.nn.functional.interpolate(x.flatten(0, 1), scale_factor=4,
                                                  mode="nearest").unsqueeze(0)
        predicted = model(x)
        self.assertEqual(predicted.shape, (1, 2, 3, 132, 140))
        opt = torch.optim.SGD(model.parameters(), lr=0.002)
        (predicted - target).square().mean().backward()
        for layer in [model.conv_last, model.backward_trunk.main[0], model.spynet.basic_module[0].basic_module[0]]:
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0.)
        opt.step()
        with torch.no_grad():
            expected = model(x)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pth"
            torch.save({"params": model.state_dict()}, path)
            loaded = load_basicvsr(path)
            self.assertFalse(loaded.training)
            with torch.no_grad():
                torch.testing.assert_close(loaded(x), expected, rtol=0, atol=0)

    def test_ema_choice_ddp_and_strict_rejection(self):
        model = build_basicvsr(4, 1)
        state = model.state_dict()
        raw = {k: v.clone() for k, v in state.items()}
        raw["conv_last.bias"].fill_(-1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.pth"
            torch.save({"params": raw, "params_ema": {"module."+k:v for k,v in state.items()}}, path)
            other = build_basicvsr(4, 1)
            self.assertEqual(load_basicvsr_checkpoint(other,path), "params_ema")
            torch.testing.assert_close(other.conv_last.bias, model.conv_last.bias)
            load_basicvsr_checkpoint(other,path,state_key="params")
            self.assertTrue(torch.all(other.conv_last.bias == -1))
            state.pop("spynet.basic_module.0.basic_module.0.weight")
            torch.save({"model": state}, path)
            with self.assertRaisesRegex(ValueError,"spynet"):
                load_basicvsr_checkpoint(other, path)
            self.assertTrue(torch.all(other.conv_last.bias == -1))
            with self.assertRaises(FileNotFoundError):
                load_basicvsr(Path(temp) / "absent")

    def test_reject_invalid_time_or_pyramid(self):
        model = build_basicvsr(4, 1)
        with self.assertRaisesRegex(ValueError, "two frames"):
            model(torch.rand(1,1,3,64,64))
        with self.assertRaisesRegex(ValueError,"32"):
            model(torch.rand(1,2,3,32,48))


if __name__ == "__main__":
    unittest.main()
