"""BasicSR v1.4.2 BasicVSR with strict checkpoint ingestion for ReLiEF-VSR."""
from collections.abc import Mapping
from pathlib import Path
import re

import torch

from basicsr_integration.runtime import load_upstream
from third_party.basicsr_v142.basicvsr_arch import BasicVSR as _UpstreamBasicVSR


def _check_input(x):
    if x.ndim != 5 or x.shape[0] < 1 or x.shape[1] < 2 or x.shape[2] != 3:
        raise ValueError("BasicVSR expects B,T,3,H,W RGB clips with at least two frames")
    if min(x.shape[-2:]) <= 32:
        raise ValueError("each LR side must exceed 32 pixels for the six-level SPyNet pyramid")
    if not torch.is_floating_point(x):
        raise ValueError("BasicVSR expects floating RGB on the [0,1] input scale")


class BasicVSR(_UpstreamBasicVSR):
    """Video clips are B,T,3,H,W. Return unclipped floating-point x4 RGB predictions."""
    def forward(self, x):
        _check_input(x)
        return super().forward(x)


def _validate_upstream_input(module, args):
    _check_input(args[0])


def build_basicvsr(num_feat=64, num_block=15, spynet_path=None, *, backend='compact'):
    """Initialize a training model; a full loaded checkpoint already includes its flow estimator."""
    if num_feat < 1 or num_block < 1:
        raise ValueError("num_feat and num_block must be positive")
    options = dict(num_feat=num_feat, num_block=num_block, spynet_path=spynet_path)
    if backend == 'upstream':
        load_upstream()
        from basicsr.archs import build_network
        model = build_network(dict(type='BasicVSR', **options))
        model.register_forward_pre_hook(_validate_upstream_input)
        return model
    if backend != 'compact':
        raise ValueError(f'unknown BasicVSR backend: {backend}')
    return BasicVSR(**options)


def _read_state(path, state_key):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("expected a nonempty BasicSR checkpoint dictionary")
    if state_key is None:
        for key in ("params_ema", "params", "state_dict", "model"):
            if key in payload:
                state_key = key
                break
    if state_key is None:
        state, label = payload, "raw"
    else:
        if state_key not in payload:
            raise ValueError(f"requested checkpoint entry {state_key!r} is absent")
        state, label = payload[state_key], state_key
    if not isinstance(state, Mapping) or not state or not all(
            isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError(f"{label!r} does not contain a tensor state dictionary")
    if all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state, label


def _strict_load(model, state):
    # Validate before copying. A failed strict torch load can already have
    # overwritten matching parameters on an existing live model.
    expected = model.state_dict()
    missing = sorted(expected.keys() - state.keys())
    extra = sorted(state.keys() - expected.keys())
    wrong_size = [k for k in expected.keys() & state.keys() if state[k].shape != expected[k].shape]
    if missing or extra or wrong_size:
        raise ValueError(f"incompatible BasicVSR weights; missing={missing[:6]}, "
                         f"unexpected={extra[:6]}, wrong shape={sorted(wrong_size)[:6]}")
    model.load_state_dict(state, strict=True)


def load_basicvsr_checkpoint(model, path, *, state_key=None):
    """Load all BasicVSR tensors, including SPyNet. Return the selected container key."""
    state, label = _read_state(path, state_key)
    _strict_load(model, state)
    return label


def load_basicvsr(path, *, num_feat=None, num_block=None, state_key=None, device="cpu", backend='compact'):
    """Construct a strictly checked model in evaluation mode on the requested device."""
    state, _ = _read_state(path, state_key)
    if num_feat is None:
        first = state.get("backward_trunk.main.0.weight")
        if first is None or first.ndim != 4:
            raise ValueError("checkpoint lacks the BasicSR BasicVSR backward trunk")
        num_feat = first.shape[0]
    if num_block is None:
        pattern = re.compile(r"backward_trunk\.main\.2\.(\d+)\.conv1\.weight")
        blocks = [int(match.group(1)) for key in state for match in [pattern.fullmatch(key)] if match]
        if not blocks:
            raise ValueError("no BasicVSR residual blocks found")
        num_block = max(blocks) + 1
    model = build_basicvsr(num_feat, num_block, backend=backend)
    _strict_load(model, state)
    return model.to(device).eval()
