"""Reference selector on a fixed x4 grid (T,C,H,W).

Network callbacks supply an AU trajectory and a residual, respectively. All
checks operate on the complete projected candidate in float64. This backend
prioritizes reproducibility on a small clip over training or GPU throughput.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np


def _array(value, name, ndim):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != ndim or min(value.shape, default=0) < 1 or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite, nonempty {ndim}-D array")
    return value


def _in_unit_interval(value, name):
    if (value < 0).any() or (value > 1).any():
        raise ValueError(f"{name} must be in [0,1]")


def _blocks(image, scale):
    t, c, height, width = image.shape
    if not isinstance(scale, (int, np.integer)) or scale < 1 or height % scale or width % scale:
        raise ValueError("HR height and width must be divisible by a positive integer scale")
    # Use views for the mean and RMS reductions. Only projection packs each cell.
    return image.reshape(t, c, height // scale, scale, width // scale, scale)


def block_mean(image, scale=4):
    return _blocks(_array(image, "image", 4), scale).mean(axis=(3, 5))


def project_blocks(image, observed, scale=4):
    """Euclidean projection to boxed pixels with the specified per-cell means."""
    image = _array(image, "image", 4)
    observed = _array(observed, "observed", 4)
    _in_unit_interval(observed, "observed")
    t, c, h, _, w, _ = blocks_shape = _blocks(image, scale).shape
    if observed.shape != (t, c, h, w):
        raise ValueError("observations do not match the HR grid")
    cells = image.reshape(blocks_shape).transpose(0, 1, 2, 4, 3, 5).reshape(-1, scale * scale)
    target = observed.reshape(-1, 1)
    projected = cells + (target - cells.mean(axis=1, keepdims=True))
    projected[target[:, 0] == 0] = 0
    projected[target[:, 0] == 1] = 1
    saturated = (projected.min(axis=1) < 0) | (projected.max(axis=1) > 1)
    if saturated.any():
        values = cells[saturated]
        goal = target[saturated]
        low = -values.max(axis=1, keepdims=True)
        high = 1 - values.min(axis=1, keepdims=True)
        for _ in range(54):
            shift = (low + high) / 2
            below = np.clip(values + shift, 0, 1).mean(axis=1, keepdims=True) < goal
            low, high = np.where(below, shift, low), np.where(below, high, shift)
        projected[saturated] = np.clip(values + (low + high) / 2, 0, 1)
    return projected.reshape(t, c, h, w, scale, scale).transpose(0, 1, 2, 4, 3, 5).reshape(image.shape)


def project_observation(image, observed, scale=4, observation_model="block_mean"):
    """Exact projection for noiseless cell averages, or range-only for other operators."""
    if observation_model == "block_mean":
        return project_blocks(image, observed, scale)
    if observation_model != "pixel_box":
        raise ValueError("unknown observation model")
    image = _array(image, "image", 4)
    observed = _array(observed, "observed", 4)
    _in_unit_interval(observed, "observed")
    t, c, h, _, w, _ = _blocks(image, scale).shape
    if observed.shape != (t, c, h, w):
        raise ValueError("observations do not match the output grid")
    return np.clip(image, 0, 1)


def _metric_times(delta, weight):
    result = delta / delta.size
    if len(delta) > 1 and weight:
        diff = np.diff(delta, axis=0)
        weighted = weight * diff / diff.size
        result[1:] += weighted
        result[:-1] -= weighted
    return result


def _action_norm(delta, weight):
    squared = np.mean(delta ** 2)
    if len(delta) > 1:
        squared += weight * np.mean(np.diff(delta, axis=0) ** 2)
    return float(np.sqrt(squared))


def worst_excess(z, z0, lower, upper, weight):
    """Worst excess squared action loss over the closed LR trajectory box."""
    md = _metric_times(z - z0, weight)
    return float(np.sum(md * (z + z0 - lower - upper) + (upper - lower) * np.abs(md)))


def box_radius(z, lower, upper, weight):
    """Exact max ||B(z-a)|| over the box via two endpoint states per AU."""
    residuals = np.stack((z - lower, z - upper), axis=-1)
    cost = residuals[0] ** 2 / z.size
    for t in range(1, len(z)):
        difference = residuals[t, :, None, :] - residuals[t - 1, :, :, None]
        transitions = weight * difference ** 2 / ((len(z) - 1) * z.shape[1])
        cost = residuals[t] ** 2 / z.size + (cost[:, :, None] + transitions).max(axis=1)
    return float(np.sqrt(cost.max(axis=1).sum()))


def _local_rule(z0, lower, upper, au):
    rise = lower[1:, au] - upper[:-1, au]
    fall = lower[:-1, au] - upper[1:, au]
    direction = (rise > 0).astype(int) - (fall > 0).astype(int)
    initial_change = direction * np.diff(z0[:, au])
    active = initial_change > 0
    floor = np.minimum(np.maximum(rise, fall), initial_change)
    return active, direction, floor


@dataclass(frozen=True)
class RefinementConfig:
    horizon: int = 16
    pixel_budget: float = 0.1
    action_budget: float = 0.1
    decay: float = 0.75
    beta: float = 0.001
    lambda_change: float = 1.0
    tau_pixel: float = 0.01
    tau_loss: float = 0.01
    au12_index: int = 5
    scales: int = 12
    dense_scales: Optional[int] = None
    scale: int = 4
    early_stop: bool = True
    use_au12: bool = True
    schedule: str = "geometric"

    def __post_init__(self):
        for name in ("horizon", "scales", "scale"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.dense_scales is not None and (not isinstance(self.dense_scales, (int, np.integer))
                                             or self.dense_scales < self.scales):
            raise ValueError("dense_scales must be an integer >= scales")
        if not 0 < self.decay < 1:
            raise ValueError("decay must be in (0,1)")
        if self.schedule not in ("geometric", "constant"):
            raise ValueError("schedule must be geometric or constant")
        for name in ("pixel_budget", "action_budget", "beta", "lambda_change", "tau_pixel", "tau_loss"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be nonnegative and finite")


@dataclass
class RefinementResult:
    frames: np.ndarray
    history: list
    stop_reason: str
    action_calls: int


def _scales(count, mode, dense_count=None):
    if mode != "dense_uniform" or count == 1:
        return 2.0 ** -np.arange(count, dtype=float)
    # Subdivide each interval in the uniform log-scale grid. Retain all original
    # scales. By default match the regional pool size; dense_count allows
    # selecting a grid on development clips at comparable measured F calls.
    size = 3 * count if dense_count is None else dense_count
    knots = np.rint(np.linspace(0, size - 1, count)).astype(int)
    exponents = np.interp(np.arange(size), knots, np.arange(count))
    return 2.0 ** -exponents


def refine(initial, observed, lower, upper, predict_actions, propose,
           mouth_mask=None, brow_mask=None, mode="regional", config=None, observation_model="block_mean",
           max_rounds=None):
    """Refine one clip; propose(X,k) and predict_actions(X) must be deterministic.

    initial is the raw HR-sized initializer. Both masks, if supplied, are
    T,1,H,W soft membership maps. Without landmarks the regional policy
    falls back to the ordinary uniform search. History includes attempted
    rounds and an optional terminal tail check; action_calls includes X0.
    """
    cfg = config or RefinementConfig()
    if max_rounds is not None and (not isinstance(max_rounds, (int, np.integer))
                                  or not 0 <= max_rounds <= cfg.horizon):
        raise ValueError("max_rounds must be between zero and the configured horizon")
    limit = cfg.horizon if max_rounds is None else max_rounds
    if mode not in ("regional", "uniform", "dense_uniform"):
        raise ValueError("unknown candidate search mode")
    def project(image):
        return project_observation(image, observed, cfg.scale, observation_model)

    current = project(initial)
    lower = _array(lower, "lower", 2)
    upper = _array(upper, "upper", 2)
    if lower.shape != upper.shape or len(lower) != len(current) or (lower > upper).any():
        raise ValueError("invalid AU interval shape or endpoints")
    _in_unit_interval(lower, "lower")
    _in_unit_interval(upper, "upper")
    if cfg.use_au12 and not 0 <= cfg.au12_index < lower.shape[1]:
        raise ValueError("AU12 index out of range")

    def read_actions(image):
        result = _array(predict_actions(image), "predicted actions", 2)
        if result.shape != lower.shape:
            raise ValueError("action predictor does not match interval dimensions")
        _in_unit_interval(result, "predicted actions")
        return result.copy()

    multipliers = [("uniform", 1.0)]
    if (mouth_mask is None) != (brow_mask is None):
        raise ValueError("provide both regional masks or neither")
    if mode == "regional" and mouth_mask is not None:
        for name, mask in (("mouth", mouth_mask), ("brow", brow_mask)):
            mask = _array(mask, name, 4)
            if mask.shape != (current.shape[0], 1, *current.shape[-2:]):
                raise ValueError("masks must have shape T,1,H,W")
            _in_unit_interval(mask, name)
            multipliers.append((name, 1 - mask / 2))
    scales = _scales(cfg.scales, mode, cfg.dense_scales)
    z = z0 = read_actions(current)
    calls = 1
    active_count = 0
    if cfg.use_au12:
        active, direction, floor = _local_rule(z0, lower, upper, cfg.au12_index)
        active_count = int(active.sum())

    history = []
    for k in range(limit):
        if cfg.schedule == "geometric":
            step = (1 - cfg.decay) * cfg.decay ** k
            remainder = cfg.decay ** k - cfg.decay ** cfg.horizon
        else:
            # Finite-horizon control: spread the geometric run's H-step total
            # evenly. A partial training rollout still belongs to that same H.
            step = (1 - cfg.decay ** cfg.horizon) / cfg.horizon
            remainder = (cfg.horizon - k) * step
        pixel_cap, action_cap = cfg.pixel_budget * step, cfg.action_budget * step
        pixel_tail, action_tail = cfg.pixel_budget * remainder, cfg.action_budget * remainder
        loss_tail = 2 * box_radius(z, lower, upper, cfg.lambda_change) * action_tail + action_tail ** 2
        log = dict(round=k, active_pairs=active_count, schedule=cfg.schedule,
                   pixel_cap=pixel_cap, action_cap=action_cap, pixel_tail=pixel_tail,
                   action_tail=action_tail, loss_tail=loss_tail,
                   selected="hold", scale=0.0, action_step=0.0, pixel_step=0.0,
                   candidate_calls=0, feasible_nonzero=False)
        if cfg.early_stop and pixel_tail <= cfg.tau_pixel and loss_tail <= cfg.tau_loss:
            log["event"] = "tail"
            history.append(log)
            return RefinementResult(current, history, "tail", calls)
        residual = _array(propose(current, k), "proposed residual", 4)
        if residual.shape != current.shape:
            raise ValueError("residual and HR clip must have the same shape")
        full = project(current + residual) if residual.any() else current
        best_distance = np.sum((current - full) ** 2)
        selected, selected_z = current, z
        for name, multiplier in multipliers:
            for i, scale in enumerate(scales):
                if name == "uniform" and i == 0:
                    candidate = full
                else:
                    change = scale * multiplier * residual
                    if not change.any():
                        continue
                    candidate = project(current + change)
                delta = candidate - current
                if not delta.any():
                    continue
                pixel_step = float(np.sqrt(np.max(np.mean(_blocks(delta, cfg.scale) ** 2, axis=(3, 5)))))
                if pixel_step > pixel_cap:
                    continue
                candidate_z = read_actions(candidate)
                calls += 1
                log["candidate_calls"] += 1
                action_step = _action_norm(candidate_z - z, cfg.lambda_change)
                if action_step > action_cap:
                    continue
                if worst_excess(candidate_z, z0, lower, upper, cfg.lambda_change) > cfg.beta:
                    continue
                if active_count and ((direction * np.diff(candidate_z[:, cfg.au12_index]))[active] < floor[active]).any():
                    continue
                log["feasible_nonzero"] = True
                distance = np.sum((candidate - full) ** 2)
                if distance < best_distance or (distance == best_distance and selected is current):
                    selected, selected_z, best_distance = candidate, candidate_z, distance
                    log.update(selected=name, scale=float(scale), action_step=action_step, pixel_step=pixel_step)
                if best_distance == 0 and selected is not current:
                    break
            if best_distance == 0 and selected is not current:
                break
        if selected is current:
            reason = "zero_preferred" if log["feasible_nonzero"] else "no_admissible_change"
            log["event"] = reason
            history.append(log)
            return RefinementResult(current, history, reason, calls)
        log["event"] = "accepted"
        history.append(log)
        current, z = selected, selected_z
    reason = "round_cap" if limit == cfg.horizon else "rollout_limit"
    return RefinementResult(current, history, reason, calls)
