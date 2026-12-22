"""Single-scale RGB SSIM with 11x11 Gaussian windows and valid centers."""
import cv2
import numpy as np


def local_mean(x):
    return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]


def local_moments(x):
    mean = local_mean(x)
    return mean, local_mean(x*x) - mean*mean


def compare_hwc(pred, ref, ref_moments, peak):
    """HWC float64 inputs. Reference moments can be shared across methods on the same frame."""
    mean, var = local_moments(pred)
    ref_mean, ref_var = ref_moments
    covariance = local_mean(pred*ref) - mean*ref_mean
    c1, c2 = (0.01*peak)**2, (0.03*peak)**2
    luminance = (2*mean*ref_mean + c1) / (mean*mean + ref_mean*ref_mean + c1)
    structure = (2*covariance + c2) / (var + ref_var + c2)
    return float(np.mean(luminance * structure))


def ssim_rgb(pred, ref):
    """CHW float images in [0,1], averaged over channels and valid window centers."""
    if pred.shape != ref.shape or ref.ndim != 3 or ref.shape[0] != 3 or min(ref.shape[1:]) < 11:
        raise ValueError(f'incompatible RGB SSIM frame shapes: {pred.shape}, {ref.shape}')
    x = pred.transpose(1, 2, 0).astype(np.float64)
    y = ref.transpose(1, 2, 0).astype(np.float64)
    return compare_hwc(x, y, local_moments(y), 1.)
