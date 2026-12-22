"""Label-free restoration supervision for three-round PhaseProposer training."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def perceptual_input(clip):
    # First, centre and last frame at a common bounded resolution for the
    # perceptual term. Pixel/temporal losses still see the entire native window.
    indices = sorted({0, len(clip)//2, len(clip)-1})
    x = clip[indices]
    if max(x.shape[-2:]) > 160:
        scale = 160 / max(x.shape[-2:])
        shape = tuple(max(1, round(dim*scale)) for dim in x.shape[-2:])
        x = F.interpolate(x, shape, mode='bilinear', align_corners=False, antialias=True)
    return 2*x - 1


def pretrained_lpips(device):
    import lpips
    return lpips.LPIPS(net='squeeze', version='0.1', pretrained=True,
                       pnet_rand=False, eval_mode=True, verbose=False).to(device).eval().requires_grad_(False)


class WindowLoss:
    """Freeze the target embeddings once. Frozen encoders remain differentiable w.r.t. SR."""
    weights = dict(pixel=1., temporal=.25, lpips=.02, au_feature=.02, au_delta=.05)

    def __init__(self, target, reader, metric):
        self.reader, self.metric = reader, metric
        with torch.no_grad():
            self.reference = target.detach()
            self.ref_temporal = target.diff(dim=0).detach()
            self.ref_lpips = perceptual_input(target).detach()
            self.ref_features = reader.features(target).detach()
            self.ref_delta = reader.head(self.ref_features).sigmoid().diff(dim=0).detach()

    def _semantic(self, image):
        # Normalized embeddings make the coefficient independent of the raw
        # magnitude of pretrained ResNet activations.
        feat = self.reader.features(image)
        au_delta = self.reader.head(feat).sigmoid().diff(dim=0)
        w = self.weights
        return (w['au_feature']*(1-F.cosine_similarity(feat,self.ref_features,dim=1)).mean()
                + w['au_delta']*F.l1_loss(au_delta,self.ref_delta)
                + w['lpips']*self.metric(perceptual_input(image), self.ref_lpips).mean())

    def __call__(self, pred, target):
        # Recompute frozen encoders for backward rather than keeping their
        # activations alive for every candidate and round on a 24-GiB card.
        semantic = (checkpoint(self._semantic, pred, use_reentrant=False, preserve_rng_state=False)
                    if pred.requires_grad else self._semantic(pred))
        return (F.l1_loss(pred,self.reference)
                + self.weights['temporal']*F.l1_loss(pred.diff(dim=0),self.ref_temporal)
                + semantic)
