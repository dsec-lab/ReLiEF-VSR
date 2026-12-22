"""Run BasicSR's native YAML train/test pipeline with the ReLiEF dataset registered."""
from pathlib import Path
import sys

from .runtime import load_upstream


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('train', 'test'):
        raise SystemExit('Usage: python -m basicsr_integration.native {train|test} -opt FILE.yml [BasicSR options]')
    command = sys.argv.pop(1)
    load_upstream()
    from basicsr.utils.registry import DATASET_REGISTRY, MODEL_REGISTRY
    from .dataset import ReLiEFPairedVideoDataset
    from .model import ReLiEFManifestVideoModel
    DATASET_REGISTRY.register(ReLiEFPairedVideoDataset)
    MODEL_REGISTRY.register(ReLiEFManifestVideoModel)
    if command == 'train':
        from basicsr.train import train_pipeline as pipeline
    else:
        from basicsr.test import test_pipeline as pipeline
    # Keep results and tensorboard logs under the working directory, outside the source tree.
    pipeline(str(Path.cwd()))


if __name__ == '__main__':
    main()
