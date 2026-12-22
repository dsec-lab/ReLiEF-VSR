"""Load the bundled BasicSR v1.4.2 runtime with its native module registry."""
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
from types import ModuleType


CHECKOUT = Path(__file__).resolve().parents[1] / 'third_party' / 'BasicSR'
COMMIT = '651835a1b9d38dbbdaf45750f56906be2364f01a'


def load_upstream():
    package = CHECKOUT / 'basicsr' / '__init__.py'
    if not package.is_file() or (CHECKOUT / 'VERSION').read_text().strip() != '1.4.2':
        raise RuntimeError(f'Expected the bundled BasicSR v1.4.2 source tree at {CHECKOUT}')
    loaded = sys.modules.get('basicsr')
    if loaded is not None:
        if Path(loaded.__file__).resolve() != package:
            raise RuntimeError(f'A different BasicSR is already imported from {loaded.__file__}. '
                               'Start the command in a new Python process.')
        return loaded
    sys.path.insert(0, str(CHECKOUT))
    try:
        # The git checkout stores VERSION. setup.py normally creates this module at install time.
        if not (package.parent / 'version.py').exists():
            version = ModuleType('basicsr.version')
            version.__version__ = '1.4.2'
            version.version_info = (1, 4, 2)
            version.__gitsha__ = COMMIT[:7]
            sys.modules[version.__name__] = version
        # Upstream imports a single grayscale conversion from torchvision's former tensor path.
        name = 'torchvision.transforms.functional_tensor'
        if name not in sys.modules and find_spec(name) is None:
            from torchvision.transforms.functional import rgb_to_grayscale
            legacy = ModuleType(name)
            legacy.rgb_to_grayscale = rgb_to_grayscale
            sys.modules[name] = legacy
        module = import_module('basicsr')
    except (ImportError, OSError, ValueError) as exc:
        raise RuntimeError(f'Could not load bundled BasicSR ({exc}). Install the matching '
                           'PyTorch/torchvision pair and basicsr_integration/requirements.txt '
                           'in this Python environment. Then restart the command.') from exc
    if Path(module.__file__).resolve() != package:
        raise RuntimeError(f'BasicSR loaded from an unexpected location: {module.__file__}')
    return module
