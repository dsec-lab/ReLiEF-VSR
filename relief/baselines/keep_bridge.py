"""Run upstream KEEP on a prealigned LR face track for the controlled 4x study.

Input is the original floating RGB observation (T, 3, 128, 128) in [0, 1].
Only KEEP's private PNG inputs are rounded to 8 bits. It resizes aligned crops
to 512 x 512 internally and returns 8-bit RGB frames. This adapter saves those
frames in the original sequence order as floating (T, 3, 512, 512) in [0, 1].
For projection, continue to use the original LR array and its source frame IDs.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image


def restore(lr_path, output_path, keep_checkout, keep_python=sys.executable, max_length=16):
    """Publish one raw KEEP initialization without replacing a previous result."""
    lr_path = Path(lr_path)
    output_path = Path(output_path)
    checkout = Path(keep_checkout).resolve()
    script = checkout / "inference_keep.py"
    if not script.is_file():
        raise FileNotFoundError(f"Expected the upstream KEEP entry point at {script}")
    if output_path.suffix != ".npy":
        raise ValueError("Output must be an .npy file")
    if output_path.exists():
        raise FileExistsError(output_path)
    if max_length < 2:
        raise ValueError("Use at least two frames of temporal context per KEEP chunk")
    # Keep a virtualenv's interpreter path intact when the subprocess changes cwd.
    interpreter = os.fspath(keep_python)
    if os.sep in interpreter:
        interpreter = os.path.abspath(interpreter)

    lr = np.load(lr_path, allow_pickle=False, mmap_mode="r")
    if lr.ndim != 4 or lr.shape[0] < 1 or lr.shape[1:] != (3, 128, 128):
        raise ValueError("Expected prealigned RGB with shape (T, 3, 128, 128)")
    if not np.issubdtype(lr.dtype, np.floating):
        raise ValueError("Expected floating LR measurements in [0, 1]")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent.resolve()) as staging:
        staging = Path(staging)
        inputs = staging / "frames"
        inputs.mkdir()
        names = [f"{idx:08d}.png" for idx in range(len(lr))]
        for name, frame in zip(names, lr):
            if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
                raise ValueError(f"Invalid LR measurement at sequence index {name[:-4]}")
            pixels = np.rint(frame.transpose(1, 2, 0) * 255).astype(np.uint8)
            Image.fromarray(pixels).save(inputs / name)

        upstream_out = staging / "restored"
        subprocess.run([
            interpreter, str(script), "--input_path", str(inputs), "--output_path",
            str(upstream_out), "--has_aligned", "--max_length", str(max_length),
        ], cwd=checkout, check=True)

        frames = upstream_out / inputs.name / "restored_faces"
        if not frames.is_dir() or sorted(p.name for p in frames.iterdir()) != names:
            raise ValueError("KEEP output frame indices differ from the input sequence")
        cache = staging / "keep.npy"
        out = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float32,
                                        shape=(len(lr), 3, 512, 512))
        for index, name in enumerate(names):
            with Image.open(frames / name) as image:
                if image.size != (512, 512) or image.mode not in {"RGB", "L"}:
                    raise ValueError(f"Expected a 512 x 512 color or grayscale PNG at {name}")
                rgb = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
                np.divide(rgb, 255.0, out=out[index])
        out.flush()
        del out
        # Same-filesystem link publishes the completed file and fails if it exists.
        os.link(cache, output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", required=True, help="Path to the official KEEP checkout")
    parser.add_argument("--keep-python", default=sys.executable, help="Python in the KEEP environment")
    parser.add_argument("--lr", required=True, help="Floating RGB T x 3 x 128 x 128 .npy")
    parser.add_argument("--out", required=True, help="New raw KEEP output .npy")
    parser.add_argument("--max-length", type=int, default=16, help="Temporal chunk length passed to KEEP")
    args = parser.parse_args()
    restore(args.lr, args.out, args.keep, args.keep_python, args.max_length)


if __name__ == "__main__":
    main()


# Stage 3 keeps external inference in its own interpreter, offline. Both
# initializers see exactly the same ordered frames, including at window edges.
def _keep_key(low):
    from hashlib import sha256
    low = np.ascontiguousarray(low, dtype=np.float32)
    return sha256(str(low.shape).encode() + memoryview(low).cast('B').tobytes()).hexdigest()


def _native_rgb8(frames, width, height):
    data = np.rint(np.asarray(frames).clip(0, 1) * 255).astype('uint8')
    if data.shape[-2:] == (height, width):
        return data
    return np.stack([np.asarray(Image.fromarray(frame.transpose(1,2,0)).resize(
        (width, height), Image.Resampling.BICUBIC)).transpose(2,0,1) for frame in data])


def keep_cache_identity(cache):
    from relief.evaluation.experiment import digest
    return digest(Path(cache) / 'keep_model.json')


def read_keep_window(cache, low):
    from relief.evaluation.experiment import digest
    key = _keep_key(low)
    directory = Path(cache) / key[:2] / key
    frame_path = directory / 'frames.npy'
    if not frame_path.is_file():
        raise FileNotFoundError(f'{frame_path}: prepare the KEEP cache for this exact LR window')
    if digest(frame_path) != (directory / 'sha256.txt').read_text().strip():
        raise ValueError(f'corrupt cached KEEP frames: {directory}')
    frames = np.load(frame_path, mmap_mode='r', allow_pickle=False)
    if frames.dtype != np.uint8 or frames.shape != (len(low), 3, 4*low.shape[-2], 4*low.shape[-1]):
        raise ValueError('KEEP cache does not match native x4 video geometry')
    return frames.astype('float32') / 255


from functools import lru_cache


@lru_cache(maxsize=8)
def _keep_provenance(checkout, max_length, weight_mtime, script_mtime):
    from relief.evaluation.experiment import digest
    revision = subprocess.check_output(['git','-C',str(checkout),'rev-parse','HEAD'],text=True).strip()
    return dict(model='KEEP',revision=revision,entrypoint_sha256=digest(checkout/'inference_keep.py'),
                weight_sha256=digest(checkout/'weights/KEEP/KEEP-b76feb75.pth'), max_length=max_length,
                adapter='native RGB8 -> bicubic 128 -> KEEP aligned 512 -> bicubic native x4 RGB8')


def prepare_keep_window(c, start, n, cache, keep_checkout, keep_python=sys.executable, max_length=16):
    """Prepare a content-keyed x4 window; the target and AU/DFEW labels are unused."""
    from relief.study.fit import checked_metadata
    from relief.evaluation.experiment import digest
    import fcntl
    cache, checkout = Path(cache), Path(keep_checkout).resolve()
    low = c.pair(start, n)[0]
    key = _keep_key(low)
    folder = cache / key[:2] / key
    folder.parent.mkdir(parents=True,exist_ok=True)
    weight = checkout/'weights/KEEP/KEEP-b76feb75.pth'
    script = checkout/'inference_keep.py'
    # Serialize publishers; KEEP first use may also download weights into the checkout.
    with (cache/'.keep.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        def check_identity():
            identity = _keep_provenance(checkout,max_length,weight.stat().st_mtime_ns,script.stat().st_mtime_ns)
            checked_metadata(cache/'keep_model.json',identity)
        if weight.is_file():
            check_identity()
        if folder.is_dir():
            check_identity()
            read_keep_window(cache,low)
            return folder
        with tempfile.TemporaryDirectory(dir=folder.parent) as name:
            temp = Path(name)
            np.save(temp/'lr.npy', _native_rgb8(low,128,128).astype('float32')/255)
            restore(temp/'lr.npy',temp/'keep.npy',checkout,keep_python,max_length)
            check_identity()
            native = _native_rgb8(np.load(temp/'keep.npy', mmap_mode='r'),
                                  low.shape[-1]*4,low.shape[-2]*4)
            stage=temp/'output'
            stage.mkdir()
            np.save(stage/'frames.npy',native)
            (stage/'sha256.txt').write_text(digest(stage/'frames.npy')+'\n')
            stage.rename(folder)
    return folder
