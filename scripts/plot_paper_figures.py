#!/usr/bin/env python3
"""Render the DISFA montage and the H=16 continuation study from recorded inputs.

Run from the manuscript directory (Python 3.9+, matplotlib>=3.6, numpy, Pillow>=9.1):
  python scripts/plot_paper_figures.py --qualitative qualitative.json \
      --continuation continuation.csv --output-dir figures
Either input can also be rendered separately. Output: qualitative_disfa.pdf
and/or continuation.pdf. Source images stay raster; labels, curves, and ROI
outlines are vector objects. Run only on imagery approved for publication.

Qualitative JSON (all file paths relative to this JSON):
  clip_id, frame, release_frame, brow, mouth, images, au12_csv
  frame and release_frame are integer source-frame IDs; release_frame is the
  independently annotated release onset. Each ROI is [left,top,right,bottom]
  in fractional edge coordinates on the shared aligned crop, origin top-left.
  images maps each of LR, BasicVSR, DicFace, KEEP, ReLiEF-VSR, HR GT to a
  file for the indicated source frame. All restorations have the HR geometry.
  LR is either aligned HR size or native x4 LR (shown by nearest enlargement).
  au12_csv header:
    clip_id,frame,time_ms,LR,BasicVSR,DicFace,KEEP,ReLiEF-VSR,HR GT
  Supply actual frame timestamps in milliseconds and 0--5 AU12 intensities
  for the same face track. Use one frozen scoring procedure for the five input
  conditions and independent human coding for HR GT. Empty AU cells mark
  missing measurements and break the line. Each trace needs two measurements.

Continuation CSV header (one preselected DISFA window and checkpoint):
  clip_id,initializer_id,schedule,round,stop_k,pixel_cap,action_cap,psnr_db,block_rms,half_contrast
  Each schedule (geometric, uniform, uncapped) has one row per actual state
  m=0,...,16; initializer_id identifies the same projected tensor, e.g. its
  hash. psnr_db is clip RGB PSNR with a common HR reference and pixel range.
  stop_k is the first genuine geometric tail stop (0 <= K < 16); enter K on
  geometric rows. pixel_cap and action_cap on rows m>=1 are the allowances
  for m-1 -> m; use empty or zero at initialization and leave uncapped
  rows empty. The study uses S=E=0.1 and eta=0.75, so each equal-total
  uniform allowance is 0.1*(1-eta**16)/16 per round. For geometric rows m>=K, supply block_rms
  = max_b RMS((X^m-X^K)_b) and half_contrast = max_b |c_b(X^m)-c_b(X^K)|,
  for the same fixed roster of per-frame, per-channel 4x4 blocks, normalized
  intensities [0,1] and two equal left/right halves. Omit both fields before K
  and on the other arms. The script uses the recorded values, including bound
  violations. K must satisfy the geometric pixel-tail test (tau_X=0.01).
  The source log supplies the joint stop, including the action-loss criterion;
  these columns alone cannot recompute the action-loss bound or verify that
  K was the first joint stop. A held state can recur if the continuation log
  explicitly records it. The script never pads a truncated run.
"""

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

METHODS = ("LR", "BasicVSR", "DicFace", "KEEP", "ReLiEF-VSR", "HR GT")
ARMS = ("geometric", "uniform", "uncapped")
HORIZON, S, ETA, TAU_X = 16, 0.1, 0.75, 0.01
BROW, MOUTH = "#ad4843", "#37769d"
COLORS = ("#797979", "#558696", "#a56a38", "#88799d", "#25695e", "#202020")
STYLES = (":", "--", "-.", (0, (5, 2, 1, 2)), "-", "-")
FIG_WIDTH = 7.1


def read_table(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not set(fields) <= set(names):
            raise ValueError(f"{path}: expected unique fields including {', '.join(fields)}")
        rows = list(reader)
        if not rows or any(None in row or None in row.values() for row in rows):
            raise ValueError(f"{path}: empty table or a row with missing/extra columns")
    return rows


def number(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}: expected a finite number, got {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{label}: nonfinite value {value!r}")
    return result


def integer(value, label):
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    raise ValueError(f"{label}: expected an integer frame or round index")


def style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif",
                                              "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9,
        "axes.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "axes.axisbelow": True, "grid.color": "#d4d4d4",
        "grid.linestyle": "--", "grid.linewidth": 0.45, "legend.frameon": False,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "pdf.fonttype": 42, "savefig.facecolor": "white", "savefig.dpi": 300,
    })


def pixel_box(coords, size, name):
    if not isinstance(coords, list) or len(coords) != 4:
        raise ValueError(f"{name}: expected four normalized ROI edges")
    left, top, right, bottom = (number(v, name) for v in coords)
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError(f"{name}: ROI must lie inside the aligned frame")
    width, height = size
    box = (round(left*width), round(top*height), round(right*width), round(bottom*height))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"{name}: ROI contains no pixels")
    return box


def qualitative(path):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle
    from PIL import Image

    data = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"clip_id", "frame", "release_frame", "brow", "mouth", "images", "au12_csv"}
    if not isinstance(data, dict) or not required <= data.keys():
        raise ValueError(f"{path}: missing qualitative fields; see --help")
    if not isinstance(data["images"], dict) or set(data["images"]) != set(METHODS):
        raise ValueError(f"{path}: specify an aligned image for every method")
    images = {}
    for method in METHODS:
        with Image.open(path.parent / data["images"][method]) as image:
            images[method] = image.convert("RGB")
    width, height = images["HR GT"].size
    for method, image in images.items():
        if method == "LR" and (4*image.width, 4*image.height) == (width, height):
            images[method] = image.resize((width, height), Image.Resampling.NEAREST)
        elif image.size != (width, height):
            raise ValueError(f"{method}: expected shared aligned {(width,height)} geometry")
    boxes = [pixel_box(data[name], (width, height), name) for name in ("brow", "mouth")]
    rows = read_table(path.parent / data["au12_csv"], ("clip_id", "frame", "time_ms", *METHODS))
    clip = data["clip_id"]
    if not isinstance(clip, str) or not clip.strip() or any(r["clip_id"] != clip for r in rows):
        raise ValueError("AU12 traces and images must identify one common clip")
    rows.sort(key=lambda r: integer(r["frame"], "frame"))
    frames = [integer(r["frame"], "frame") for r in rows]
    times = [number(r["time_ms"], "time_ms") for r in rows]
    if len(set(frames)) != len(rows) or any(b <= a for a,b in zip(times, times[1:])):
        raise ValueError("duplicate frame or non-increasing AU12 timestamp")
    selected, onset = (integer(data[k], k) for k in ("frame", "release_frame"))
    if selected not in frames or onset not in frames:
        raise ValueError("displayed frame and coded release onset must both occur in the AU12 trace")
    series = {}
    for method in METHODS:
        values = [number(r[method], method) if r[method].strip() else np.nan for r in rows]
        if sum(np.isfinite(values)) < 2 or any(v<0 or v>5 for v in values):
            raise ValueError(f"{method}: need at least two observed AU12 values on 0--5 scale")
        series[method] = values
    if not math.isfinite(series["HR GT"][frames.index(onset)]):
        raise ValueError("independent HR action coding is missing at the supplied release onset")

    fig = plt.figure(figsize=(FIG_WIDTH, 4.25), layout="constrained")
    gs = fig.add_gridspec(4, len(METHODS), height_ratios=[1.55, 0.57, 0.57, 1.54],
                          hspace=0.03, wspace=0.03)
    for col, method in enumerate(METHODS):
        photo = images[method]
        ax = fig.add_subplot(gs[0,col])
        ax.imshow(photo, interpolation="nearest")
        ax.set_title(method, fontweight="bold" if method=="ReLiEF-VSR" else "normal", pad=3)
        ax.set_axis_off()
        for row, (box, color) in enumerate(zip(boxes, (BROW,MOUTH)), 1):
            x,y,right,bottom = box
            ax.add_patch(Rectangle((x-0.5,y-0.5),right-x,bottom-y,fill=False,
                                   edgecolor=color, linewidth=1.05))
            zoom = fig.add_subplot(gs[row,col])
            zoom.imshow(photo.crop(box), interpolation="nearest")
            zoom.set_xticks([])
            zoom.set_yticks([])
            for spine in zoom.spines.values():
                spine.set_visible(True)
                spine.set_color(color)
                spine.set_linewidth(0.85)
    ax = fig.add_subplot(gs[3,:])
    for method, color, ls in zip(METHODS, COLORS, STYLES):
        ax.plot(times, series[method], label=method, color=color, linestyle=ls,
                linewidth=1.55 if method=="ReLiEF-VSR" else 1.1,
                drawstyle="steps-post" if method=="HR GT" else "default")
    selected_t, onset_t = times[frames.index(selected)], times[frames.index(onset)]
    ax.axvline(onset_t, color="#333333", linewidth=.8, linestyle=":",
               label="Coded onset + crop" if selected==onset else "Coded onset")
    if onset!=selected:
        ax.plot(selected_t, 1., marker="v", markersize=4.5, color="#505050", clip_on=False,
                transform=ax.get_xaxis_transform(), label="Displayed frame")
    ax.set(xlabel="Time in clip (ms)", ylabel="AU12 intensity", ylim=(-.12,5.12))
    ax.set_yticks(range(6))
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.42), ncol=4,
              columnspacing=1.7, borderaxespad=0)
    return fig


def continuation(path):
    import matplotlib.pyplot as plt
    import numpy as np

    fields = ("clip_id", "initializer_id", "schedule", "round", "stop_k",
              "pixel_cap", "action_cap", "psnr_db", "block_rms", "half_contrast")
    rows = read_table(path, fields)
    for field in ("clip_id", "initializer_id"):
        if len({r[field] for r in rows}) != 1 or not rows[0][field].strip():
            raise ValueError(f"all arms must share one {field}")
    by_arm = {name:{} for name in ARMS}
    for row in rows:
        arm = row["schedule"]
        m = integer(row["round"], "round")
        if arm not in by_arm or m in by_arm[arm]:
            raise ValueError(f"unrecognized schedule or duplicate round: {arm}/{m}")
        by_arm[arm][m] = row
    rounds = range(HORIZON+1)
    psnr = {}
    for arm, states in by_arm.items():
        if set(states)!=set(rounds):
            raise ValueError(f"{arm}: expected each measured round 0--{HORIZON} exactly once")
        psnr[arm] = [number(states[m]["psnr_db"], "psnr_db") for m in rounds]
        for m in rounds:
            target = 0 if m == 0 else S * (1 - ETA) * ETA**(m - 1)
            if m and arm == "uniform":
                target = S * (1 - ETA**HORIZON) / HORIZON
            for field in ("pixel_cap", "action_cap"):  # S = E in this protocol.
                raw = states[m][field].strip()
                if not raw and (not m or arm == "uncapped"):
                    continue
                if arm == "uncapped":
                    raise ValueError(f"uncapped rows must have an empty {field}")
                cap = number(raw, field)
                if not math.isclose(cap, target, abs_tol=1e-8, rel_tol=1e-6):
                    raise ValueError(f"{arm}/{m}: {field} is inconsistent with the study schedule")
    if any(abs(psnr[arm][0]-psnr["geometric"][0])>1e-6 for arm in ARMS):
        raise ValueError("PSNR at the common initializer differs between arms")
    geom = by_arm["geometric"]
    stops = {integer(r["stop_k"], "stop_k") for r in geom.values()}
    if len(stops)!=1 or not (0<=min(stops)<HORIZON):
        raise ValueError("left panel requires a measured geometric tail stop K < H")
    k = min(stops)
    tail = S * (ETA**k - ETA**HORIZON)
    if tail > TAU_X + 1e-8:
        raise ValueError(f"K={k}: pixel tail {tail:.8g} exceeds tau_X={TAU_X:g}")
    measures = {}
    for field in ("block_rms","half_contrast"):
        for arm, states in by_arm.items():
            if any(r[field].strip() for m,r in states.items() if arm!="geometric" or m<k):
                raise ValueError(f"unexpected {field} outside the geometric post-stop trajectory")
        values = [number(geom[m][field], field) for m in range(k,HORIZON+1)]
        if abs(values[0])>1e-8 or any(v<0 for v in values):
            raise ValueError(f"{field} must be nonnegative, measured from X^K, and zero at K")
        measures[field] = values

    fig, (left,right) = plt.subplots(1,2,figsize=(FIG_WIDTH,2.68), layout="constrained")
    ms = np.arange(k,HORIZON+1)
    for field, label, color, marker, upper, bound_label in (
        ("block_rms","Block RMS",COLORS[4],"o",tail,r"$P_{K,H}$"),
        ("half_contrast","Half-block contrast",COLORS[2],"s",2*tail,r"$2P_{K,H}$")
    ):
        left.plot(ms, measures[field], color=color, marker=marker, markersize=2.6, label=label)
        left.hlines(upper, k, HORIZON, color=color, linestyle="--", linewidth=1., label=bound_label)
    left.axvline(k, color="#444444", linestyle=":", linewidth=.9)
    side = "right" if k > 0 else "left"
    left.annotate(f"K={k}", (k, 1), xycoords=("data", "axes fraction"),
                  xytext=(-3 if k > 0 else 3, -3), textcoords="offset points",
                  ha=side, va="top", fontsize=7,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.35})
    left.set(ylabel=r"Absolute change from $X^K$",title="(a) Continuation past the stop")
    left.set_ylim(bottom=0)
    for arm, label, color, ls, marker in zip(ARMS,("Geometric","Equal-total uniform","Uncapped"),
                                            (COLORS[4],COLORS[2],COLORS[3]),("-","--","-."),("o","s","^")):
        right.plot(rounds, psnr[arm], label=label, color=color, linestyle=ls, marker=marker,
                   markersize=2.7, linewidth=1.1)
    right.set(ylabel="RGB PSNR (dB)",title="(b) Allocation across rounds")
    for axis in (left,right):
        axis.set(xlabel="Refinement round",xlim=(-.3,HORIZON+.3),xticks=range(0,HORIZON+1,4))
        axis.grid(axis="both")
        axis.legend(loc="upper center", bbox_to_anchor=(.5,-.28),
                    ncol=2, columnspacing=.9, borderaxespad=0)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qualitative", type=Path, metavar="JSON")
    parser.add_argument("--continuation", type=Path, metavar="CSV")
    parser.add_argument("--output-dir", "--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if args.qualitative is None and args.continuation is None:
        parser.error("provide --qualitative, --continuation, or both")
    try:
        style()
        import matplotlib.pyplot as plt
        args.output_dir.mkdir(parents=True,exist_ok=True)
        jobs = ((args.qualitative, qualitative, "qualitative_disfa.pdf"),
                (args.continuation, continuation, "continuation.pdf"))
        with tempfile.TemporaryDirectory(dir=args.output_dir) as staging:
            completed = []
            for source, draw, name in jobs:
                if source is None:
                    continue
                fig = draw(source)
                try:
                    fig.savefig(Path(staging)/name)
                finally:
                    plt.close(fig)
                completed.append(name)
            for name in completed:
                dest = args.output_dir/name
                (Path(staging)/name).replace(dest)
                print(dest)
    except ImportError as error:
        parser.exit(2, f"{parser.prog}: rendering requires matplotlib, numpy and Pillow ({error})\n")
    except (ValueError, TypeError, OSError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
