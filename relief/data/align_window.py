"""Align one 16-frame DISFA window using landmarks measured only on coarse RGB views."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image


# Default 512px FFHQ template from jnjaby/KEEP, facelib/utils/face_restoration_helper.py.
TEMPLATE = np.array([[192.98138, 239.94708], [318.90277, 240.1936],
                     [256.63416, 314.01935], [201.26117, 371.41043],
                     [313.08905, 371.15118]])


class TrackError(ValueError):
    """Absent, ambiguous or invalid measured face landmarks."""


def read_window(video, video_zero_annotation_id, first):
    import cv2

    start = first - video_zero_annotation_id
    if start < 0:
        raise ValueError("Requested annotation starts before decoded frame zero")
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or abs(fps - 20) > .01:
            raise ValueError(f"Expected a 20 fps DISFA source, reported {fps}")
        # Sequential decoding avoids relying on compressed-stream keyframe seeking.
        for _ in range(start):
            if not cap.grab():
                raise ValueError("Source ends before requested start")
        images = []
        for index in range(start, start + 16):
            ok, image = cap.read()
            if not ok or image is None:
                raise ValueError(f"Missing decoded frame {index}")
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    return images, fps


def coarse_rgb(frame):
    h, w = frame.shape[:2]
    h, w = h // 4 * 4, w // 4 * 4
    unit = frame[:h, :w].transpose(2, 0, 1).astype(np.float32) / 255
    means = unit.reshape(3, h // 4, 4, w // 4, 4).mean(axis=(2, 4))
    return np.ascontiguousarray(np.rint(255 * means).astype(np.uint8).transpose(1, 2, 0))


def get_points(detector, image, frame, grid, *, allow_outside_contour=False):
    faces = detector(image)
    if faces is None or len(faces) != 1:
        raise TrackError(f"Frame {frame}: expected one face on {grid}, got {0 if faces is None else len(faces)}")
    points = np.asarray(faces[0], dtype=np.float64)
    if points.shape != (68, 2) or not np.isfinite(points).all():
        raise TrackError(f"Frame {frame}: invalid 68-point track on {grid}")
    h, w = image.shape[:2]
    outside = np.any((points < 0) | (points > [w-1, h-1]), axis=1)
    if allow_outside_contour:
        if np.any(outside[17:]):
            ids = np.flatnonzero(outside[17:]) + 17
            overflow = np.maximum(-points[ids], points[ids] - [w-1, h-1]).max()
            raise TrackError(f"Frame {frame}: expression landmarks {ids.tolist()} extend beyond {grid}"
                             f" (maximum excursion {overflow:.2f} LR pixels)")
    elif np.any(outside):
        raise TrackError(f"Frame {frame}: landmarks extend beyond {grid}")
    return points


def fit_similarity(points):
    """Least-squares rotation, positive scale and translation from five source points."""
    if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("Degenerate five-point geometry")
    x, y = points.T
    system = np.zeros((len(points), 2, 4))
    system[:, 0, :] = np.column_stack([x, -y, np.ones_like(x), np.zeros_like(x)])
    system[:, 1, :] = np.column_stack([y, x, np.zeros_like(x), np.ones_like(x)])
    a, b, tx, ty = np.linalg.lstsq(system.reshape(-1, 4), TEMPLATE.ravel(), rcond=None)[0]
    if a*a + b*b <= np.finfo(float).eps:
        raise ValueError("Degenerate scale")
    return np.array([[a, -b, tx], [b, a, ty]])


# The bounds are fixed for all subjects. Eight output pixels = two LR pixels.
CORE_GUARD = 8.
MIN_EXTENT_FRACTION = .75
MAX_CENTER_SHIFT_FRACTION = .20
CROP_CORNERS = np.array([[0, 0], [511, 0], [0, 511], [511, 511]])


def _rescue_geometry(transform, corners, track, anchors, shape):
    """Keep the fitted rotation and actual source pixels, with window-fixed geometry."""
    import cv2

    # Measured support on both sides and vertical separation exclude collapsed faces.
    eye_vector = anchors[:, 1] - anchors[:, 0]
    eye_distance = np.linalg.norm(eye_vector, axis=1)
    mouth_distance = np.linalg.norm(anchors[:, 4] - anchors[:, 3], axis=1)
    eye_to_mouth = anchors[:, 3:].mean(axis=1) - anchors[:, :2].mean(axis=1)
    cross = eye_vector[:, 0]*eye_to_mouth[:, 1] - eye_vector[:, 1]*eye_to_mouth[:, 0]
    if np.any(eye_distance < 16.) or np.any(mouth_distance < 8.) or np.any(cross < 8.*eye_distance):
        raise TrackError("Insufficient bilateral eye/mouth anchor geometry to recover window")

    h, w = shape[:2]
    max_xy = np.array([w-1, h-1], dtype=float)
    support_spills = bool(np.any(corners < -1e-6) or np.any(corners > max_xy + 1e-6))
    core = track[:, 17:]
    def output_margin(matrix):
        pts = core @ matrix[:, :2].T + matrix[:, 2]
        return float(min(np.min(pts), 511.-np.max(pts)))

    if not support_spills:
        margin = output_margin(transform)
        if margin < CORE_GUARD:
            raise TrackError(f"Recovered crop expression margin {margin:.2f} below {CORE_GUARD} output pixels")
        return transform, corners, dict(route="contour_only", source_extent_fraction=1.,
                                        center_shift_fraction=0., core_margin_out_px=margin)

    inverse = cv2.invertAffineTransform(transform)
    center = corners.mean(axis=0)
    side = np.linalg.norm(corners[1]-corners[0])
    span = np.ptp(corners, axis=0)
    max_fraction = min(1., float(np.min(max_xy/span)))
    if max_fraction < MIN_EXTENT_FRACTION - 1e-9:
        raise TrackError(f"Crop extent fraction {max_fraction:.4f} below minimum {MIN_EXTENT_FRACTION}")

    # Prefer wider context. For each extent use the closest source-contained center.
    # A slightly tighter crop can need less translation and retain an otherwise lost window.
    best_shift = float("inf")
    best_margin = float("-inf")
    for fraction in np.linspace(max_fraction, min(max_fraction, MIN_EXTENT_FRACTION), 11):
        half_span = .5*fraction*span
        new_center = np.clip(center, half_span, max_xy-half_span)
        shift = float(np.linalg.norm(new_center-center)/side)
        best_shift = min(best_shift, shift)
        if shift > MAX_CENTER_SHIFT_FRACTION + 1e-9:
            continue
        candidate = inverse.copy()
        candidate[:, :2] *= fraction
        candidate[:, 2] = new_center - candidate[:, :2] @ np.array([255.5, 255.5])
        used = cv2.invertAffineTransform(candidate)
        margin = output_margin(used)
        best_margin = max(best_margin, margin)
        if margin < CORE_GUARD:
            continue
        corners = CROP_CORNERS @ candidate[:, :2].T + candidate[:, 2]
        if np.any(corners < -1e-6) or np.any(corners > max_xy + 1e-6):
            raise TrackError("Refit crop still extends outside source support")
        return used, corners, dict(route="refit", source_extent_fraction=float(fraction),
                                   center_shift_fraction=shift, core_margin_out_px=margin)
    if best_shift > MAX_CENTER_SHIFT_FRACTION + 1e-9:
        raise TrackError(f"Minimum crop center shift {best_shift:.4f} exceeds {MAX_CENTER_SHIFT_FRACTION} of side")
    raise TrackError(f"Best recovered crop expression margin {best_margin:.2f} below {CORE_GUARD} output pixels")



def align(images, frame_ids, detector, out, metadata, *, stage2_geometry=False):
    import cv2

    if out.exists():
        raise FileExistsError(out)
    if len(images) != 16 or len(frame_ids) != 16 or np.any(np.diff(frame_ids) != 1):
        raise ValueError("Expected 16 consecutive source frames")
    shape = images[0].shape
    if len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 4:
        raise ValueError("Expected RGB source frames")
    track = []
    outside_contours = {}
    for idx, frame in zip(frame_ids, images):
        if frame.shape != shape or frame.dtype != np.uint8:
            raise ValueError("All decoded frames must be RGB8 with the same dimensions")
        coarse = coarse_rgb(frame)
        points = get_points(detector, coarse, idx, "coarse full frame",
                            allow_outside_contour=stage2_geometry)
        if stage2_geometry:
            ch, cw = coarse.shape[:2]
            contour = points[:17]
            outside = np.flatnonzero(np.any((contour < 0) | (contour > [cw-1, ch-1]), axis=1))
            if len(outside):
                outside_contours[int(idx)] = outside.tolist()
        track.append(points)
    # Index i of a 4-pixel area-average image is centered at source coordinate 4i+1.5.
    track = 4*np.stack(track) + 1.5
    anchors = np.stack([track[:, 36:42].mean(axis=1), track[:, 42:48].mean(axis=1),
                        track[:, 30], track[:, 48], track[:, 54]], axis=1)
    try:
        transform = fit_similarity(np.median(anchors, axis=0))
    except (ValueError, np.linalg.LinAlgError) as exc:
        if stage2_geometry:
            raise TrackError(f"Invalid window alignment: {exc}") from exc
        raise
    inverse = cv2.invertAffineTransform(transform)
    corners = CROP_CORNERS @ inverse[:, :2].T + inverse[:, 2]
    h, w = shape[:2]
    spills = np.any(corners < -1e-6) or np.any(corners > np.array([w-1, h-1]) + 1e-6)
    if stage2_geometry:
        original_corners = corners.tolist()
        geometry = dict(route="legacy", source_extent_fraction=1., center_shift_fraction=0.)
        if spills or outside_contours:
            transform, corners, geometry = _rescue_geometry(transform, corners, track, anchors, shape)
        geometry.update(contour_outside_count=sum(map(len,outside_contours.values())),
                        outside_contour_ids_by_frame=outside_contours, original_corners_in_source=original_corners)
    elif spills:
        raise TrackError("Window crop extends beyond the source; record this window as excluded")
    track_lr = ((track @ transform[:, :2].T + transform[:, 2]) - 1.5) / 4
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        dest = Path(staging) / "window"
        frames_dir = dest / "frames"
        frames_dir.mkdir(parents=True)
        native_landmarks = []
        mask_failures = []
        for idx, source in zip(frame_ids, images):
            crop = cv2.warpAffine(source, transform, (512, 512), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            Image.fromarray(crop).save(frames_dir / f"{idx:08d}.png")
            try:
                native_landmarks.append(get_points(detector, coarse_rgb(crop), idx, "final LR crop"))
            except TrackError as error:
                mask_failures.append({"frame_id": idx, "reason": str(error)})
        if not mask_failures:
            np.save(dest / "landmarks_lr.npy", np.asarray(native_landmarks, np.float32))
        np.save(dest / "track_landmarks_lr.npy", track_lr.astype(np.float32))
        details = dict(metadata, frame_ids=list(frame_ids), source_rgb_shape=list(shape),
                       mask_track_complete=not mask_failures, mask_failures=mask_failures,
                       detector_grid_hw=[h//4, w//4], full_view_discard_bottom_right=[h % 4, w % 4],
                       source_to_crop=transform.tolist(), crop_corners_in_source=corners.tolist(),
                       transform_rule="one subject/window, median five anchors, similarity LS to KEEP FFHQ-512",
                       native_landmarks="xy pixel centers, 128-grid, FAN on rounded block means of final crop",
                       track_landmarks="xy pixel centers, original full-view coarse FAN projected to 128-grid")
        if stage2_geometry:
            details["stage2_geometry"] = geometry
            if geometry["route"] == "refit":
                details["transform_rule"] += "; fixed-angle source-contained refit"
        (dest / "alignment.json").write_text(json.dumps(details, indent=2))
        dest.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path, help="One original DISFA view")
    parser.add_argument("--video-zero-annotation-id", required=True, type=int,
                        help="Verified annotation frame ID of the FIRST decoded frame")
    parser.add_argument("--first", required=True, type=int, help="First annotation frame ID of the window")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cpu", help="FAN device, e.g. cpu or cuda")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    images, fps = read_window(args.video, args.video_zero_annotation_id, args.first)
    import face_alignment

    model = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, face_detector="sfd",
                                         device=args.device, flip_input=False)
    start = args.first - args.video_zero_annotation_id
    align(images, range(args.first, args.first+16), model.get_landmarks_from_image, args.out,
          dict(video=str(args.video.resolve()), fps=fps, decoded_indices=list(range(start, start+16)),
               video_zero_annotation_id=args.video_zero_annotation_id, detector="FAN-2D + SFD",
               face_alignment_version=version("face-alignment")))


if __name__ == "__main__":
    main()
