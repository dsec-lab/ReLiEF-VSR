"""Global, LR-only rescue for Stage 2. All videos and tracks here are constructed."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from relief.data.align_window import align, TrackError
from tests.test_alignment import landmark_template


def video(height, width):
    # Horizontal and vertical structure survives interpolation and detects resampling changes.
    y, x = np.indices((height, width))
    return np.stack([x % 256, y % 256, (x+y) % 256], axis=-1).astype(np.uint8)


def detector(points_by_frame, final=None):
    raw = iter(points_by_frame)
    native = iter(final if final is not None else [None]*16)
    calls = [0]
    def predict(_):
        calls[0] += 1
        if calls[0] <= 16:
            return [(next(raw)-1.5)/4]
        return next(native)
    return predict


class Stage2GeometryTests(unittest.TestCase):
    def test_legacy_pass_bytes_and_optional_missing_final_track(self):
        frames = [video(544,544)]*16
        pts = landmark_template() + 16
        ids = list(range(41,57))
        with tempfile.TemporaryDirectory() as tmp:
            old, new = (Path(tmp)/name for name in ('old','fixed'))
            for path, opt in [(old,False),(new,True)]:
                align(frames, ids, detector([pts]*16), path, {}, stage2_geometry=opt)
            for i in ids:
                name = f'frames/{i:08d}.png'
                self.assertEqual((old/name).read_bytes(), (new/name).read_bytes())
            self.assertEqual((old/'track_landmarks_lr.npy').read_bytes(), (new/'track_landmarks_lr.npy').read_bytes())
            a,b = (json.loads((f/'alignment.json').read_text()) for f in (old,new))
            self.assertEqual(b.pop('stage2_geometry')['route'], 'legacy')
            self.assertEqual(a, b)
            self.assertFalse((new/'landmarks_lr.npy').exists())

    def test_jaw_outside_does_not_change_qualified_face_crop(self):
        frame = video(544,544)
        clean = landmark_template()+16
        partial = clean.copy()
        partial[15,1] = -10.
        ids = range(41,57)
        with tempfile.TemporaryDirectory() as tmp:
            new=Path(tmp)/'rescued'
            with self.assertRaisesRegex(TrackError,'landmarks extend beyond'):
                align([frame]*16, ids, detector([partial]*16), new, {})
            align([frame]*16,ids,detector([partial]*16),new,{},stage2_geometry=True)
            meta = json.loads((new/'alignment.json').read_text())
            geo = meta['stage2_geometry']
            self.assertEqual(geo['route'],'contour_only')
            self.assertEqual(geo['contour_outside_count'],16)
            self.assertEqual(geo['outside_contour_ids_by_frame'],{str(f):[15] for f in ids})
            np.testing.assert_allclose(meta['source_to_crop'],[[1,0,-16],[0,1,-16]],atol=1.e-8)
            trace=np.load(new/'track_landmarks_lr.npy')
            self.assertLess(trace[0,15,1],0) # preserve the reported coordinate; never clamp to a false observation.
            self.assertFalse((new/'landmarks_lr.npy').exists())

    def test_refit_keeps_source_and_core_with_rotated_footprint(self):
        frame = video(480,512)
        theta = .08
        rot = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        points = (landmark_template()-255.5) @ rot.T + [230,225]
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'rescued'
            with self.assertRaisesRegex(TrackError,'beyond the source'):
                align([frame]*16,range(16),detector([points]*16),dest,{})
            align([frame]*16,range(16),detector([points]*16),dest,{},stage2_geometry=True)
            meta=json.loads((dest/'alignment.json').read_text())
            corners=np.array(meta['crop_corners_in_source'])
            self.assertTrue((corners>=-1.e-6).all() and (corners<=[511+1.e-6,479+1.e-6]).all())
            geo=meta['stage2_geometry']
            self.assertEqual(geo['route'],'refit')
            self.assertGreaterEqual(geo['source_extent_fraction'],.75)
            self.assertLess(geo['source_extent_fraction'],1)
            self.assertLessEqual(geo['center_shift_fraction'],.2)
            mat=np.array(meta['source_to_crop'])
            np.testing.assert_allclose(mat[:,:2] @ rot, np.eye(2)/geo['source_extent_fraction'], atol=1.e-9)
            core=points[17:] @ mat[:,:2].T + mat[:,2]
            self.assertTrue((core>=8).all() and (core<=503).all())

    def test_smaller_supported_crop_can_reduce_required_translation(self):
        frame=video(512,544)
        points=landmark_template()+[-112,0]
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'rescued'
            align([frame]*16,range(16),detector([points]*16),dest,{},stage2_geometry=True)
            geo=json.loads((dest/'alignment.json').read_text())['stage2_geometry']
            self.assertEqual(geo['route'],'refit')
            self.assertLess(geo['source_extent_fraction'],1.)
            self.assertLessEqual(geo['center_shift_fraction'],.2)
            self.assertGreaterEqual(geo['core_margin_out_px'],8.)

    def test_critical_missing_rejected_and_degenerate_track_logged(self):
        frame=video(544,544)
        points=landmark_template()+16
        for i in (17,30,36,48):
            with self.subTest(point=i), tempfile.TemporaryDirectory() as tmp:
                bad=points.copy(); bad[i,1]=-3.
                with self.assertRaisesRegex(TrackError,'Frame 8: expression landmarks'):
                    align([frame]*16,range(16),detector([points]*8+[bad]+[points]*7),Path(tmp)/'out',{},stage2_geometry=True)
        bad=np.full((68,2),32.)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(TrackError,'Degenerate'):
            align([frame]*16,range(16),detector([bad]*16),Path(tmp)/'out',{},stage2_geometry=True)

    def test_refit_rejects_excessive_scale_shift_and_unsupported_expression_edge(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'out'
            for hw,offset,expected in [((368,368),[0,-20],'extent fraction'),((512,544),[-172,0],'center shift')]:
                with self.subTest(reason=expected), self.assertRaisesRegex(TrackError,expected):
                    align([video(*hw)]*16,range(16),detector([landmark_template()+offset]*16),dest,{},stage2_geometry=True)
            # Only on the last frame the brow is near the source edge and outside the recovered crop.
            pts=landmark_template()+16
            bad=pts.copy(); bad[0,0]=-8; bad[18,0]=2.
            with self.assertRaisesRegex(TrackError,'expression margin'):
                align([video(544,544)]*16,range(16),detector([pts]*15+[bad]),dest,{},stage2_geometry=True)


if __name__=='__main__':
    unittest.main()
