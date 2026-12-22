"""Stage 2 preflight can only prepare a frozen training person and feeds the full run's cache."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import numpy as np

from relief.datasets.disfa import stage2, stage2_data


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.roster = json.loads(Path(stage2.__file__).with_name('stage2_split.json').read_text())
        ids = [sid for people in self.roster.values() for sid in people]
        self.paths = {sid: self.root / sid for sid in ids}
        self.run_dir = self.root / 'new_run'
        self.run_dir.mkdir()
        self.args = SimpleNamespace(project=self.root, raw=None, out=self.run_dir, device=torch.device('cpu'),
                                    stage='prepare-subject', subject='SN021', base=self.root/'absent.pt')

    def test_preflight_does_not_load_checkpoints_or_other_groups(self):
        with patch.object(stage2, 'find_release', return_value=(self.paths, self.paths)), \
             patch.object(stage2, 'prepare_split', return_value=[]) as prepare, \
             patch.object(stage2, 'load_basicvsr', side_effect=AssertionError):
            stage2.run(self.args)
        prepare.assert_called_once_with('train', self.roster, (self.paths,self.paths), self.run_dir,
                                        torch.device('cpu'), only_subject='SN021')
        self.assertTrue((self.run_dir/'preparation_design.json').is_file())
        self.assertFalse((self.run_dir/'selected.json').exists())

    def test_held_out_identity_rejected_before_payload_reads(self):
        with patch.object(stage2, 'find_release', return_value=(self.paths,self.paths)), \
             patch.object(stage2, 'prepare_split', side_effect=AssertionError):
            for group in ('dev','calibration','test'):
                self.args.subject = self.roster[group][0]
                with self.assertRaisesRegex(ValueError, 'training subject'):
                    stage2.run(self.args)
                with self.assertRaisesRegex(ValueError, 'frozen training'):
                    stage2_data.prepare_split('train', self.roster, None, self.run_dir, 'cpu',
                                              only_subject=self.args.subject)

    def test_immutable_design_and_distinct_previous_run(self):
        with patch.object(stage2, 'find_release', return_value=(self.paths,self.paths)), \
             patch.object(stage2, 'prepare_split', side_effect=AssertionError):
            (self.run_dir/'design.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'older study directory'):
                stage2.run(self.args)
            self.assertFalse((self.run_dir/'preparation_design.json').exists())
        self.args.from_run = self.run_dir
        with self.assertRaisesRegex(ValueError, 'must differ'):
            stage2.preparation_options(self.args)

    def test_resume_discovers_only_the_prior_run(self):
        self.assertEqual(stage2.preparation_options(self.args),{})
        previous = self.root/'runs/disfa_stage2_20261207_2210'
        previous.mkdir(parents=True)
        self.assertEqual(stage2.preparation_options(self.args),{'previous_run':previous})
        self.args.fresh_frames=True
        self.assertEqual(stage2.preparation_options(self.args),{})

    def test_real_preflight_path_mixed_geometry_and_reuse(self):
        # Encode 3 fixture windows and leave every other subject's payload unreadable.
        # Only FAN inference is substituted; the normal CLI dispatcher, decoder,
        # crop, AU/index audits, store publication and resume are exercised.
        import cv2
        from tests.test_alignment import landmark_template
        from relief.data.clips import AUS
        sid = self.args.subject
        source = (self.root/'DISFA').resolve()
        left, annotations = source/'Video_LeftCamera', source/'ActionUnit_Labels'
        left.mkdir(parents=True)
        for person in self.paths:
            (annotations/person).mkdir(parents=True)
            (left/f'LeftVideo{person}_comp.avi').touch()
        video = left/f'LeftVideo{sid}_comp.avi'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 20., (544,544))
        self.assertTrue(writer.isOpened())
        for i in range(48):
            writer.write(np.full((544,544,3),(40,100,180)[i//16],np.uint8))
        writer.release()
        for au in AUS:
            (annotations/sid/f'{sid}_au{au}.txt').write_text(
                ''.join(f'{i},{(au+i)%6}\n' for i in range(1,49)))
        pts = landmark_template()

        def detect(image):
            if image.shape[:2] == (128,128):
                return [(pts-1.5)/4]
            if image.mean() < 70:
                return [(pts + 16. - 1.5)/4]
            points = (pts+np.array([-10.,0.])-1.5)/4
            if image.mean() > 150:
                points[48,0] = -2.
            else:
                points[0,0] = -1.
            return [points]

        detector = SimpleNamespace(get_landmarks_from_image=detect)
        api = SimpleNamespace(LandmarksType=SimpleNamespace(TWO_D='TWO_D'),
                              FaceAlignment=lambda *args,**kwargs: detector)
        self.args.raw = source
        from relief.datasets.disfa.stage2_cache import PREPARATION_SOURCE
        from relief.datasets.disfa.prepare_disfa_train import prepare_dataset
        from relief.evaluation.experiment import digest
        import random
        old = self.root/'runs/disfa_stage2_20261207_2210'
        subject_cache = old/'data'/'train'/sid
        subject_cache.mkdir(parents=True)
        starts = random.Random('stage2-windows-v1/'+sid).sample([1,17,33],3)
        legacy_plan = [dict(subject=sid, clip=f'w{i:06d}', split='train',first=i,video=video,
                            annotations=annotations/sid,video_zero_annotation_id=1,
                            reference_window=str(int(j==0))) for j,i in enumerate(starts)]
        (old/'split.json').write_text(json.dumps(self.roster))
        (old/'design.json').write_text(json.dumps(dict(subject_split=digest(old/'split.json'),
                window_length=16, window_counts={'train':3}, raw_paths={sid:str(video)},
                source_sha256=PREPARATION_SOURCE)))
        (subject_cache/'source.json').write_text(json.dumps(dict(
            source=stage2_data.source_record(video,annotations/sid,sid),zero=1,ranked_frame_starts=starts)))
        prepare_dataset(legacy_plan,subject_cache/'prepared',detect,'FAN-2D/SFD',log_alignment_exclusions=True)
        old_manifest=(subject_cache/'prepared'/'manifest.csv').read_bytes()
        with patch.dict(sys.modules, {'face_alignment':api}), patch.dict(stage2_data.WINDOWS, train=3):
            stage2.run(self.args)
            root = self.run_dir/'data'/'train'/sid
            audit = stage2.read(root/'alignment_audit.json')
            self.assertEqual((audit['windows_aligned'],audit['windows_excluded']), (2,1))
            self.assertEqual(audit['geometry_routes'],{'legacy':1,'contour_only':0,'refit':1})
            outcomes=stage2.read(root/'alignment_outcomes.json')
            self.assertEqual((outcomes['reused'],outcomes['freshly_aligned'],outcomes['excluded']), (1,1,1))
            anchor = stage2.read(root/'prepared'/'clips'/sid/'w000017'/'alignment.json')
            self.assertEqual(anchor['decoded_indices'],list(range(16,32)))
            self.assertEqual(audit['reference'], next(f'w{i:06d}' for i in starts if i in (1,17)))
            with patch.object(api,'FaceAlignment',side_effect=AssertionError('repeat detection')):
                stage2.run(self.args)
            self.assertEqual((subject_cache/'prepared'/'manifest.csv').read_bytes(),old_manifest)
            self.assertFalse((self.run_dir/'data'/'test').exists())
