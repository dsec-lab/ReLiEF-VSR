"""Subject-held-out DISFA training, calibration and paired restoration tests."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import tempfile

from relief.data.clips import AUS
from relief.datasets.disfa.prepare_disfa_train import PLAN_FIELDS, WINDOW, load_plan, prepare_dataset

from relief import ENTRY_POINT, project_root
DEFAULT_PROJECT = project_root()


def run(script, *args, env=None):
    command = [sys.executable, str(ENTRY_POINT), script, *map(str, args)]
    print('+ ' + shlex.join(command), flush=True)
    subprocess.run(command, check=True, env=env)


def discover(raw):
    raw = raw.resolve(strict=True)
    if not raw.is_dir():
        raise ValueError(f'--raw expects a directory containing extracted labels and videos: {raw}')
    # Search parent wrappers only. Do not walk a large frame tree in a different dataset.
    folders = [raw]
    candidates = []
    for level in range(5):
        next_folders = []
        for folder in folders:
            if folder.name.casefold() == 'actionunit_labels':
                candidates.append(folder)
                continue
            next_folders.extend(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith('.')
                                and (level == 0 or 'disfa' in p.name.casefold()
                                     or p.name.casefold() in ('actionunit_labels', 'archive', 'data')))
        folders = next_folders
    if len(candidates) != 1:
        raise ValueError(f'{raw}: expected one extracted ActionUnit_Labels directory, found {candidates}; pass --raw PATH')
    labels_dir = candidates[0]
    labels_by_subject = {p.name: p for p in labels_dir.iterdir() if p.is_dir() and re.fullmatch(r'SN\d+',p.name)}
    video_by_subject = {}
    for folder, dirs, files in os.walk(labels_dir.parent):
        dirs[:] = [s for s in dirs if 'landmark' not in s.casefold() and s.casefold() not in
                   ('actionunit_labels', '__macosx', 'calibration') and not s.startswith('.')]
        for name in files:
            match = re.fullmatch(r'leftvideo(SN\d+)(?:_comp)?\.avi', name, re.IGNORECASE)
            if match:
                subject = match[1].upper()
                if subject in video_by_subject:
                    raise ValueError(f'ambiguous left-camera video for {subject}; use one release')
                video_by_subject[subject] = Path(folder) / name
    if not labels_by_subject or set(video_by_subject) != set(labels_by_subject):
        raise ValueError(f'left-camera/annotation mismatch: missing videos {sorted(labels_by_subject.keys()-video_by_subject.keys())}, '
                         f'missing labels {sorted(video_by_subject.keys()-labels_by_subject.keys())}')
    return labels_by_subject, video_by_subject


def frame_ids(path):
    found = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for line_no, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            frame, intensity = map(int, row)
            if frame < 0 or frame in found or intensity not in range(6):
                raise ValueError(f'{path}:{line_no}: duplicate or invalid annotation')
            found.add(frame)
    if not found:
        raise ValueError(f'{path}: no AU labels')
    return found


def available_windows(video, label_dir, subject, override):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if count < WINDOW or abs(fps-20) > .01:
        raise ValueError(f'{video}: expected 20 fps and at least {WINDOW} frames; reported {count} at {fps} fps')
    sets = [frame_ids(label_dir / f'{subject}_au{au}.txt') for au in AUS]
    common, all_ids = set.intersection(*sets), set.union(*sets)
    if override is None:
        zero = min(all_ids)
        if zero not in (0,1) or any(len(ids) != count or min(ids) != zero or max(ids) != zero+count-1 for ids in sets):
            raise ValueError(f'{subject}: cannot infer decoded frame 0 from eight complete consecutive AU tables '
                             f'and {count} video frames. Verify the source mapping, then set --frame-zero-id.')
    else:
        zero = override
        if zero < 0 or min(all_ids) < zero or max(all_ids) >= zero+count:
            raise ValueError(f'{subject}: --frame-zero-id conflicts with video length or AU frame IDs')
    starts = [i+zero for i in range(0,count-WINDOW+1,WINDOW) if all(i+zero+j in common for j in range(WINDOW))]
    return starts, zero


def subject_splits(subjects, seed):
    subjects = sorted(subjects)
    if len(subjects) < 8:
        raise ValueError('need at least 8 paired subjects for separate training, development, calibration and testing')
    n = len(subjects)
    random.Random(seed).shuffle(subjects)
    n_test, n_dev = max(2,round(.18*n)), max(1,round(.1*n))
    n_cal = min(9,n-n_test-n_dev-3)
    counts = {'train':n-n_dev-n_cal-n_test,'dev':n_dev,'calibration':n_cal,'test':n_test}
    splits = {}
    pos = 0
    for split, count in counts.items():
        splits.update(dict.fromkeys(subjects[pos:pos+count], split))
        pos += count
    return splits


def write_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'{path} differs from this invocation; use a new --work for a different study')
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        tmp = Path(stream.name)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def prepare(a):
    label_dirs, videos = discover(a.raw)
    splits = subject_splits(label_dirs, a.seed)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=PLAN_FIELDS)
    writer.writeheader()
    for subject in sorted(splits):
        starts, zero = available_windows(videos[subject], label_dirs[subject], subject, a.frame_zero_id)
        if len(starts) < a.windows:
            raise ValueError(f'{subject}: only {len(starts)} complete nonoverlapping windows for --windows {a.windows}')
        rng = random.Random(f'disfa-window-v1/{a.seed}/{subject}')
        # Sample positions without seeing intensities, AU changes, model outputs or region tracks.
        for i,start in enumerate(rng.sample(starts, a.windows)):
            writer.writerow(dict(subject=subject,clip=f'w{start:06d}',split=splits[subject],video=videos[subject],
                                 annotations=label_dirs[subject],first=start,video_zero_annotation_id=zero,
                                 reference_window=int(i==0)))
    dest = a.work/'prepared'
    plan = a.work/'plan.csv'
    write_once(plan, buf.getvalue().encode())
    if not (dest/'manifest.csv').exists():
        import face_alignment
        from importlib.metadata import version
        detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,face_detector='sfd',
                                                device=a.device,flip_input=False)
        prepare_dataset(load_plan(plan), dest, detector.get_landmarks_from_image,
                        f'FAN-2D + SFD (face-alignment {version("face-alignment")})', log_alignment_exclusions=True)
    with (dest/'manifest.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for split in ('train','dev','calibration','test'):
        people = {r['subject'] for r in rows if r['split']==split}
        missing = sorted({sid for sid in splits if splits[sid]==split} - people)
        print(f'{split}: {len(people)} subjects, {sum(r["split"]==split for r in rows)} prepared windows; excluded subjects: {missing}')
        if len(people) < (3 if split=='train' else 1):
            raise ValueError(f'{split}: insufficient subjects after documented alignment exclusions; use another planned study')
    if len({r['subject'] for r in rows if r['split']=='calibration'}) < 9:
        print('At alpha=0.1 fewer than nine calibration subjects yields full-range action intervals.')


def train(a):
    manifest = a.work/'prepared/manifest.csv'
    model = a.work/'model'
    run('train_relief.py','full',manifest,model,'--base',a.base,'--device',a.device,
        '--au-epochs',a.au_epochs,'--proposal-epochs',a.epochs,'--proposal-frames',16,
        '--train-rounds',2,'--horizon',3,'--feature-weight',0,'--alpha',.1,'--calibrate',
        '--seed',a.seed,'--continue-run')
    if not (model/'evaluation_probe.pt').is_file():
        run('train.py','hr-au',manifest,model/'evaluation_probe.pt','--epochs',a.au_epochs,'--device',a.device,
            '--seed',a.seed+101)


def evaluate(a, split):
    w = a.work
    manifest, model = w/'prepared/manifest.csv', w/'model'
    run_dirs = {}
    for name, mode in [('BasicVSR','base'),('Projected-BasicVSR','projected'),('ReLiEF-VSR','regional')]:
        out = w/split/name
        run_dirs[name] = out
        extra = []
        if mode=='regional':
            extra = ['--proposal',model/'proposal.pt','--lr-au',model/'lr_au.pt','--hr-au',model/'hr_au.pt',
                     '--calibration',model/'calibration.json']
        if not (out/'run.json').is_file():
            run('basicvsr_run.py','infer',manifest,out,'--backend','upstream','--device',a.device,'--base',a.base,
                '--mode',mode,'--split',split,'--frames',16,'--horizon',3,*extra)
        else:
            from relief.evaluation.experiment import digest
            meta = json.loads((out/'run.json').read_text())
            deps = {'base':a.base}
            if extra:
                deps.update(proposal=model/'proposal.pt',lr_au=model/'lr_au.pt',hr_au=model/'hr_au.pt',calibration=model/'calibration.json')
            if meta['mode']!=mode or meta['models']!={k:digest(v) for k,v in deps.items()}:
                raise ValueError(f'{out}: incompatible weights or mode in existing result')
    if a.dicface and split=='test':
        store = Path(os.environ.get('DICFACE_STORE',a.project/'external/dicface_iccv2025'))
        out = w/'test/DicFace'
        run_dirs['DicFace'] = out
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join(filter(None,(str(store/'python-deps'),env.get('PYTHONPATH'))))
        if not (out/'run.json').is_file():
            run('disfa_dicface.py',manifest,out,'--repo',store/'DicFace','--weights',store/'bfr_100k.pth',
                '--device',a.device,env=env)
    from relief.datasets.disfa.disfa_metrics import report
    report(manifest, run_dirs, model/'evaluation_probe.pt', w/split, a.device, split)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','train','dev','test','all'])
    p.add_argument('--project',type=Path,default=DEFAULT_PROJECT)
    p.add_argument('--raw',type=Path,help='extracted DISFA folder')
    p.add_argument('--work',type=Path)
    p.add_argument('--base',type=Path)
    p.add_argument('--device',default='cuda')
    p.add_argument('--windows',type=int,default=8,help='prespecified random nonoverlapping 16-frame windows per subject')
    p.add_argument('--frame-zero-id',type=int,help='verified AU annotation ID corresponding to decoded video frame zero')
    p.add_argument('--epochs',type=int,default=8,help='fixed proposer epochs, selected before testing')
    p.add_argument('--au-epochs',type=int,default=8,help='fixed epochs per AU reader')
    p.add_argument('--seed',type=int,default=17)
    p.add_argument('--dicface',action='store_true',help='also score the released ICCV 2025 DicFace weights')
    a = p.parse_args()
    if min(a.windows,a.epochs,a.au_epochs) < 1:
        p.error('windows and epoch counts must be positive')
    a.project = a.project.resolve()
    a.raw = (a.raw or a.project/'data').resolve()
    a.work = (a.work or a.project/'runs/disfa_blockmean4').resolve()
    a.base = (a.base or a.project/'weights/Blind-Setting-X4/BasicVSR/net_g_300000.pth').resolve()
    a.work.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (a.work/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage,action in [('prepare',prepare),('train',train),('dev',lambda args:evaluate(args,'dev')),('test',lambda args:evaluate(args,'test'))]:
            if a.stage in ('all',stage):
                action(a)


if __name__=='__main__':
    main()
