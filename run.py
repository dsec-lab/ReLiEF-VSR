"""Run a project command without installing the source tree as a package."""
import runpy
import sys


COMMANDS = {
    'align_window': 'relief.data.align_window',
    'audit_vfhq_dev': 'relief.datasets.vfhq.audit_vfhq_dev',
    'basicvsr_compare': 'relief.evaluation.basicvsr_compare',
    'basicvsr_run': 'relief.training.basicvsr_run',
    'compare': 'relief.evaluation.compare',
    'dfew_cap_ablation': 'relief.datasets.dfew.dfew_cap_ablation',
    'dfew_dicface': 'relief.datasets.dfew.dfew_dicface',
    'dfew_expression': 'relief.datasets.dfew.dfew_expression',
    'dfew_mae': 'relief.datasets.dfew.dfew_mae',
    'dfew_official_reader': 'relief.datasets.dfew.dfew_official_reader',
    'dfew_sr': 'relief.datasets.dfew.dfew_sr',
    'dfew_sr_metrics': 'relief.datasets.dfew.dfew_sr_metrics',
    'disfa_dicface': 'relief.datasets.disfa.disfa_dicface',
    'disfa_sources': 'relief.datasets.disfa.disfa_sources',
    'evaluate_ravdess_pilot': 'relief.datasets.ravdess.evaluate_ravdess_pilot',
    'experiment': 'relief.evaluation.experiment',
    'keep_bridge': 'relief.baselines.keep_bridge',
    'masks': 'relief.core.masks',
    'prepare_clip': 'relief.data.prepare_clip',
    'prepare_dfew': 'relief.datasets.dfew.prepare_dfew',
    'prepare_disfa_train': 'relief.datasets.disfa.prepare_disfa_train',
    'prepare_ravdess_base': 'relief.datasets.ravdess.prepare_ravdess_base',
    'prepare_vfhq_test': 'relief.datasets.vfhq.prepare_vfhq_test',
    'run_disfa_study': 'relief.datasets.disfa.run_disfa_study',
    'score_releases': 'relief.evaluation.score_releases',
    'smoke_basicvsr': 'tests.smoke_basicvsr',
    'track_video': 'relief.data.track_video',
    'train': 'relief.training.train',
    'train_relief': 'relief.training.train_relief',
    'vfhq_bfvr_stc': 'relief.datasets.vfhq.vfhq_bfvr_stc',
    'vfhq_external_score': 'relief.datasets.vfhq.vfhq_external_score',
    'vfhq_keep_compare': 'relief.datasets.vfhq.vfhq_keep_compare',
    'vfhq_pixel_run': 'relief.datasets.vfhq.vfhq_pixel_run',
    'vfhq_recent_infer': 'relief.baselines.vfhq_recent_infer',
    'vfhq_source_split': 'relief.datasets.vfhq.vfhq_source_split',
    'vfhq_sr_metrics': 'relief.datasets.vfhq.vfhq_sr_metrics',
    'video_data': 'relief.data.video_data',
}


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print("Usage: python run.py COMMAND [arguments]\n\n" + "\n".join(COMMANDS))
        return
    name = args[0].removesuffix(".py")
    if name not in COMMANDS:
        raise SystemExit(f"Unknown command {name!r}. Use python run.py --help.")
    sys.argv = [name, *args[1:]]
    runpy.run_module(COMMANDS[name], run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
