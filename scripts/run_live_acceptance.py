"""Bounded T4 integration check. No training or verification-of-forgetting claim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))


def run(engine, output: Path, identity: dict, *, resume: bool = False):
    """Exercise six actual generations; images stay in memory. Checkpoint each stage."""
    from scripts.generate_probe import synthetic_content
    from verifiable_unlearning.runtime import digest
    started = time.monotonic()
    signature = digest({'identity': identity, 'protocol': 'live_acceptance_v1', 'steps': 4, 'seed': 42})
    report = {'status': 'running', 'identity_sha256': signature, 'stages': {},
              'evidence_kind': 'runtime_acceptance_only', 'forgetting_verified': False,
              'image_source': 'synthetic_house_tree_v1', 'images_saved': False}
    if output.exists():
        if not resume:
            raise ValueError('Acceptance report exists; use --resume')
        saved = json.loads(output.read_text())
        if saved['identity_sha256'] != signature:
            raise ValueError('Acceptance resume belongs to different weights or code')
        report = saved
        report['status'] = 'running'
        report.pop('error', None)
    output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(output)
    try:
        artifact = engine.build(['vincent-van-gogh'])
        cached = engine.build(['vincent-van-gogh'])
        if artifact['delta_sha256'] != cached['delta_sha256']:
            raise ValueError('Repeated revoked set did not reuse the same delta')
        candidate = {**artifact, 'id': digest(artifact)}
        original = {'id': 'original', 'revoked': []}
        regrant = {**engine.build([]), 'id': 'regrant-test'}
        content = synthetic_content(512)
        stages = [('original_txt', original, None), ('original_img', original, content),
                  ('candidate_txt', candidate, None), ('candidate_img', candidate, content),
                  ('restored_txt', original, None), ('regrant_img', regrant, content)]
        for label, version, image in stages:
            if label in report['stages']:
                continue
            if time.monotonic()-started > 45*60:
                report['status'] = 'paused_session_budget'
                save()
                return report
            result, metadata = engine.generate(version, 'vincent-van-gogh', 'a small house beside a tree', 42, 4, .55, image)
            if result.size != (512, 512):
                raise ValueError('Unexpected generated image size')
            report['stages'][label] = metadata
            save()
            print(f'Acceptance stage complete: {label}', flush=True)
        stages = report['stages']
        report['checks'] = {
            'all_six_generations_completed': len(stages) == 6,
            'original_restored_after_edit': stages['original_txt']['output_pixels_sha256'] == stages['restored_txt']['output_pixels_sha256'],
            'regrant_restores_original_img2img': stages['original_img']['output_pixels_sha256'] == stages['regrant_img']['output_pixels_sha256'],
            'same_prompt_across_versions': len({v['prompt_sha256'] for v in stages.values()}) == 1,
            'candidate_delta_reused': artifact['delta_sha256'] == cached['delta_sha256'],
        }
        report['status'] = 'runtime_acceptance_passed' if all(report['checks'].values()) else 'runtime_acceptance_failed'
        report['wall_seconds_this_session'] = time.monotonic()-started
        save()
        return report
    except Exception as exc:
        report.update(status='runtime_acceptance_failed', error=f'{type(exc).__name__}: {exc}')
        save()
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--base-revision', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    import torch
    import yaml
    from verifiable_unlearning.deployment import inspect_original
    from verifiable_unlearning.live_inference import LiveInference
    if not torch.cuda.is_available():
        raise SystemExit('Run live acceptance only on your Colab T4')
    identity = inspect_original(args.original_dir)
    identity['code_sha256'] = __import__('hashlib').sha256((ROOT / 'src/verifiable_unlearning/live_inference.py').read_bytes()).hexdigest()
    identity['torch_version'] = torch.__version__
    artists = {a['id']: a['canonical_name'] for a in yaml.safe_load((ROOT / 'configs/artists.final.yaml').read_text())['artists']}
    engine = LiveInference(args.original_dir, args.output_dir / 'deltas', artists, base_revision=args.base_revision)
    identity['base_revision'] = engine.base_revision
    report = run(engine, args.output_dir / 'acceptance.json', identity, resume=args.resume)
    print(json.dumps(report, indent=2))
    if report['status'] != 'runtime_acceptance_passed':
        raise SystemExit('Acceptance did not pass. Inspect acceptance.json before serving.')


if __name__ == '__main__':
    main()
