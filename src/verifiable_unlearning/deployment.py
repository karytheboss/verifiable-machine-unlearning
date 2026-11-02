"""Artifact preflight independent of CUDA and model downloads."""
import hashlib
import json
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def inspect_original(directory: Path) -> dict:
    adapter = directory / 'original_lora.safetensors'
    config_path = directory / 'effective_config.yaml'
    if not adapter.is_file() or not config_path.is_file():
        raise ValueError('ORIGINAL adapter or effective_config.yaml is missing. Run notebook setup.')
    if adapter.stat().st_size == 0:
        raise ValueError('ORIGINAL adapter is empty')
    config = yaml.safe_load(config_path.read_text())
    try:
        if not isinstance(config['model']['base_model'], str) or not config['model']['base_model']:
            raise ValueError('Missing base model')
        lora = config['lora']
        if type(lora['rank']) is not int or lora['rank'] < 1 or lora['alpha'] <= 0:
            raise ValueError('Invalid LoRA rank or alpha')
        if not isinstance(lora['target_modules'], list) or not lora['target_modules'] or not all(isinstance(x, str) and x for x in lora['target_modules']):
            raise ValueError('Invalid LoRA target modules')
    except (KeyError, TypeError) as exc:
        raise ValueError('Invalid ORIGINAL training configuration') from exc
    return {'adapter_sha256': sha256(adapter), 'config_file_sha256': sha256(config_path), 'base_model': config['model']['base_model']}


def validate_benchmark(path: Path, identity: dict) -> dict:
    if not path.is_file():
        raise ValueError('Run the notebook benchmark first')
    report = json.loads(path.read_text())
    if not isinstance(report, dict) or report.get('artifact_identity') != identity:
        raise ValueError('Benchmark is old or belongs to different weights. Rerun notebook Step 2.')
    steps = report.get('recommended_steps')
    if type(steps) is not int or not 4 <= steps <= 22:
        raise ValueError('Benchmark has an invalid generation-step limit')
    revision = report.get('base_revision', '')
    if not isinstance(revision, str) or len(revision) != 40 or any(x not in '0123456789abcdef' for x in revision):
        raise ValueError('Benchmark is missing its immutable base-model revision. Rerun notebook Step 2.')
    return report
