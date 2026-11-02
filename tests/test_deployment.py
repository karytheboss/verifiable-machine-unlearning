import json

import pytest

from verifiable_unlearning.deployment import inspect_original, validate_benchmark


def test_preflight_binds_benchmark_to_exact_artifacts(tmp_path):
    (tmp_path / 'original_lora.safetensors').write_bytes(b'CPU fixture only')
    (tmp_path / 'effective_config.yaml').write_text('model:\n  base_model: fixture\nlora:\n  rank: 8\n  alpha: 8\n  target_modules: [to_k]\n')
    identity = inspect_original(tmp_path)
    path = tmp_path / 'benchmark.json'
    with pytest.raises(ValueError):
        validate_benchmark(path, identity)
    path.write_text(json.dumps({'artifact_identity': identity, 'recommended_steps': 22,
                                'base_revision': 'a' * 40}))
    assert validate_benchmark(path, identity)['recommended_steps'] == 22
    (tmp_path / 'original_lora.safetensors').write_bytes(b'different fixture')
    with pytest.raises(ValueError, match='different weights'):
        validate_benchmark(path, inspect_original(tmp_path))


def test_benchmark_requires_pinned_base_revision(tmp_path):
    path = tmp_path / 'benchmark.json'
    identity = {'adapter_sha256': 'a' * 64}
    path.write_text(json.dumps({'artifact_identity': identity, 'recommended_steps': 4}))
    with pytest.raises(ValueError, match='immutable base-model revision'):
        validate_benchmark(path, identity)


def test_preflight_rejects_missing_or_empty_weights(tmp_path):
    with pytest.raises(ValueError):
        inspect_original(tmp_path)
    (tmp_path / 'original_lora.safetensors').write_bytes(b'')
    (tmp_path / 'effective_config.yaml').write_text('{}')
    with pytest.raises(ValueError, match='empty'):
        inspect_original(tmp_path)
