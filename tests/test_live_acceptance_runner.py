from PIL import Image
import pytest

from scripts.run_live_acceptance import run


class FakeEngine:
    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at

    def build(self, revoked):
        return {'revoked': revoked, 'delta_sha256': 'a'*64 if revoked else 'b'*64}

    def generate(self, version, artist, prompt, seed, steps, strength, image):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('test interruption')
        mode = 'img' if image else 'txt'
        return Image.new('RGB', (512, 512)), {'prompt_sha256': 'test-prompt', 'output_pixels_sha256': ('edited' if version['revoked'] else 'original') + mode}


def test_acceptance_resume_reuses_completed_stages(tmp_path):
    output = tmp_path / 'report.json'
    with pytest.raises(RuntimeError, match='test interruption'):
        run(FakeEngine(fail_at=3), output, {'fixture': True})
    engine = FakeEngine()
    report = run(engine, output, {'fixture': True}, resume=True)
    assert engine.calls == 4
    assert report['status'] == 'runtime_acceptance_passed'
    assert report['forgetting_verified'] is False
    assert report['images_saved'] is False
    with pytest.raises(ValueError, match='different weights'):
        run(FakeEngine(), output, {'fixture': False}, resume=True)
