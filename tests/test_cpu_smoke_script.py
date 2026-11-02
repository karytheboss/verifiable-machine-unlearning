import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_cpu_smoke_runs_directly_without_pythonpath():
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_cpu_smoke.py')],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report['audit_valid'] is True
    assert report['revoke']['status'] == 'promoted'
    assert report['regrant']['desired_revoked'] == []
    assert report['modular']['regrant_restored_original_identity'] is True
