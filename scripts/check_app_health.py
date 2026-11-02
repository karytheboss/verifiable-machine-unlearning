"""Check real HTTP startup and shutdown on CPU; does not test GPU inference."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    work = ROOT / '.pytest_cache' / 'http-health'
    work.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, UNLEARNING_STATE=str(work / 'runtime.db'))
    for name in ('UNLEARNING_ORIGINAL_DIR', 'UNLEARNING_PASSWORD', 'UNLEARNING_DELTAS'):
        env.pop(name, None)
    report = {'gpu_inference_tested': False, 'startup_passed': False, 'shutdown_passed': False}
    with (work / 'server.log').open('w') as log:
        process = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run',
            str(ROOT / 'app/streamlit_app.py'), '--server.address=127.0.0.1',
            f'--server.port={port}', '--server.headless=true', '--browser.gatherUsageStats=false'],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError('Streamlit exited before HTTP startup; see .pytest_cache/http-health/server.log')
                try:
                    with urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=2) as response:
                        report.update(health_status=response.status, health_body=response.read().decode())
                    with urlopen(f'http://127.0.0.1:{port}/', timeout=2) as response:
                        report['root_status'] = response.status
                    report['startup_passed'] = report['health_body'] == 'ok' and report['root_status'] == 200
                    break
                except OSError:
                    time.sleep(.25)
        finally:
            if process.poll() is None:
                if os.name == 'nt':
                    # Kill only our own process tree (Windows venv Python uses a launcher).
                    subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True, check=False)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            for _ in range(30):
                with socket.socket() as sock:
                    if sock.connect_ex(('127.0.0.1', port)) != 0:
                        report['shutdown_passed'] = True
                        break
                time.sleep(.1)
    (ROOT / 'results/qa_http_health.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not report['startup_passed'] or not report['shutdown_passed']:
        raise SystemExit('HTTP acceptance failed')


if __name__ == '__main__':
    main()
