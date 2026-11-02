"""Restart only this repo's Colab app processes; retain Drive state and tunnel."""
from pathlib import Path
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def stop_app():
    """Release the existing app's GPU before installation or benchmarking."""
    if not Path('/proc').is_dir():
        raise RuntimeError('Run this helper in Colab')
    for entry in Path('/proc').iterdir():
        if not entry.name.isdecimal() or int(entry.name) == os.getpid():
            continue
        try:
            if (entry / 'cwd').resolve() != ROOT:
                continue
            args = (entry / 'cmdline').read_bytes().decode().split('\0')
            wrapper = any(arg in ('scripts/serve_live.py', str(ROOT / 'scripts/serve_live.py')) for arg in args)
            server = 'streamlit' in args and any(arg in ('app/streamlit_app.py', str(ROOT / 'app/streamlit_app.py')) for arg in args)
            if wrapper or server:
                os.kill(int(entry.name), signal.SIGTERM)
        except (OSError, UnicodeError):
            continue
    for _ in range(20):
        try:
            with socket.create_connection(('127.0.0.1', 8501), timeout=1):
                pass
        except OSError:
            break
        time.sleep(1)
    else:
        raise RuntimeError('Port 8501 is still occupied. Stop the old app before retrying.')


def restart(password: str):
    """Return a new server process handle for the existing notebook's stop cell."""
    original = Path('/content/live_original')
    state = Path('/content/drive/MyDrive/verifiable-unlearning/live_deployment')
    if len(password) < 12:
        raise ValueError('Choose a password of at least 12 characters')
    if not (original / 'original_lora.safetensors').is_file() or not (state / 'benchmark.json').is_file():
        raise ValueError('Run final notebook setup and benchmark first')
    preflight = subprocess.run([sys.executable, str(ROOT / 'scripts/serve_live.py'),
        '--original-dir', str(original), '--state-dir', str(state), '--check-only'],
        cwd=ROOT, capture_output=True, text=True)
    if preflight.returncode:
        raise RuntimeError('Deployment preflight failed: ' + (preflight.stderr or preflight.stdout)[-1800:])
    stop_app()
    with open('/content/live-app.log', 'w') as log:
        process = subprocess.Popen([
            sys.executable, 'scripts/serve_live.py', '--original-dir', str(original),
            '--state-dir', str(state), '--resume',
        ], cwd=ROOT, env=dict(os.environ, UNLEARNING_PASSWORD=password), stdout=log, stderr=subprocess.STDOUT)
    for _ in range(30):
        if process.poll() is not None:
            raise RuntimeError('App exited. Inspect /content/live-app.log')
        try:
            with urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2):
                print('App restarted. Refresh your tunnel URL and look for Review screen v2.')
                return process
        except OSError:
            time.sleep(1)
    process.terminate()
    process.wait(timeout=15)
    raise RuntimeError('App health check timed out. Inspect /content/live-app.log')
