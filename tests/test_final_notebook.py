"""Validate the final notebook without executing setup or GPU code."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_final_notebook_cells_compile_and_have_no_saved_outputs():
    notebook = json.loads((ROOT / 'notebooks/26_final_live_demo.ipynb').read_text())
    assert notebook['metadata']['accelerator'] == 'GPU'
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), '<notebook cell>', 'exec')
            assert cell['outputs'] == [] and cell['execution_count'] is None


def test_run_all_does_not_stop_the_demo():
    notebook = json.loads((ROOT / 'notebooks/26_final_live_demo.ipynb').read_text())
    source = '\n'.join(''.join(cell.get('source', [])) for cell in notebook['cells'])
    assert 'run_live_acceptance.py' in source and '--base-revision' in source
    last = ''.join(notebook['cells'][-1]['source'])
    namespace = {}
    # False branch must run without accessing process handles or runpy.
    exec(compile(last, '<optional stop>', 'exec'), namespace)
    assert namespace['STOP_DEMO'] is False


def test_old_notebook_redirects_to_final():
    notebook = json.loads((ROOT / 'notebooks/25_live_functional_demo.ipynb').read_text())
    assert all(cell['cell_type'] == 'markdown' for cell in notebook['cells'])
    assert '26_final_live_demo.ipynb' in ''.join(notebook['cells'][0]['source'])


def test_live_torch_and_torchvision_versions_are_paired():
    requirements = (ROOT / 'requirements-live.txt').read_text().splitlines()
    assert 'torch==2.11.0' in requirements
    assert 'torchvision==0.26.0' in requirements
