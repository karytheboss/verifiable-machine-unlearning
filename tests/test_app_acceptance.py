"""Exercise every app page with isolated storage and explicitly fake inference."""
import pytest


@pytest.fixture
def ui(tmp_path, monkeypatch):
    pytest.importorskip('streamlit')
    import app.runtime_ui as ui
    monkeypatch.setenv('UNLEARNING_STATE', str(tmp_path / 'app.db'))
    monkeypatch.delenv('UNLEARNING_PASSWORD', raising=False)
    ui.store.clear()
    yield ui
    ui.store().engine.dispose()
    ui.store.clear()


@pytest.mark.parametrize('page', ['generate', 'permissions', 'review', 'results', 'lineage', 'audit'])
def test_every_page_loads(ui, page):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string(f'from app.runtime_ui import {page}\n{page}()').run(timeout=15)
    assert not app.exception


def test_generation_uses_new_active_model_and_logs_metadata(ui, monkeypatch):
    from PIL import Image
    from streamlit.testing.v1 import AppTest
    calls = []
    class FakeEngine:
        def generate(self, version, *args):
            calls.append(version['id'])
            return Image.new('RGB', (8, 8)), {'version': version['id'], 'seconds': .01, 'input_persisted': False}
    monkeypatch.setattr(ui, 'inference', lambda: FakeEngine())
    page = AppTest.from_string('from app.runtime_ui import generate\ngenerate()').run()
    page.button[0].click().run()
    request = ui.store().submit('vincent-van-gogh', True, 'test', 'test fixture')
    ui.store().candidate(request, {'revoked': ['vincent-van-gogh'], 'delta_sha256': 'a'*64})
    ui.store().activate_demo(request, 'test reviewer', 'automated UI fixture', acknowledged=True)
    page.run()
    assert page.selectbox[0].value == ui.store().snapshot()['active']
    page.button[0].click().run()
    assert not page.exception
    assert calls == ['original', ui.store().snapshot()['active']]
    entry = ui.store().snapshot()['generations'][-1]
    assert entry['verification'] == 'UNVERIFIED'
    assert entry['activation_mode'] == 'demo_unverified'
    assert 'image' not in entry


def test_login_accepts_unicode_password_and_blocks_pages(ui, monkeypatch):
    from streamlit.testing.v1 import AppTest
    password = 'demo-चाबी-123456'
    monkeypatch.setenv('UNLEARNING_PASSWORD', password)
    app = AppTest.from_string('from app.runtime_ui import main\nmain()').run()
    assert not app.selectbox
    app.text_input[0].set_value('wrong')
    app.button[0].click().run()
    assert app.error
    app.text_input[0].set_value(password)
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state['authenticated'] is True
