import copy
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from sqlalchemy import text

from verifiable_unlearning.runtime import RuntimeStore, validate_evaluation
from verifiable_unlearning.evaluation.metrics import mean_cosine_similarity, frechet_distance, kernel_inception_distance


@pytest.fixture
def store(tmp_path):
    value = RuntimeStore(tmp_path / 'runtime.db', {'monet': 'Monet', 'dali': 'Dali'})
    yield value
    value.engine.dispose()


def test_concurrent_requests_are_serialized(store):
    def submit(i):
        try:
            store.submit('monet', True, f'user-{i}', 'request')
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(submit, range(8))) == 1
    assert len(store.snapshot()['requests']) == 1
    assert store.audit_valid(store.snapshot())


def test_identity_does_not_change_with_artifact_location_or_timing(store):
    artifact = {'revoked': ['monet'], 'delta_sha256': 'a'*64, 'delta_path': '/old', 'seconds': 1}
    request = store.submit('monet', True, 'user', 'request')
    store.candidate(request, artifact)
    first = store.snapshot()['requests'][-1]['candidate']
    store.review(request, False, 'reviewer', 'retry later')
    request = store.submit('monet', True, 'user', 'retry')
    store.candidate(request, {**artifact, 'delta_path': '/new', 'seconds': 100})
    assert store.snapshot()['requests'][-1]['candidate'] == first
    assert len(store.snapshot()['versions']) == 2
    assert store.snapshot()['versions'][first]['delta_path'] == '/new'


def test_corrupt_audit_blocks_mutation(store):
    store.submit('monet', True, 'user', 'reason')
    state = store.snapshot()
    state['events'][0]['actor'] = 'tampered'
    with store.engine.begin() as conn:
        conn.execute(text('UPDATE deployment_state SET body=:body'), {'body': json.dumps(state)})
    with pytest.raises(ValueError, match='Audit chain'):
        store.snapshot()
    with pytest.raises(ValueError, match='Audit chain'):
        store.bind_original('a'*64, 'b'*64)


@pytest.mark.parametrize('bad', [None, [], 'text', 5, {'flags': None}, {'metrics': True}])
def test_malformed_reports_produce_validation_error(bad):
    with pytest.raises(ValueError):
        validate_evaluation(bad, {'id': 'candidate', 'delta_sha256': 'a'*64})


def test_boolean_or_nan_metrics_cannot_authorize_promotion():
    dims = ['target_removal', 'retention', 'content', 'quality', 'residual_information']
    valid = {'candidate_id': 'c', 'delta_sha256': 'a'*64, 'level': 'PARTIAL',
             'flags': dict.fromkeys(dims, True), 'sample_counts': dict.fromkeys(dims, 20),
             'metrics': {d: {'fixture': 0.5} for d in dims}}
    for value in [True, float('nan'), float('inf'), '0.5']:
        report = copy.deepcopy(valid)
        report['metrics']['quality']['fixture'] = value
        with pytest.raises(ValueError, match='finite numbers'):
            validate_evaluation(report, {'id': 'c', 'delta_sha256': 'a'*64})
    assert validate_evaluation(valid, {'id': 'c', 'delta_sha256': 'a'*64})['provenance'].startswith('reviewer_supplied')


def test_metric_edge_cases_do_not_return_silent_nan():
    for value in [np.empty((0, 2)), np.array([[float('nan'), 1]])]:
        with pytest.raises(ValueError):
            mean_cosine_similarity(value, value)
    single = mean_cosine_similarity(np.array([[1, 0]]), np.array([[1, 0]]))
    assert single.value == 1 and single.uncertainty is None
    assert frechet_distance(np.array([[0], [1], [2]]), np.array([[0], [1], [2]])).value == pytest.approx(0)
    with pytest.raises(ValueError):
        kernel_inception_distance(np.ones((2, 2)), np.ones((2, 2)), subset_size=0)
