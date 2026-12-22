"""Large legacy results are read in few library calls, with unchanged values."""
import json

import h5py
import numpy as np
import pytest

import anypostfe.legacy as legacy
from anypostfe import open_results
from anypostfe.errors import CancelledError
from anypostfe.provider import reduce_samples
from test_legacy import legacy_fixture


def history_file(path, values):
    legacy_fixture(path)
    with h5py.File(path, 'a') as handle:
        handle.create_group('histories').create_dataset('response', data=values)
    return path


def count_reads(monkeypatch):
    calls = []
    original = h5py.Dataset.__getitem__

    def read(self, args, *rest, **options):
        if self.name == '/histories/response':
            calls.append(args)
        return original(self, args, *rest, **options)

    monkeypatch.setattr(h5py.Dataset, '__getitem__', read)
    return calls


def test_repeated_metadata_text_is_decoded_once_and_never_shared(tmp_path, monkeypatch):
    path = tmp_path / 'repeated.h5'
    legacy_fixture(path)
    text = json.dumps({'marker': 'repeated-provenance', 'rows': [1, 2, 3]})
    with h5py.File(path, 'a') as handle:
        for name in ('second', 'third'):
            handle.copy('fields/stress', handle['fields'], name=name)
            handle['fields'][name].attrs['key'] = name
        for group in handle['fields'].values():
            group.attrs['provenance'] = text
    decoded = []
    original = json.loads

    def loads(value, *args, **options):
        if value == text:
            decoded.append(value)
        return original(value, *args, **options)

    monkeypatch.setattr(legacy.json, 'loads', loads)
    with open_results(path) as reader:
        assert len(decoded) == 1
        record = lambda name: next(d for d in reader.metadata()['original_descriptors'] if d['key'] == name)
        first = record('second')
        first['provenance']['rows'].append(4)
        first['provenance']['marker'] = 'changed'
        records = {d['quantity_id']: d for d in reader.components()}
        records['second']['provenance']['rows'].append(4)
        assert records['third']['provenance']['rows'] == [1, 2, 3]
        for summary in (reader.metadata(), reader.metadata_summary()):
            fields = {d['key']: d for d in summary['original_descriptors']}
            fields['second']['provenance']['rows'].append(4)
            assert fields['third']['provenance']['rows'] == [1, 2, 3]
        for name in ('stress', 'second', 'third'):
            again = record(name)['provenance']
            assert again == {'marker': 'repeated-provenance', 'rows': [1, 2, 3]}


def test_equal_text_of_two_attributes_stays_two_objects(tmp_path):
    path = tmp_path / 'equal.h5'
    legacy_fixture(path)
    with h5py.File(path, 'a') as handle:
        handle['fields/stress'].attrs.update(notes='[]', remarks='[]')
    with open_results(path) as reader:
        for record in (reader.components()[0], reader.metadata()['original_descriptors'][0]):
            record['notes'].append('x')
            assert record['remarks'] == []


@pytest.mark.parametrize('shape', [(300,), (300, 3)])
@pytest.mark.parametrize('selection', [
    None, slice(None), slice(10, 250), slice(3, 290, 7), slice(None, None, -1), slice(280, 5, -3),
    slice(5, 5), slice(0, None, 2**128), [17], [0, 1, 2, 3, 200, 201, 5, 5, 6, 299], [9, 8, 7], [],
])
def test_history_selection_matches_numpy_bit_for_bit(tmp_path, monkeypatch, shape, selection):
    values = np.random.default_rng(3).normal(size=shape)
    values.reshape(-1)[[0, 8, 200]] = [-0., np.nan, np.inf]
    path = history_file(tmp_path / 'history.h5', values)
    monkeypatch.setattr(legacy, 'CHUNK_BYTES', 40 * values[0].nbytes)  # several blocks
    index = slice(None) if selection is None else selection
    expected = values[np.asarray(index, dtype=int) if isinstance(index, list) else index]
    with open_results(path) as reader:
        actual = reader.read_history('response', selection)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()
    assert not actual.flags.writeable


@pytest.mark.parametrize('selection,most', [(None, 1), (slice(0, 20000, 2), 1), (list(range(5000)), 1)])
def test_long_history_is_not_read_row_by_row(tmp_path, monkeypatch, selection, most):
    path = history_file(tmp_path / 'long.h5', np.arange(20000.))
    calls = count_reads(monkeypatch)
    with open_results(path) as reader:
        reader.read_history('response', selection)
    assert len(calls) <= most


def test_single_rows_are_read_by_index(tmp_path, monkeypatch):
    path = history_file(tmp_path / 'reverse.h5', np.arange(50.))
    calls = count_reads(monkeypatch)
    with open_results(path) as reader:
        reader.read_history('response', slice(None, None, -1))
    assert calls == list(range(49, -1, -1))


def test_history_blocks_stay_within_a_chunk_and_check_cancellation(tmp_path, monkeypatch):
    path = history_file(tmp_path / 'chunks.h5', np.arange(1000.))
    monkeypatch.setattr(legacy, 'CHUNK_BYTES', 800)
    calls = count_reads(monkeypatch)
    with open_results(path) as reader:
        reader.read_history('response')
        assert [rows.stop - rows.start for rows in calls] == [100] * 10

        class Token:
            def is_set(self):
                return len(calls) >= 13

        with pytest.raises(CancelledError):
            reader.read_history('response', cancel_event=Token())
        assert len(calls) == 13


@pytest.mark.parametrize('policy', ['propagate', 'omit'])
def test_max_abs_of_blocks_with_missing_samples_matches_each_row(policy):
    rng = np.random.default_rng(11)
    values = rng.integers(-3, 4, size=(400, 5)).astype(float)  # many equal magnitudes
    values[rng.random(values.shape) < .25] = np.nan
    values[0] = np.nan
    values[1] = [-0., 0., -0., 0., np.nan]
    values[2] = [-2., 2., np.nan, 2., -2.]
    values[3] = [np.inf, -np.inf, np.nan, 1., 2.]
    rows = np.concatenate([reduce_samples(row[None], 'max_abs', nan_policy=policy) for row in values])
    together = reduce_samples(values, 'max_abs', nan_policy=policy)
    assert np.array_equal(np.isnan(together), np.isnan(rows))
    present = ~np.isnan(rows)
    assert together[present].tobytes() == rows[present].tobytes()


def test_scratch_for_finding_runs_does_not_grow_with_the_selection():
    import tracemalloc
    indices = np.zeros(400_000, dtype=np.int64)
    blocks = legacy.LegacyResultsReader._row_blocks(indices, 1)
    tracemalloc.start()
    try:
        assert next(blocks) == (0, slice(0, 1))
        assert sum(1 for _ in zip(range(20_000), blocks)) == 20_000
        assert tracemalloc.get_traced_memory()[1] < 1_000_000
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize('extra', [0, 10_000_000])
def test_max_abs_with_missing_samples_stays_within_the_admitted_work(extra):
    import tracemalloc
    values = np.random.default_rng(2).normal(size=(256, 256))
    values[:, 3] = np.nan
    admitted = 1_061_120 + extra
    expected = np.concatenate([reduce_samples(row[None], 'max_abs', nan_policy='omit') for row in values])
    tracemalloc.start()
    try:
        actual = reduce_samples(values, 'max_abs', nan_policy='omit', working_bytes=admitted)
        assert values.nbytes + tracemalloc.get_traced_memory()[1] <= admitted
    finally:
        tracemalloc.stop()
    assert actual.tobytes() == expected.tobytes()


def test_max_abs_does_not_expose_masked_samples():
    values = np.ma.array([[7., 8.], [np.nan, 1.]], mask=[[True, True], [False, False]])
    with np.testing.suppress_warnings() as quiet:
        quiet.filter(UserWarning)
        assert np.isnan(reduce_samples(values, 'max_abs')).all()
        np.testing.assert_array_equal(reduce_samples(values, 'max_abs', nan_policy='omit'), [np.nan, 1.])


def test_distinct_metadata_is_not_kept_twice(tmp_path):
    path = tmp_path / 'distinct.h5'
    legacy_fixture(path)
    with h5py.File(path, 'a') as handle:
        for i in range(3):
            handle.copy('fields/stress', handle['fields'], name=f'f{i}')
            handle[f'fields/f{i}'].attrs['provenance'] = json.dumps({'rows': [i] * 5000})
    with open_results(path) as reader:
        assert sum(map(len, reader._decoded.values())) < 2000
        first, second = (next(d for d in reader.components() if d['quantity_id'] == n) for n in ('f0', 'f1'))
        assert first['provenance']['rows'][0] == 0 and second['provenance']['rows'][0] == 1


def test_descending_rows_need_no_window():
    import tracemalloc
    blocks = legacy.LegacyResultsReader._row_blocks(range(8191, -1, -1), 1)
    tracemalloc.start()
    try:
        assert next(blocks) == (0, slice(8191, 8192)) and sum(1 for _ in blocks) == 8191
        assert tracemalloc.get_traced_memory()[1] < 20_000
    finally:
        tracemalloc.stop()


def test_deeply_nested_metadata_still_opens(tmp_path):
    path = tmp_path / 'nested.h5'
    legacy_fixture(path)
    with h5py.File(path, 'a') as handle:
        handle.copy('fields/stress', handle['fields'], name='again')
        for name in ('stress', 'again'):
            handle[f'fields/{name}'].attrs['provenance'] = '{"rows": ' + '[' * 200 + ']' * 200 + '}'
    original = legacy.marshal.dumps

    def shallow(value):
        if isinstance(value, dict) and 'rows' in value:
            raise ValueError('object too deeply nested to marshal')
        return original(value)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(legacy.marshal, 'dumps', shallow)
        with open_results(path) as reader:
            first, second = (next(d for d in reader.components() if d['quantity_id'] == n) for n in ('stress', 'again'))
            assert first['provenance'] == second['provenance'] and first['provenance'] is not second['provenance']
