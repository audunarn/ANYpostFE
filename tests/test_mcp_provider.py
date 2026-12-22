from pathlib import Path

import numpy as np
import pytest

from anypostfe import open_results, write_results
from anypostfe.mcp_provider import provider

FIELD = {"path": "tiny.h5", "quantity": "stress", "component": "x"}


def _capsule():
    n = 5
    return dict(
        schema="anysolver.recovery_capsule", version=1, runtime="anysolver-results/1",
        model_identity="m1", mesh_identity="mesh1", solver_identity={"source": "fixture"},
        geometry={"positions": np.zeros((n, 3)), "node_ids": np.arange(n)}, patterns=("p",),
        coefficients=np.array([[1.], [2.], [0.]]),
        cases=({"case_id": "a", "status": "completed", "certified": True, "route": "stored"},
               {"case_id": "b", "status": "completed", "certified": True, "route": "stored"},
               {"case_id": "failed", "status": "failed", "certified": False, "route": "failed"}),
        descriptors=({"key": "sx", "quantity_id": "stress", "component": "x", "location": "node",
                      "unit": "Pa", "basis": "global", "sampling": "node", "availability": "stored"},),
        associations={"sx": np.array([10, 11, 12, 13, 14])}, responses={}, derived={},
        stored={"sx": {"case_indices": np.array([0, 1, 2]),
                       "values": np.array([[1., 2., -3., 4., 5.], [1., 1., 4., 2., 7.], [99.] * 5])}})


@pytest.fixture
def session(tmp_path):
    write_results(tmp_path / "tiny.h5", _capsule())

    def resolve_read(path):
        return tmp_path / path

    made = provider().open({"resolve_read": resolve_read, "resolve_write": resolve_read})
    yield made
    made.close()


def test_summary_and_cases_page(session):
    summary = session.call("summary", {"path": "tiny.h5"})
    assert summary["case_status"] == {"completed": 2, "failed": 1}
    assert summary["quantities"]["items"][0]["unit"] == "Pa"
    page = session.call("cases", {"path": "tiny.h5", "limit": 1, "offset": 1})
    assert page["total"] == 3 and [item["case_id"] for item in page["items"]] == ["b"]


def test_field_matches_the_reader(session, tmp_path):
    with open_results(tmp_path / "tiny.h5") as reader:
        direct = reader.read_field("a", "stress", "x")
    page = session.call("read_field", FIELD | {"case_id": "a", "limit": 2, "offset": 1})
    assert page["total"] == 5 and page["unit"] == "Pa"
    assert [row["value"] for row in page["rows"]] == list(direct[1:3])
    chosen = session.call("read_field", FIELD | {"case_id": "a", "ids": [14, 99]})
    assert chosen["rows"] == [{"row": 4, "id": 14, "value": 5.0}] and chosen["ids_not_found"] == [99]


def test_extremes_and_envelope(session):
    extremes = session.call("extremes", FIELD | {"case_id": "a"})
    assert (extremes["max"]["value"], extremes["max"]["id"]) == (5.0, 14)
    assert (extremes["min"]["value"], extremes["min"]["id"]) == (-3.0, 12)
    envelope = session.call("envelope", FIELD | {"limit": 2})
    assert envelope["overall_max"] == {"value": 7.0, "case_id": "b", "row": 4, "id": 14}
    assert envelope["overall_min"] == {"value": -3.0, "case_id": "a", "row": 2, "id": 12}
    assert envelope["failed_case_ids"] == ["failed"] and envelope["total"] == 5 and len(envelope["rows"]) == 2


@pytest.mark.parametrize(("name", "arguments", "code"), [
    ("read_field", FIELD | {"case_id": "failed"}, "FAILED_CASE"),
    ("read_field", FIELD | {"case_id": "none"}, "UNKNOWN_CASE"),
    ("read_field", FIELD | {"case_id": "a", "component": "zz"}, "UNKNOWN_QUANTITY"),
    ("envelope", FIELD | {"strict_failed": True}, "FAILED_CASE"),
    ("summary", {"path": "tiny.h5", "no_such_argument": 1}, "BAD_ARGUMENTS"),
    ("cases", {"path": "tiny.h5", "limit": True}, "BAD_ARGUMENTS"),
])
def test_refusals(session, name, arguments, code):
    with pytest.raises(Exception) as caught:
        session.call(name, arguments)
    assert caught.value.code == code


def test_external_link_is_refused_for_legacy_files(session, tmp_path):
    import h5py

    with h5py.File(tmp_path / "other.h5", "w") as handle:
        handle.create_dataset("values", data=np.ones((1, 2)))
    with h5py.File(tmp_path / "legacy.h5", "w") as handle:
        handle.attrs.update(schema="anyfem.result", version=1, complete=True, model_hash="m", mesh_hash="n")
        handle.create_group("fields/u")["values"] = h5py.ExternalLink("other.h5", "values")
    with pytest.raises(Exception) as caught:
        session.call("summary", {"path": "legacy.h5"})
    assert caught.value.code == "EXTERNAL_DATA"


def test_conforms():
    pytest.importorskip("anymcp")
    from anymcp.check import check_target

    assert check_target("results", "anypostfe.mcp_provider:provider") == []
