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
    pytest.importorskip("anyxmcp")
    from anyxmcp.check import check_target

    assert check_target("results", "anypostfe.mcp_provider:provider") == []


def _legacy(path, values, *, frames=(0.0, 1.0), own_frames=None, node_ids=None):
    import h5py

    values = np.asarray(values, dtype=float)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(schema="anyfem.result", version=1, complete=True, model_hash="m", mesh_hash="n")
        handle["frames/values"] = np.asarray(frames)
        group = handle.create_group("fields/u")
        group["values"] = values
        group.attrs["location"] = "node"
        if own_frames is not None:
            group.attrs["frames"] = np.asarray(own_frames)
        ids = np.arange(1, values.shape[1] + 1) if node_ids is None else np.asarray(node_ids, dtype=np.int64)
        handle["tables/u_node_ids"] = ids


U = {"path": "legacy.h5", "quantity": "u", "component": "scalar"}


def test_ids_are_matched_exactly(session, tmp_path):
    big = 2**53
    _legacy(tmp_path / "legacy.h5", [[1, 5, 9]] * 2, node_ids=[big, big + 1, 2**63 - 1])
    result = session.call("extremes", U | {"case_id": "0", "ids": [big + 1, 2**63]})
    assert (result["count"], result["max"]["value"], result["ids_not_found"]) == (1, 5.0, [2**63])


def test_infinity_is_reported_and_is_not_missing(session, tmp_path):
    _legacy(tmp_path / "legacy.h5", [[1, np.inf, np.nan], [1, 2, -np.inf]])
    page = session.call("read_field", U | {"case_id": "0"})
    assert [row["value"] for row in page["rows"]] == [1.0, None, None]
    assert page["rows"][1]["infinite"] == "+inf" and "infinite" not in page["rows"][2]
    assert page["infinite_in_page"] == 1
    for name, more in (("extremes", {"case_id": "0"}), ("envelope", {})):
        with pytest.raises(Exception) as caught:
            session.call(name, U | more)
        assert caught.value.code == "INFINITE_VALUES"
    assert session.call("extremes", U | {"case_id": "0", "ids": [1, 3]})["missing"] == 1


def test_cases_of_a_field_with_its_own_frames_are_listed(session, tmp_path):
    _legacy(tmp_path / "legacy.h5", [[1, 2], [3, 4]], own_frames=[2.0, 3.0])
    own = ["field:u:0", "field:u:1"]
    listed = session.call("cases", {"path": "legacy.h5"})
    assert [item["case_id"] for item in listed["items"]] == ["0", "1", *own]
    assert listed["items"][2]["quantity"] == "u"
    summary = session.call("summary", {"path": "legacy.h5"})
    assert summary["cases"] == 4 and summary["quantities"]["items"][0]["case_ids"] == own
    envelope = session.call("envelope", U)
    assert envelope["cases_included"] == 2 and envelope["overall_max"]["case_id"] == own[1]


def test_a_field_on_some_of_the_root_frames_lists_its_cases(session, tmp_path):
    _legacy(tmp_path / "legacy.h5", [[1, 5], [7, 3]], frames=(0.0, 1.0, 2.0), own_frames=[0.0, 2.0])
    item = session.call("summary", {"path": "legacy.h5"})["quantities"]["items"][0]
    assert item["case_ids"] == ["0", "2"] and item["case_count"] == 2
    envelope = session.call("envelope", U)
    assert envelope["cases_included"] == 2
    assert (envelope["overall_max"]["value"], envelope["overall_max"]["case_id"]) == (7.0, "2")
    with pytest.raises(Exception) as caught:
        session.call("envelope", U | {"case_ids": ["0", "1"]})
    assert caught.value.code == "UNAVAILABLE_FIELD"


def test_a_case_of_another_fields_frames_is_unavailable(session, tmp_path):
    import h5py

    _legacy(tmp_path / "legacy.h5", [[1, 2], [3, 4]], frames=(0.0,), own_frames=[2.0, 3.0])
    with h5py.File(tmp_path / "legacy.h5", "a") as handle:
        group = handle.create_group("fields/v")
        group["values"] = np.ones((1, 2))
        group.attrs["location"] = "node"
        group.attrs["frames"] = np.asarray([5.0])
        handle["tables/v_node_ids"] = np.arange(1, 3)
    with pytest.raises(Exception) as caught:
        session.call("envelope", U | {"quantity": "v", "case_ids": ["field:v:0", "field:u:1"]})
    assert caught.value.code == "UNAVAILABLE_FIELD"
