"""MCP provider for ANYpostFE result archives (domain ``results``).

Exposes read-only operations on native ``anypost.results`` and ``anyfem.result``
HDF5 archives: quantities, cases, field values, extremes and envelopes. Values
are aggregated or paged; a whole field is never returned.

The module is transport-neutral data: it imports no MCP, host or LLM package.
Every archive is opened for one call and closed again, so no file stays locked.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from importlib import metadata
from math import isfinite

__all__ = ["provider"]

_PATH = {"type": "string", "description": "result archive (.h5), inside an allowed folder"}
_CASE = {"type": "string", "description": "case_id, as listed by results.cases"}
_QUANTITY = {"type": "string", "description": "quantity id, as listed by results.summary"}
_COMPONENT = {"type": "string", "description": "component, as listed by results.summary"}
_IDS = {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 500,
        "description": "node or element ids (see the quantity's location); omit for all"}
_LIMIT = {"type": "integer", "minimum": 1, "maximum": 500, "description": "page size, default 50"}
_OFFSET = {"type": "integer", "minimum": 0, "description": "first item of the page, default 0"}


def _operation(name, summary, properties, required):
    return {"name": name, "summary": summary, "effect": "read",
            "input_schema": {"type": "object", "additionalProperties": False,
                             "properties": properties, "required": list(required)}}


_OPERATIONS = (
    _operation("summary", "Open an archive: identities, case status counts and stored quantities with units (paged)",
               {"path": _PATH, "case_id": {"type": "string", "description": "report availability for this case"},
                "limit": _LIMIT, "offset": _OFFSET}, ["path"]),
    _operation("cases", "List the cases of an archive with status and certification (paged)",
               {"path": _PATH, "limit": _LIMIT, "offset": _OFFSET}, ["path"]),
    _operation("read_field", "Values of one quantity component in one case, by id or paged",
               {"path": _PATH, "case_id": _CASE, "quantity": _QUANTITY, "component": _COMPONENT,
                "ids": _IDS, "limit": _LIMIT, "offset": _OFFSET},
               ["path", "case_id", "quantity", "component"]),
    _operation("extremes", "Minimum, maximum and largest magnitude of a field in one case, and where",
               {"path": _PATH, "case_id": _CASE, "quantity": _QUANTITY, "component": _COMPONENT, "ids": _IDS},
               ["path", "case_id", "quantity", "component"]),
    _operation("envelope", "Envelope over cases: overall extremes and paged min/max per row with governing case",
               {"path": _PATH, "quantity": _QUANTITY, "component": _COMPONENT,
                "case_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                             "description": "cases to include; omit for all"},
                "strict_failed": {"type": "boolean",
                                  "description": "refuse if a chosen case failed; default false (excluded and listed)"},
                "ids": _IDS, "limit": _LIMIT, "offset": _OFFSET},
               ["path", "quantity", "component"]),
)

_GUIDE = (
    "Read-only results from ANYfeSolver/ANYfem HDF5 archives. Start with results.summary (quantities, "
    "components, units, basis, location) and results.cases. Then results.extremes or results.envelope; use "
    "results.read_field with ids for particular nodes/elements. Every value is in the unit and basis of its "
    "quantity. 'row' is the native sample row; an element may have several rows (samples). Failed cases are "
    "refused or listed, never read. A value of null is a missing-entity marker of an anyfem.result file, "
    "unless the row has 'infinite'; extremes and envelopes over infinite values are refused. A legacy field "
    "on frames of its own has case ids field:<quantity>:<n>; one stored on only some frames of the file "
    "lists its case_ids in results.summary, and the default envelope uses them. "
    "Reconstructed fields need the optional ANYfeSolver-results runtime."
)


class Refusal(Exception):
    def __init__(self, code, message, *, path=None, details=None):
        super().__init__(message)
        self.code, self.path, self.details = code, path, dict(details or {})


_TYPES = {"string": str, "integer": int, "boolean": bool, "array": (list, tuple)}


def _check(name, value, schema):
    kind = schema["type"]
    if not isinstance(value, _TYPES[kind]) or (kind == "integer" and isinstance(value, bool)):
        raise Refusal("BAD_ARGUMENTS", f"{name} must be of type {kind}", path=f"$.{name}")
    if kind == "integer" and (value < schema.get("minimum", value) or value > schema.get("maximum", value)):
        raise Refusal("BAD_ARGUMENTS", f"{name} is out of range", path=f"$.{name}")
    if kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            raise Refusal("BAD_ARGUMENTS", f"{name} has a wrong number of items", path=f"$.{name}")
        for item in value:
            _check(name, item, schema["items"])


def _arguments(operation, arguments):
    schema = next((item["input_schema"] for item in _OPERATIONS if item["name"] == operation), None)
    if schema is None:
        raise Refusal("UNKNOWN_OPERATION", f"no operation {operation!r}")
    if not isinstance(arguments, Mapping):
        raise Refusal("BAD_ARGUMENTS", "arguments must be an object")
    unknown = sorted(set(arguments) - set(schema["properties"]))
    missing = sorted(set(schema["required"]) - set(arguments))
    if unknown or missing:
        raise Refusal("BAD_ARGUMENTS", f"unknown arguments {unknown}; missing arguments {missing}")
    for name, value in arguments.items():
        _check(name, value, schema["properties"][name])
    return dict(arguments)


def _number(value):
    value = float(value)
    return value if isfinite(value) else None


def _value(value):
    """A row's value; infinity is a result, not a missing entity, and is named."""

    value = float(value)
    if value in (float("inf"), float("-inf")):
        return {"value": None, "infinite": "+inf" if value > 0 else "-inf"}
    return {"value": _number(value)}


def _refuse_infinite(values, **details):
    import numpy as np

    count = int(np.isinf(values).sum())
    if count:
        raise Refusal("INFINITE_VALUES", f"{count} value(s) are infinite; an extreme over them is not reported; "
                      "see them with results.read_field, or choose ids without them",
                      details={"count": count, **details})


def _scoped_cases(reader):
    """Legacy fields on frames of their own: ``{case_id: quantity_id}``."""

    return {case_id: d["quantity_id"] for d in reader.components() if d.get("frame_axis") == "quantity"
            for case_id in d["case_ids"]}


def _own_case_ids(descriptor, roots):
    """The case ids of a legacy field that does not cover exactly the root frames, else None."""

    if "frame_axis" not in descriptor:
        return None
    if descriptor["frame_axis"] == "quantity":
        return list(descriptor["case_ids"])
    ids = descriptor["case_ids"]
    return sorted(ids, key=int) if len(ids) < roots else None


def _page(items, limit, offset):
    return {"total": len(items), "offset": offset}, items[offset:offset + limit]


def _refuse_external_data(path):
    """Refuse any HDF5 link or dataset that would read another file."""

    import h5py

    try:
        with h5py.File(path, "r") as handle:
            seen = set()
            pending = [handle]
            while pending:
                group = pending.pop()
                address = h5py.h5o.get_info(group.id).addr
                if address in seen:
                    continue
                seen.add(address)
                for name in group:
                    if not isinstance(group.get(name, getlink=True), h5py.HardLink):
                        raise Refusal("EXTERNAL_DATA", "the archive contains external or soft HDF5 links")
                    item = group[name]
                    if isinstance(item, h5py.Group):
                        pending.append(item)
                    elif isinstance(item, h5py.Dataset) and (item.is_virtual or item.external):
                        raise Refusal("EXTERNAL_DATA", "the archive contains virtual or externally stored datasets")
    except OSError as error:
        raise Refusal("INVALID_ARCHIVE", f"cannot read the file as HDF5: {error}") from error


class _Session:
    def __init__(self, context):
        self._resolve = context["resolve_read"]

    def close(self):
        """Nothing to close: readers are closed at the end of each call."""

    def call(self, name, arguments):
        made = _arguments(name, arguments)
        return getattr(self, "_" + name)(**made)

    @contextmanager
    def _reader(self, path):
        target = self._resolve(path)
        _refuse_external_data(target)
        from .archive import open_results
        from . import errors

        codes = (  # most specific first
            (errors.UnknownCaseError, "UNKNOWN_CASE"),
            (errors.IdentityError, "IDENTITY_MISMATCH"),
            (errors.ValidationError, "INVALID_ARCHIVE"),
            (errors.FailedCaseError, "FAILED_CASE"),
            (errors.UnavailableFieldError, "UNAVAILABLE_FIELD"),
            (errors.RuntimeDependencyError, "RUNTIME_UNAVAILABLE"),
            (errors.WorkingSetError, "TOO_LARGE"),
            (errors.RecoveryError, "RECOVERY_FAILED"),
            (errors.ResultsError, "RESULTS_ERROR"),
        )
        try:
            with open_results(target) as reader:
                yield reader
        except errors.ResultsError as error:
            code = next(code for kind, code in codes if isinstance(error, kind))
            raise Refusal(code, str(error)) from error

    @staticmethod
    def _descriptor(reader, quantity, component):
        known = reader.components(quantity)
        for item in known:
            if item["component"] == component:
                return item
        names = sorted({f"{d['quantity_id']}/{d['component']}" for d in (known or reader.components())})
        raise Refusal("UNKNOWN_QUANTITY", f"no quantity/component {quantity!r}/{component!r}",
                      details={"available": names[:50], "total": len(names)})

    @staticmethod
    def _associations(reader, quantity, component, ids):
        """Association table (or None), matching row indices and ids not present."""

        import numpy as np
        from .errors import UnavailableFieldError

        try:
            table = np.asarray(reader.associations(quantity, component))
        except UnavailableFieldError:
            if ids is not None:
                raise
            return None, None, []
        entity = table if table.ndim == 1 else table[:, 0]
        if ids is None:
            return table, None, []
        if entity.dtype.kind not in "iu":
            raise Refusal("INVALID_ARCHIVE", "the association ids are not integers")
        # In the ids' own type: numpy would compare a mixed list as floats.
        span = np.iinfo(entity.dtype)
        wanted = np.array([i for i in ids if span.min <= i <= span.max], dtype=entity.dtype)
        rows = np.flatnonzero(np.isin(entity, wanted))
        present = {int(value) for value in entity[rows]}
        return table, rows, sorted(set(ids) - present)

    @staticmethod
    def _where(table, row):
        if table is None:
            return {"row": int(row), "id": None}
        if table.ndim == 1:
            return {"row": int(row), "id": int(table[row])}
        return {"row": int(row), "id": int(table[row, 0]), "sample": [int(v) for v in table[row, 1:]]}

    @staticmethod
    def _field_header(descriptor):
        return {"quantity": descriptor["quantity_id"], "component": descriptor["component"],
                "unit": str(descriptor["unit"]), "basis": str(descriptor["basis"]),
                "id_kind": str(descriptor["location"])}

    def _summary(self, path, case_id=None, limit=50, offset=0):
        with self._reader(path) as reader:
            cases = [*reader.case_summaries(), *(reader.case_metadata(item) for item in _scoped_cases(reader))]
            if case_id is None:
                components = reader.components()
            else:
                components = reader.case_components(case_id)
            header, shown = _page(components, limit, offset)
            roots = len(reader.case_summaries())
            return {
                "model_identity": reader.model_identity,
                "mesh_identity": reader.mesh_identity,
                "runtime": reader.diagnostics["runtime"],
                "cases": len(cases),
                "case_status": dict(Counter(str(case["status"]) for case in cases)),
                "case_id": case_id,
                "quantities": header | {"items": [
                    {"quantity": d["quantity_id"], "component": d["component"], "location": str(d["location"]),
                     "unit": str(d["unit"]), "basis": str(d["basis"]), "sampling": str(d["sampling"]),
                     "availability": d["availability"]} | self._own_cases(d, roots) for d in shown]},
            }

    @staticmethod
    def _own_cases(descriptor, roots):
        ids = _own_case_ids(descriptor, roots)
        return {} if ids is None else {"case_count": len(ids), "case_ids": ids[:20]}

    def _cases(self, path, limit=50, offset=0):
        with self._reader(path) as reader:
            own = _scoped_cases(reader)
            header, shown = _page([*reader.case_summaries(), *own], limit, offset)
            items = []
            for case in shown:
                if isinstance(case, str):
                    case = reader.case_metadata(case) | {"quantity": own[case]}
                item = {name: case[name] for name in
                        ("case_id", "status", "certified", "route", "input_index", "frame_index", "quantity")
                        if name in case}
                if case.get("frame") is not None:
                    item["frame"] = _number(case["frame"])
                items.append(item)
            return header | {"items": items}

    def _read_field(self, path, case_id, quantity, component, ids=None, limit=50, offset=0):
        with self._reader(path) as reader:
            descriptor = self._descriptor(reader, quantity, component)
            table, rows, absent = self._associations(reader, quantity, component, ids)
            if table is None:
                values = reader.read_field(case_id, quantity, component)
                total = len(values)
                selected = list(range(total))[offset:offset + limit]
                values = values[offset:offset + limit]
            else:
                total = len(table) if rows is None else len(rows)
                if rows is None:
                    selected = list(range(total))[offset:offset + limit]
                else:
                    selected = [int(v) for v in rows[offset:offset + limit]]
                values = reader.read_field(case_id, quantity, component, selection=selected)
            made = [self._where(table, row) | _value(value) for row, value in zip(selected, values)]
            return self._field_header(descriptor) | {
                "case_id": case_id, "total": total, "offset": offset, "ids_not_found": absent,
                "infinite_in_page": sum("infinite" in row for row in made), "rows": made,
            }

    def _extremes(self, path, case_id, quantity, component, ids=None):
        import numpy as np

        with self._reader(path) as reader:
            descriptor = self._descriptor(reader, quantity, component)
            table, rows, absent = self._associations(reader, quantity, component, ids)
            values = np.asarray(reader.read_field(case_id, quantity, component, selection=rows))
            indices = np.arange(len(values)) if rows is None else rows
            _refuse_infinite(values, case_id=case_id)
            finite = np.flatnonzero(np.isfinite(values))
            if not len(finite):
                raise Refusal("NO_VALUES", "there is no value in the selection", details={"ids_not_found": absent})

            def at(position):
                return {"value": float(values[position])} | self._where(table, indices[position])

            return self._field_header(descriptor) | {
                "case_id": case_id, "count": int(len(finite)), "missing": int(len(values) - len(finite)),
                "ids_not_found": absent,
                "min": at(finite[np.argmin(values[finite])]),
                "max": at(finite[np.argmax(values[finite])]),
                "abs_max": at(finite[np.argmax(np.abs(values[finite]))]),
            }

    def _envelope(self, path, quantity, component, case_ids=None, strict_failed=False, ids=None,
                  limit=50, offset=0):
        import numpy as np

        with self._reader(path) as reader:
            from .legacy import LegacyResultsReader

            descriptor = self._descriptor(reader, quantity, component)
            table, rows, absent = self._associations(reader, quantity, component, ids)
            if rows is not None and not len(rows):
                raise Refusal("NO_VALUES", "none of the ids is in this field", details={"ids_not_found": absent})
            if case_ids is None:
                case_ids = _own_case_ids(descriptor, len(reader.case_summaries()))
            envelope = reader.read_envelope(quantity, component, case_ids=case_ids, selection=rows,
                                            strict_failed=strict_failed)
            total = len(envelope.minimum)
            if not total:
                raise Refusal("NO_VALUES", "the field has no values")
            if isinstance(reader, LegacyResultsReader):
                # NaN marks a missing entity; an envelope would silently skip or keep it.
                for case_id in envelope.admitted_case_ids:
                    values = reader.read_field(case_id, quantity, component, selection=rows)
                    _refuse_infinite(values, case_id=case_id)
                    if not np.isfinite(values).all():
                        raise Refusal("MISSING_VALUES", f"case {case_id!r} has missing values; "
                                      "use results.extremes per case or choose ids that have values")
            _refuse_infinite([envelope.minimum, envelope.maximum])
            indices = np.arange(total) if rows is None else rows

            def row(position):
                return self._where(table, indices[position]) | {
                    "min": float(envelope.minimum[position]), "min_case": str(envelope.min_case_ids[position]),
                    "max": float(envelope.maximum[position]), "max_case": str(envelope.max_case_ids[position])}

            low, high = int(np.argmin(envelope.minimum)), int(np.argmax(envelope.maximum))
            failed = list(envelope.failed_case_ids)
            return self._field_header(descriptor) | {
                "cases_included": len(envelope.admitted_case_ids),
                "failed_cases": len(failed), "failed_case_ids": failed[:20], "strict_failed": strict_failed,
                "ids_not_found": absent,
                "overall_min": {"value": float(envelope.minimum[low]), "case_id": str(envelope.min_case_ids[low])}
                | self._where(table, indices[low]),
                "overall_max": {"value": float(envelope.maximum[high]), "case_id": str(envelope.max_case_ids[high])}
                | self._where(table, indices[high]),
                "total": total, "offset": offset,
                "rows": [row(position) for position in range(offset, min(offset + limit, total))],
            }


def _version():
    try:
        return metadata.version("ANYpostFE")
    except metadata.PackageNotFoundError:
        return "unknown"


class _Provider:
    contract = 1
    domain = "results"
    summary = "Read FE result archives: cases, field values, extremes and envelopes"
    guide = _GUIDE
    operations = _OPERATIONS

    def __init__(self):
        self.version = _version()

    def open(self, context):
        return _Session(context)


def provider():
    """Return the ``results`` domain provider."""

    return _Provider()
