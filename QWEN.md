# QWEN.md — imas_fast_data_access

## Project overview

Minimal Python API for reading a single IMAS signal from an HDF5 IDS file, referenced
through a run directory's `master.h5`. The intended surface is one function, `read()`
in `reader.py`, which resolves the external link for an IDS, reads the signal's real
shape from its `&data_SHAPE` dataset, and returns only the valid slice of `&data`
(stripping HDF5 padding). It is a fast-access layer for plotting / quick inspection —
not a full IMAS HLI replacement.

**Dependencies:** Python 3, `h5py`, `numpy`. Tests use `pytest`.

## Current state (verify before assuming)

As of the first commit (`1e809f6`, 2026-12-18), **only `README.md` is tracked**.
`reader.py` and `tests/` are described in the README but do not exist yet — do not
assume an implementation, file layout, or passing test suite. The real-data example
under `/Imas_public/public/imasdb/west/3/54924/` is not present on this host; synthetic
HDF5 fixtures are the only runnable test input here.

## API (spec, from README.md)

```python
from reader import read

data = read(uri, IDS_name, signal_name, AOS_indices)
```

| Argument | Type | Description |
|---|---|---|
| `uri` | `str` | `imas:hdf5?path=/path/to/run/0` — opens `{path}/master.h5`, then follows the external link to the IDS file. |
| `IDS_name` | `str` | IDS name, matching the external link in `master.h5` (e.g. `calorimetry`, `magnetics`, `ece`). |
| `signal_name` | `str` | Full signal path; AOS levels separated by `&` and suffixed `[]` (e.g. `group[]&component[]&power`, `bpol_probe[]&field`). |
| `AOS_indices` | `list[int]` | One index per `[]` level in `signal_name` (e.g. `[0, 0]`, `[0]`). |

**Return:** `numpy.ndarray` with only the valid slice.

- Real shape is read from `{IDS_name}/{signal_name}&data_SHAPE` at `AOS_indices`,
  then the array is extracted from `{IDS_name}/{signal_name}&data`.
- Empty signal (any `data_SHAPE` dimension `<= 0`): return an empty array of the
  indicated shape and log an `INFO` message.

**Errors**

- `ValueError` — invalid URI, missing `path` parameter, invalid IDS/signal name,
  negative indices, or AOS index count inconsistent with the number of `[]` levels.
- `FileNotFoundError` — `master.h5` not found.
- `KeyError` — IDS absent from `master.h5`, or `data_SHAPE` dataset missing.
- `IndexError` — AOS index out of bounds w.r.t. the corresponding level's `AOS_SHAPE` dataset.

## Building and running

No build step. The module is a plain importable `reader.py` (no package, no
`pyproject.toml`/`setup.py` yet — add one only when the project grows beyond a
single module).

```bash
python -m pytest tests -v   # README-specified test command
```

Tests cover both real IMAS data (skipped when the file is absent) and synthetic
HDF5 files. On hosts without `/Imas_public`, only the synthetic tests can run.

## Development conventions

- Single-purpose module: keep `reader.py` free of unrelated functionality; the API
  surface is one function until a second use case appears.
- Preserve the documented error taxonomy above — callers may distinguish
  `ValueError`/`FileNotFoundError`/`KeyError`/`IndexError` deliberately.
- When implementing, validate at the boundary (URI parsing, name/index shape) and
  fail before opening files where possible.
- README is in French; keep its tables/contract in sync with any API change.
