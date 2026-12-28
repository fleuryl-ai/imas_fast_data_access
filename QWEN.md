# QWEN.md — imas_fast_data_access

## Project overview

Serializes a list of IMAS HDF5 URIs (`imas:hdf5?path=.../run/0`, `master.h5` +
external links to IDS files) into a single Blosc/LZ4 Zarr store in CSR format, then
serves fast AoS reads from it. Implemented in `imas_zarr_cache.py` (`serialize_uris_to_zarr`,
`FastImasZarrReader`, `resolve_ids_name`), exposed via the `imas-zarr-serialize` CLI
(`cli.py`) and validated against the real WEST shot 54924 (42 IDS, 1922 datasets).

**Dependencies:** Python 3, `h5py`, `numpy<2`, `zarr>=2.18,<3`, `numcodecs`
(zarr 2.x API only; numpy<2 keeps the node's pandas/scipy working). Tests use `pytest`.

## Scenario (primary use case)

1. **Pre-serialize** once: `serialize_uris_to_zarr(uris, zarr_root_path, ids_by_uri={...})`
   or `imas-z-zarr-serialize uris.txt` (one URI per line, optional `| ids1,ids2`
   per-line filter; `--ids` is the global default, `--force` reserializes).
   Idempotent: an URI already present with the same IDS filter is skipped
   (`[SKIP]`); a different filter (or `--force`) deletes and reserializes the
   shot group. The effective filter is stored in `shot_group.attrs["ids_filter"]`.
2. **Read** by tensor name, IDS base name and occurrence:

```python
reader.read(uri, "magnetics", "flux_loop[]&flux&data", flux_loop=4)
reader.read(uri, "magnetics", "flux_loop[]&flux&data", occurrence=1, flux_loop=4)  # magnetics_1
reader.read(uri, "calorimetry", "group[]&component[]&power&data", group=2)        # all components of group[2]
```

`occurrence=0` → base IDS name, `occurrence=N` → `<base>_<N>` (via `resolve_ids_name`,
which also strips an existing `_N` suffix from `ids_name`). Omitting an AoS kwarg
concatenates all leaves under the given prefix. Text datasets (`dtype=object`) are
skipped at serialization.

## Smart cache (lazy serialization + size limit)

`FastImasZarrReader(zarr_root_path, auto_serialize=True, max_cache_bytes=1 GiB)`:

- On `KeyError` in `read()` (store absent, URI or IDS not serialized), it
  serializes **only the resolved IDS** via `serialize_uris_to_zarr(..., additive=True)`
  (filter union, never deletes the shot group) and retries once; a genuinely
  missing tensor re-raises the original `KeyError`. `auto_serialize=False`
  restores strict behavior.
- After each serialization, if the total store size exceeds `max_cache_bytes`,
  `_evict_lru()` deletes the least-recently-used shot groups (`last_accessed`
  attrs, throttled to once/second per URI in `_touch`). The just-read/serialized
  URI is protected; a single over-limit URI is kept with a warning.
- `serialize_uris_to_zarr` accepts `additive` and `max_cache_bytes` (default
  `None` = no limit); CLI `--max-cache TAILLE` (`parse_size`: `2GB`, `512MiB`).

## Building and running

```bash
pip install -e .
python scripts/inspect_master.py           # 42 IDS / 1922 datasets + representative tensors
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -v   # 38 tests on the real shot
python benchmarks/bench_real_shot.py       # serialization + 100 random reads + disk usage
imas-zarr-serialize uris.txt --ids magnetics,calorimetry --max-cache 2GB
```

`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` is required on this node: `pytest-qt` is
installed without Qt and breaks collection before `pytest.ini` is loaded.

## Development conventions

- Preserve the error taxonomy: `ValueError` (bad URI, unknown AoS kwarg, negative
  occurrence, `/` in tensor name), `KeyError` (tensor not serialized), `IndexError`
  (AoS index out of bounds). Do not silently default unknown inputs.
- `h5py` `File.visititems()` does not descend into external links — iterate per
  IDS group. Scalar 0-dim datasets need `[()]`, not `[:]`.
- README/QWEN.md are French; keep tables/contract in sync with API changes.
