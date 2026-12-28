#!/usr/bin/env python3
"""Benchmark réel sur le choc IMAS 54924 (IDS filtrés).

Mesure :
  1. le temps de sérialisation initiale HDF5 -> Zarr CSR (Blosc/LZ4) ;
  2. le temps moyen (ms) sur 100 lectures aléatoires d'indices AoS, comparé
     entre lecture h5py directe (sans padding) et FastImasZarrReader.read() ;
  3. l'espace disque : somme des fichiers HDF5 des IDS filtrés vs store Zarr.

Périmètre codé en dur : magnetics, calorimetry, core_profiles.

Usage :
    python benchmarks/bench_real_shot.py [--uri URI] [--n-reads 100] [--seed 42]
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np

from imas_zarr_cache import (
    FastImasZarrReader,
    parse_imas_hdf5_uri,
    parse_tensor_name,
    serialize_uris_to_zarr,
)

URI = "imas:hdf5?path=/afs/eufus.eu/user/g/g2lfleur/public/imasdb/west/3/54924/0"
IDS_FILTER = ["magnetics", "calorimetry", "core_profiles"]

# Tenseurs utilisés pour les lectures aléatoires : (clé HDF5, noms AoS)
BENCH_TENSORS = [
    ("magnetics/flux_loop[]&flux&data", ["flux_loop"]),
    ("magnetics/bpol_probe[]&field&data", ["bpol_probe"]),
    ("calorimetry/group[]&component[]&power&data", ["group", "component"]),
    ("core_profiles/profiles_1d[]&grid&rho_tor", ["profiles_1d"]),
]


def _aos_bounds(hf: h5py.File, key: str, level: int, prefix: tuple) -> int:
    """Nombre d'éléments du niveau AoS `level` sous le préfixe `prefix`."""
    tokens = key.split("/", 1)[1].split("&")
    shape_key = f"{key.split('/')[0]}/{'&'.join(tokens[: level + 1])}&AOS_SHAPE"
    if level == 0:
        arr = np.asarray(hf[shape_key][:], dtype=np.int64)
        return int(arr.ravel()[0]) if arr.size == 1 else int(arr.ravel()[0])
    return int(np.asarray(hf[shape_key][prefix], dtype=np.int64).ravel()[0])


def _random_indices(rng: random.Random, hf: h5py.File, key: str, aos_names: List[str]) -> Dict[str, int]:
    indices: Dict[str, int] = {}
    prefix: Tuple[int, ...] = ()
    for level, aos_name in enumerate(aos_names):
        count = _aos_bounds(hf, key, level, prefix)
        idx = rng.randrange(count)
        indices[aos_name] = idx
        prefix += (idx,)
    return indices


def _read_h5py(hf: h5py.File, key: str, indices: Dict[str, int]) -> np.ndarray:
    """Lecture h5py directe sans padding (via *_SHAPE)."""
    tokens = key.split("/", 1)[1].split("&")
    # Seuls les vrais AoS (préfixe avec *_AOS_SHAPE) sont indexés ; les
    # sous-structures statiques (ex: 'grid') ne consomment pas d'indice.
    prefix = tuple(
        indices[tok[:-2] if tok.endswith("[]") else tok]
        for tok in tokens[:-1]
        if f"{key.split('/')[0]}/{'&'.join(tokens[: tokens.index(tok) + 1])}&AOS_SHAPE" in hf
    )
    if f"{key}_SHAPE" in hf:
        dims = tuple(int(x) for x in np.ravel(np.asarray(hf[f"{key}_SHAPE"][:], dtype=np.int64)[prefix]))
        return np.ascontiguousarray(hf[key][prefix + tuple(slice(0, d) for d in dims)])
    return np.ascontiguousarray(hf[key][prefix + (slice(None),)])


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _hdf5_size(uri: str, ids_filter: List[str]) -> int:
    """Somme des tailles des fichiers IDS ciblés (résolus via les liens externes)."""
    master_dir = parse_imas_hdf5_uri(uri)
    total = 0
    with h5py.File(master_dir / "master.h5", "r") as hf:
        for ids_name in ids_filter:
            link = hf.get(ids_name, getlink=True)
            target = link.filename if link is not None else None
            if target:
                total += (master_dir / target).stat().st_size
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark HDF5 direct vs Zarr CSR sur le choc réel 54924.")
    parser.add_argument("--uri", default=URI)
    parser.add_argument("--n-reads", type=int, default=100, help="Nombre de lectures aléatoires (défaut : 100).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zarr-path", default="/tmp/test_imas_cache.zarr")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    zarr_path = Path(args.zarr_path)
    shutil.rmtree(zarr_path, ignore_errors=True)

    # 1. Sérialisation initiale
    t0 = time.perf_counter()
    serialize_uris_to_zarr([args.uri], str(zarr_path), ids_filter=IDS_FILTER)
    t_serialize = time.perf_counter() - t0
    print(f"[SERIALIZE] {t_serialize:.2f} s pour {len(IDS_FILTER)} IDS")

    # 2. 100 lectures aléatoires, h5py direct vs Zarr
    with h5py.File(parse_imas_hdf5_uri(args.uri) / "master.h5", "r") as hf:
        queries = [
            (key, _random_indices(rng, hf, key, aos_names))
            for key, aos_names in BENCH_TENSORS
            for _ in range(max(1, args.n_reads // len(BENCH_TENSORS)))
        ]
        rng.shuffle(queries)

        times_h5py: List[float] = []
        for key, indices in queries:
            t0 = time.perf_counter()
            _read_h5py(hf, key, indices)
            times_h5py.append((time.perf_counter() - t0) * 1000)

        reader = FastImasZarrReader(str(zarr_path))
        times_zarr: List[float] = []
        for key, indices in queries:
            ids_name, name = key.split("/", 1)
            t0 = time.perf_counter()
            reader.read(args.uri, ids_name, name, **indices)
            times_zarr.append((time.perf_counter() - t0) * 1000)

    # 3. Espace disque
    hdf5_bytes = _hdf5_size(args.uri, IDS_FILTER)
    zarr_bytes = _dir_size(zarr_path)

    results = {
        "uri": args.uri,
        "ids_filter": IDS_FILTER,
        "serialize_s": round(t_serialize, 3),
        "n_reads": len(queries),
        "h5py_mean_ms": round(float(np.mean(times_h5py)), 4),
        "zarr_mean_ms": round(float(np.mean(times_zarr)), 4),
        "speedup": round(float(np.mean(times_h5py)) / float(np.mean(times_zarr)), 2),
        "hdf5_bytes": hdf5_bytes,
        "zarr_bytes": zarr_bytes,
        "compression_ratio": round(hdf5_bytes / max(zarr_bytes, 1), 3),
    }

    print(f"\n=== Lectures aléatoires (n={len(queries)}, seed={args.seed}) ===")
    print(f"  h5py direct   : {results['h5py_mean_ms']:.4f} ms en moyenne")
    print(f"  Zarr CSR      : {results['zarr_mean_ms']:.4f} ms en moyenne")
    print(f"  Speedup       : {results['speedup']}x")
    print(f"\n=== Espace disque ({', '.join(IDS_FILTER)}) ===")
    print(f"  HDF5 : {hdf5_bytes / 1e6:.2f} Mo")
    print(f"  Zarr : {zarr_bytes / 1e6:.2f} Mo (ratio {results['compression_ratio']}x)")

    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nRésultats JSON : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
