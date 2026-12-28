#!/usr/bin/env python3
"""Inspection préalable d'un choc IMAS HDF5 (master.h5 + liens externes).

Liste les IDS présents et leurs datasets (forme, dtype, présence des datasets
auxiliaires *_AOS_SHAPE et *_SHAPE), puis identifie automatiquement 2 à 3
tenseurs représentatifs à tester :

- un tenseur à 1 AoS (ex: magnetics/flux_loop[]&flux&data),
- un tenseur à 2+ AoS imbriqués (ex: calorimetry/group[]&component[]&power&data),
- un tenseur sans AoS (0 niveau, ex: magnetics/time),
- un tenseur avec sous-structure statique (token sans *_AOS_SHAPE,
  ex: core_profiles/profiles_1d[]&grid&rho_tor).

Le résultat est affiché et exporté en JSON (--out, défaut : inspection_result.json)
pour être réutilisé par les tests et le benchmark.

Note : File.visititems() ne descend pas dans les liens externes HDF5 ; le
parcours est donc fait groupe IDS par groupe IDS.

Usage :
    python scripts/inspect_master.py [--uri URI] [--out FICHIER_JSON]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

from imas_zarr_cache import parse_imas_hdf5_uri

DEFAULT_URI = "imas:hdf5?path=/afs/eufus.eu/user/g/g2lfleur/public/imasdb/west/3/54924/0"


def _has_shape(hf: h5py.File, key: str) -> bool:
    return f"{key}_SHAPE" in hf


def _has_aos_shape(hf: h5py.File, prefix_key: str) -> bool:
    return f"{prefix_key}&AOS_SHAPE" in hf


def collect_inventory(hf: h5py.File) -> List[Dict]:
    """Inventaire des datasets, parcours groupe IDS par groupe IDS."""
    entries: List[Dict] = []
    for ids_name in sorted(hf.keys()):
        try:
            grp = hf[ids_name]
        except Exception:
            continue
        if not isinstance(grp, h5py.Group):
            continue

        def _visit(rel_name: str, obj, _ids: str = ids_name) -> None:
            if not isinstance(obj, h5py.Dataset):
                return
            full = f"{_ids}/{rel_name}"
            entries.append(
                {
                    "key": full,
                    "ids": _ids,
                    "shape": list(obj.shape),
                    "dtype": str(obj.dtype),
                    "has_shape": _has_shape(hf, full),
                    "has_aos_shape": _has_aos_shape(hf, full),
                }
            )

        grp.visititems(_visit)
    return entries


def _aos_levels(entry: Dict) -> List[str]:
    """Tokens avec suffixe '[]' du chemin de tenseur (hors IDS)."""
    path = entry["key"].split("/", 1)[1]
    return [tok for tok in path.split("&")[:-1] if tok.endswith("[]")]


def _is_true_aos(hf: h5py.File, entry: Dict, level_idx: int) -> bool:
    """Un token est un vrai AoS s'il a un *_AOS_SHAPE au préfixe correspondant."""
    tokens = entry["key"].split("/", 1)[1].split("&")
    prefix = f"{entry['ids']}/{'&'.join(tokens[: level_idx + 1])}"
    return f"{prefix}&AOS_SHAPE" in hf


def _count_true_aos(hf: h5py.File, entry: Dict) -> int:
    levels = _aos_levels(entry)
    return sum(1 for i in range(len(levels)) if _is_true_aos(hf, entry, i))


def _is_text(entry: Dict) -> bool:
    return entry["dtype"] in ("object",) or entry["dtype"].startswith("|S") or entry["dtype"].startswith("<U")


def _pick(entries: List[Dict], predicate, exclude: set) -> Optional[Dict]:
    candidates = []
    for entry in entries:
        if entry["key"] in exclude or _is_text(entry):
            continue
        if entry["key"].endswith("_AOS_SHAPE") or entry["key"].endswith("_SHAPE"):
            continue
        if predicate(entry):
            candidates.append(entry)
    if not candidates:
        return None
    # Préférer les tenseurs de petite taille (tests rapides) ; les entries
    # sont déjà triées par IDS, donc le choix reste déterministe.
    candidates.sort(key=lambda e: int(np.prod(e["shape"])) if e["shape"] else 1)
    return candidates[0]


def select_representatives(hf: h5py.File, entries: List[Dict]) -> Dict[str, Optional[Dict]]:
    """Sélectionne 1 AoS / 2+ AoS / 0 AoS / statique, en favorisant les tenseurs float."""
    def _float_var_leaf(entry: Dict) -> bool:
        return entry["dtype"] == "float64" and entry["has_shape"] and entry["key"].endswith("&data")

    one_aos = _pick(entries, lambda e: _count_true_aos(hf, e) == 1 and _float_var_leaf(e), set())
    chosen = {one_aos["key"]} if one_aos else set()

    multi_aos = _pick(entries, lambda e: _count_true_aos(hf, e) >= 2 and _float_var_leaf(e), chosen)
    if multi_aos:
        chosen.add(multi_aos["key"])

    zero_aos = _pick(
        entries,
        lambda e: _count_true_aos(hf, e) == 0 and "[]" not in e["key"] and e["dtype"] == "float64",
        chosen,
    )
    if zero_aos:
        chosen.add(zero_aos["key"])

    def _static(entry: Dict) -> bool:
        levels = _aos_levels(entry)
        return len(levels) >= 1 and _count_true_aos(hf, entry) == 1 and _float_var_leaf(entry) and any(
            not _is_true_aos(hf, entry, i) for i in range(len(levels))
        )

    static = _pick(entries, _static, chosen)

    return {
        "one_aos": one_aos,
        "multi_aos": multi_aos,
        "zero_aos": zero_aos,
        "static_substructure": static,
    }


def inspect(uri: str, verbose: bool = True) -> Dict:
    master_file = parse_imas_hdf5_uri(uri) / "master.h5"
    if not master_file.exists():
        raise FileNotFoundError(f"master.h5 introuvable : {master_file}")
    with h5py.File(master_file, "r") as hf:
        entries = collect_inventory(hf)
        representatives = select_representatives(hf, entries)

    report = {
        "uri": uri,
        "master_file": str(master_file),
        "ids": sorted({e["ids"] for e in entries}),
        "n_datasets": len(entries),
        "representatives": representatives,
        "datasets": entries,
    }
    if verbose:
        print(f"URI      : {uri}")
        print(f"master.h5: {master_file}")
        print(f"IDS ({len(report['ids'])}): {', '.join(report['ids'])}")
        print(f"Datasets : {len(entries)}")
        print()
        for entry in entries:
            flags = []
            if entry["has_shape"]:
                flags.append("_SHAPE")
            if entry["has_aos_shape"]:
                flags.append("_AOS_SHAPE")
            suffix = f"  [{', '.join(flags)}]" if flags else ""
            print(f"  {entry['key']}  shape={tuple(entry['shape'])}  dtype={entry['dtype']}{suffix}")
        print()
        print("Tenseurs représentatifs sélectionnés :")
        for label, entry in representatives.items():
            if entry is None:
                print(f"  {label}: (aucun trouvé)")
            else:
                print(f"  {label}: {entry['key']}  shape={tuple(entry['shape'])}  dtype={entry['dtype']}")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspecte un master.h5 IMAS et sélectionne des tenseurs représentatifs.")
    parser.add_argument("--uri", default=DEFAULT_URI, help=f"URI IMAS HDF5 (défaut : {DEFAULT_URI}).")
    parser.add_argument(
        "--out",
        default="inspection_result.json",
        help="Fichier JSON de sortie (défaut : inspection_result.json).",
    )
    args = parser.parse_args(argv)

    try:
        report = inspect(args.uri)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nRapport JSON écrit : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
