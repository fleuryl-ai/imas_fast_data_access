"""CLI : sérialise une liste d'URIs IMAS HDF5 (fichier texte) vers un store Zarr CSR.

Usage :
    imas-zarr-serialize uris.txt --zarr-path /tmp/test_imas_cache.zarr --ids magnetics,calorimetry

Le fichier d'URIs contient une URI par ligne ; les lignes vides et celles
commençant par '#' sont ignorées.
"""

import argparse
import sys
from typing import List, Optional

from imas_zarr_cache import serialize_uris_to_zarr


def read_uri_file(path: str) -> List[str]:
    uris: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                uris.append(line)
    return uris


def _split_csv(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sérialise des URIs IMAS HDF5 (master.h5 + liens externes) en Zarr CSR Blosc/LZ4."
    )
    parser.add_argument("uri_file", help="Fichier texte : une URI IMAS par ligne ('#' = commentaire).")
    parser.add_argument(
        "--zarr-path",
        default="/tmp/test_imas_cache.zarr",
        help="Dossier de sortie du store Zarr (défaut : /tmp/test_imas_cache.zarr).",
    )
    parser.add_argument("--ids", help="IDS à sérialiser, séparés par des virgules (défaut : tous).")
    parser.add_argument("--tensors", help="Tenseurs exacts à sérialiser, séparés par des virgules (défaut : tous).")
    parser.add_argument(
        "--chunk-size-0",
        type=int,
        default=8192,
        help="Taille du chunk sur l'axe 0 des 'values' Zarr (défaut : 8192).",
    )
    args = parser.parse_args(argv)

    uris = read_uri_file(args.uri_file)
    if not uris:
        print(f"Aucune URI trouvée dans {args.uri_file}", file=sys.stderr)
        return 1

    serialize_uris_to_zarr(
        uris=uris,
        zarr_root_path=args.zarr_path,
        ids_filter=_split_csv(args.ids),
        tensor_filter=_split_csv(args.tensors),
        chunk_size_0=args.chunk_size_0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
