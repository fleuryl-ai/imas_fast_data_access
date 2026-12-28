"""CLI : sérialise une liste d'URIs IMAS HDF5 (fichier texte) vers un store Zarr CSR.

Usage :
    imas-zarr-serialize uris.txt --zarr-path /tmp/test_imas_cache.zarr --ids magnetics,calorimetry
    imas-zarr-serialize uris.txt --zarr-path /tmp/test_imas_cache.zarr --force

Format du fichier d'URIs : une ligne par URI, avec en option un filtre d'IDS
pour cette URI séparé par '|' :
    imas:hdf5?path=/chemin/vers/run/0 | magnetics,calorimetry
    imas:hdf5?path=/autre/run/0
Les lignes vides et celles commençant par '#' sont ignorées. Le filtre par
ligne prend le pas sur l'option globale --ids.
"""

import argparse
import re
import sys
from typing import Dict, List, Optional, Tuple

from imas_zarr_cache import serialize_uris_to_zarr


def read_uri_file(path: str) -> Tuple[List[str], Dict[str, Optional[List[str]]]]:
    """Retourne (uris, ids_by_uri) ; ids_by_uri ne contient que les lignes avec '|'."""
    uris: List[str] = []
    ids_by_uri: Dict[str, Optional[List[str]]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                uri_part, ids_part = line.split("|", 1)
                uri = uri_part.strip()
                ids = [item.strip() for item in ids_part.split(",") if item.strip()]
                uris.append(uri)
                ids_by_uri[uri] = ids or None
            else:
                uris.append(line)
    return uris, ids_by_uri


def _split_csv(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_size(value: str) -> int:
    """Parse une taille humaine ('2GB', '512MiB', '1024') en octets."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT]?i?B?)?", value.strip(), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(f"Taille invalide : {value!r} (ex. '2GB', '512MiB', '1024')")
    number, suffix = float(match.group(1)), (match.group(2) or "").upper()
    multipliers = {
        "": 1,
        "B": 1,
        "K": 1000,
        "KB": 1000,
        "KIB": 1024,
        "M": 1000**2,
        "MB": 1000**2,
        "MIB": 1024**2,
        "G": 1000**3,
        "GB": 1000**3,
        "GIB": 1024**3,
        "T": 1000**4,
        "TB": 1000**4,
        "TIB": 1024**4,
    }
    if suffix not in multipliers:
        raise argparse.ArgumentTypeError(f"Suffixe de taille inconnu : {suffix!r}")
    return int(number * multipliers[suffix])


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
    parser.add_argument(
        "--ids",
        help="IDS à sérialiser par défaut (séparés par des virgules, défaut : tous). "
        "Surpassé par le filtre '|' d'une ligne du fichier d'URIs.",
    )
    parser.add_argument("--tensors", help="Tenseurs exacts à sérialiser, séparés par des virgules (défaut : tous).")
    parser.add_argument(
        "--chunk-size-0",
        type=int,
        default=8192,
        help="Taille du chunk sur l'axe 0 des 'values' Zarr (défaut : 8192).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Resérialiser même si l'URI est déjà présente avec le même filtre d'IDS.",
    )
    parser.add_argument(
        "--max-cache",
        type=parse_size,
        default=None,
        metavar="TAILLE",
        help="Limite totale du store Zarr (ex. '2GB', '512MiB'). Au-delà, les "
        "groupes shot les moins récemment utilisés sont évictés. "
        "Défaut : aucune limite pour cette commande (le lecteur applique "
        "par défaut 1 GiB).",
    )
    args = parser.parse_args(argv)

    uris, ids_by_uri = read_uri_file(args.uri_file)
    if not uris:
        print(f"Aucune URI trouvée dans {args.uri_file}", file=sys.stderr)
        return 1

    serialize_uris_to_zarr(
        uris=uris,
        zarr_root_path=args.zarr_path,
        ids_filter=_split_csv(args.ids),
        tensor_filter=_split_csv(args.tensors),
        chunk_size_0=args.chunk_size_0,
        ids_by_uri=ids_by_uri or None,
        force=args.force,
        max_cache_bytes=args.max_cache,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
