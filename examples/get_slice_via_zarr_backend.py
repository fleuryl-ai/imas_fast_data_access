"""Exemple : ``DBEntry.get_slice()`` et ``lazy=True`` via le backend Zarr.

Le backend intercepte ``DBEntry._select_implementation`` : les URI avec
``zarr_store=...`` sont lues depuis le store Zarr, les autres URI
suivent le chemin imas-core d'origine. IMAS-Python n'est pas modifié.

Lancement (depuis la racine du dépôt) :

    python examples/get_slice_via_zarr_backend.py

Le store est créé à la demande (``serialize_uris_to_zarr``) ; les
lectures nécessitent la version DD stockée du choc (3.35.0 pour 54924).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import imas
from imas.ids_defs import LINEAR_INTERP, PREVIOUS_INTERP

from imas_zarr_backend import install, uninstall
from imas_zarr_cache import serialize_uris_to_zarr

URI = "imas:hdf5?path=/afs/eufus.eu/user/g/g2lfleur/public/imasdb/west/3/54924/0"
ZARR_STORE = "/tmp/test_imas_cache.zarr"
DD_VERSION = "3.35.0"


def main() -> None:
    serialize_uris_to_zarr(
        [URI],
        ZARR_STORE,
        ids_filter=["magnetics"],
        force=True,
    )

    install()
    try:
        with imas.DBEntry(f"{URI};zarr_store={ZARR_STORE}", "r", dd_version=DD_VERSION) as db:
            # Slice temporelle (PREVIOUS : dernier temps <= 370).
            ids = db.get_slice("magnetics", 370.0, PREVIOUS_INTERP)
            print(
                "slice t=370 PREVIOUS, flux_loop[4].flux.data:",
                ids.flux_loop[4].flux.data,
                "shape:", ids.flux_loop[4].flux.data.shape,
            )
            # Chargement paresseux : les AoS sont résolus à la demande.
            lazy_ids = db.get("magnetics", lazy=True)
            print("lazy flux_loop[4].flux.data shape:", lazy_ids.flux_loop[4].flux.data.shape)
            # get_sample : grille explicite.
            sampled = db.get_sample("magnetics", 0.0, 0.0, np.array([0.0, 1.0]), LINEAR_INTERP)
            print("sample grille [0, 1], flux_loop[0].flux.data:", sampled.flux_loop[0].flux.data)
    finally:
        uninstall()


if __name__ == "__main__":
    main()
