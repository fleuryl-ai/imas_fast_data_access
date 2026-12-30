"""Exemple : ``DBEntry.get()`` via le backend Zarr (``imas_zarr_backend``).

Le backend intercepte ``DBEntry._select_implementation`` : les URI avec
``zarr_store=...`` sont lues depuis le store Zarr, les autres URI
suivent le chemin imas-core d'origine. IMAS-Python n'est pas modifié.

Lancement (depuis la racine du dépôt) :

    python examples/get_via_zarr_backend.py

Le store est créé à la demande (``serialize_uris_to_zarr``) ; ``get()``
nécessite la version DD stockée du choc (3.35.0 pour 54924).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import imas
import numpy as np

from imas_zarr_backend import install, uninstall
from imas_zarr_cache import serialize_uris_to_zarr

URI = "imas:hdf5?path=/afs/eufus.eu/user/g/g2lfleur/public/imasdb/west/3/54924/0"
ZARR_STORE = "/tmp/test_imas_cache.zarr"
DD_VERSION = "3.35.0"


def main() -> None:
    # 1. Sérialisation (idempotente : ignorée si le store est déjà complet).
    serialize_uris_to_zarr(
        [URI],
        ZARR_STORE,
        ids_filter=["magnetics", "spectrometer_visible"],
        force=True,
    )

    install()
    try:
        # 2. Lecture via le backend Zarr (URI avec ;zarr_store=...).
        with imas.DBEntry(f"{URI};zarr_store={ZARR_STORE}", "r", dd_version=DD_VERSION) as db:
            ids = db.get("spectrometer_visible")
        print(f"channels: {len(ids.channel)}")
        print(
            "channel[29].processed_line[2].radiance.data.shape:",
            ids.channel[29].grating_spectrometer.processed_line[2].radiance.data.shape,
        )

        # 3. La même URI sans zarr_store= suit imas-core (inutile ici,
        # juste pour montrer le repli).
        with imas.DBEntry(URI, "r", dd_version=DD_VERSION) as db:
            core_ids = db.get("spectrometer_visible")
        np.testing.assert_array_equal(
            ids.channel[29].grating_spectrometer.processed_line[2].radiance.data,
            core_ids.channel[29].grating_spectrometer.processed_line[2].radiance.data,
        )
        print("identique à imas-core : OK")
    finally:
        uninstall()


if __name__ == "__main__":
    main()
