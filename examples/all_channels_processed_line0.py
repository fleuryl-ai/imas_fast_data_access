"""Exemple : tous les canaux de spectrometer_visible, processed_line=0.

Utilise ``FastImasZarrReader.view()`` / ``AosView`` : le tenseur
``channel[]&grating_spectrometer&processed_line[]&radiance&data`` est
matérialisé une seule fois, puis chaque canal est extrait en vue
(``to_array()`` ne recopie pas le tableau).

Lancement (depuis la racine du dépôt) :

    python examples/all_channels_processed_line0.py

Le store Zarr est créé à la demande (``auto_serialize=True``, défaut) ;
il suffit de fournir l'URI du choc 54924.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imas_zarr_cache import FastImasZarrReader

URI = "imas:hdf5?path=/afs/eufus.eu/user/g/g2lfleur/public/imasdb/west/3/54924/0"
ZARR_STORE = "/tmp/test_imas_cache.zarr"
PROCESSED_LINE = 0

# 238 canaux, 30 processed_line par canal ; radiance&data est 1D par
# feuille (``*_SHAPE`` = (238, 30, 1) -> feuilles de longueur 2594).
IDS = "spectrometer_visible"
TENSOR = "channel[]&grating_spectrometer&processed_line[]&radiance&data"


def main() -> None:
    reader = FastImasZarrReader(ZARR_STORE)

    # Matérialise le tenseur une seule fois.
    view = reader.view(URI, IDS, TENSOR)
    print(f"AoS : {view.aos_names}")

    # Le nombre de canaux (et de processed_line par canal) n'est pas
    # constant : on s'arrête au premier indice hors limites.
    channels = []
    channel = 0
    while True:
        try:
            # select() est immuable : `view` reste réutilisable pour chaque canal.
            channels.append(view.select(channel=channel, processed_line=PROCESSED_LINE).to_array())
        except IndexError:
            break
        channel += 1

    print(f"{len(channels)} canaux récupérés pour processed_line={PROCESSED_LINE}")
    for i, data in enumerate(channels):
        print(f"  channel[{i}] : shape={data.shape} dtype={data.dtype}")
    # Attention : certaines feuilles sont vides (shape=(0,)) — c'est le
    # contenu réel du *_SHAPE, pas une erreur de lecture.


if __name__ == "__main__":
    main()
