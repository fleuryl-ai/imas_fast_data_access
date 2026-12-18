# Fast Data Access — lecture de signaux IMAS HDF5

Ce dépôt fournit une API minimale pour lire un signal IMAS contenu dans un fichier HDF5 d'IDS, référencé par un fichier `master.h5`.

## Prérequis

- Python 3
- `h5py`
- `numpy`

## API

Le module `reader.py` expose une fonction :

```python
from reader import read

data = read(uri, IDS_name, signal_name, AOS_indices)
```

### Arguments

| Argument | Type | Description |
|---|---|---|
| `uri` | `str` | URI IMAS pointant vers le répertoire contenant `master.h5`, de la forme `imas:hdf5?path=/chemin/vers/run/0`. La fonction ouvre `{path}/master.h5` puis suit les liens externes vers le fichier de l'IDS. |
| `IDS_name` | `str` | Nom de l'IDS, correspondant au lien externe défini dans `master.h5` (ex. `calorimetry`, `magnetics`, `ece`). |
| `signal_name` | `str` | Chemin complet du signal dans l'IDS, avec les niveaux de tableaux de structures (AOS) séparés par `&` et suffixés par `[]` (ex. `group[]&component[]&power`, `bpol_probe[]&field`). |
| `AOS_indices` | `list[int]` | Indices des tableaux de structure, un par niveau `[]` présent dans `signal_name`. Ex. `[0, 0]` pour `group[]&component[]&power`; `[0]` pour `bpol_probe[]&field`. |

### Retour

La fonction retourne un `numpy.ndarray` contenant uniquement la tranche valide du signal demandé, sans le padding éventuel du fichier HDF5.

- La forme réelle du signal est lue dans le dataset `{IDS_name}/{signal_name}&data_SHAPE` à l'emplacement `AOS_indices`, puis le tableau est extrait de `{IDS_name}/{signal_name}&data`.
- Si le signal est vide (au moins une dimension de `data_SHAPE` est `<= 0`), la fonction retourne un tableau vide de la forme indiquée par `data_SHAPE` et journalise un message `INFO`.

### Erreurs

- `ValueError` : URI invalide, paramètre `path` manquant, nom d'IDS/signal invalide, indices négatifs ou nombre d'indices AOS incohérent avec le nombre de niveaux `[]`.
- `FileNotFoundError` : fichier `master.h5` introuvable.
- `KeyError` : IDS absent de `master.h5` ou dataset `data_SHAPE` introuvable.
- `IndexError` : indice AOS hors limites par rapport au dataset `AOS_SHAPE` du niveau correspondant.

### Exemple

```python
from reader import read

uri = "imas:hdf5?path=/Imas_public/public/imasdb/west/3/54924/0"

data = read(
    uri,
    IDS_name="calorimetry",
    signal_name="group[]&component[]&power",
    AOS_indices=[0, 0],
)

print(data.shape)  # (1792,)
print(data)
```

## Tests

```bash
python -m pytest tests -v
```

Les tests utilisent les données IMAS présentes sous `/Imas_public/public/imasdb/west/3/54924/` (ignorés si le fichier est absent) ainsi que des fichiers HDF5 synthétiques.
# imas_fast_data_access
