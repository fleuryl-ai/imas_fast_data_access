# Fast Data Access — IMAS HDF5 → Zarr CSR

Ce dépôt convertit une liste d'URIs IMAS HDF5 (dossier contenant `master.h5` et
des liens externes relatifs vers des fichiers IDS HDF5) en un **store Zarr unique
au format CSR** (Compressed Sparse Row), compressé **Blosc/LZ4**, puis expose une
lecture haute performance de tenseurs individuels, sans le padding des fichiers
HDF5.

Le scénario visé : **sérialiser une fois, en amont**, puis lire des tenseurs par
nom de tenseur, nom d'IDS et occurrence — sans rouvrir les fichiers HDF5. En
option, le cache peut aussi se remplir **à la demande** : la première lecture
d'un tenseur absent déclenche la sérialisation de son IDS, et la taille totale
du cache est bornée par éviction LRU par URI.

## Installation

```bash
pip install -e .
```

Dépendances : Python ≥ 3.9, `h5py`, `numpy<2`, `zarr>=2.18,<3`, `numcodecs`.
(`zarr<3` : le module utilise l'API zarr 2.x ; `numpy<2` : évite de casser
pandas/scipy déjà installés sur le node.)

## Étape 1 — Sérialiser les URIs (une fois, en amont)

### Via Python

```python
from imas_zarr_cache import serialize_uris_to_zarr

uri = "imas:hdf5?path=/afs/eufus.eu/user/g/g2lfleur/public/imasdb/west/3/54924/0"

serialize_uris_to_zarr(
    uris=[uri],
    zarr_root_path="/tmp/test_imas_cache.zarr",
    ids_filter=["magnetics", "calorimetry", "core_profiles"],  # optionnel : tout si None
)
```

Arguments :

| Argument | Type | Description |
|---|---|---|
| `uris` | `list[str]` | URIs IMAS de la forme `imas:hdf5?path=/chemin/vers/run/0` (dossier contenant `master.h5`). |
| `zarr_root_path` | `str` | Dossier de sortie du store Zarr. |
| `ids_filter` | `list[str]` \| `None` | IDS à sérialiser pour **toutes** les URIs (ex. `["magnetics", "calorimetry"]`). `None` = tous les IDS. |
| `tensor_filter` | `list[str]` \| `None` | Tenseurs exacts à sérialiser (ex. `["magnetics/flux_loop[]&flux&data"]`). |
| `ids_by_uri` | `dict[str, list[str] \| None]` | Filtre **par URI** : `{uri: ["magnetics", ...]}` ou `{uri: None}` pour tout sérialiser. Prend le pas sur `ids_filter`. Utile pour alléger le stockage quand certaines URIs n'ont besoin que de quelques IDS. |
| `force` | `bool` | `False` par défaut : la sérialisation est **idempotente** — une URI déjà présente avec le même filtre est ignorée (`[SKIP]`). `True` pour (re)sérialiser. |
| `additive` | `bool` | `False` par défaut. `True` : ne jamais supprimer le groupe shot existant, compléter le filtre d'IDS par union (utilisé par la sérialisation à la demande). |
| `max_cache_bytes` | `int` \| `None` | Limite totale du store Zarr ; au-delà, les groupes shot les moins récemment utilisés sont évictés (l'URI en cours est protégée). `None` = aucune limite (défaut). |
| `chunk_size_0` | `int` | Taille du chunk sur l'axe 0 des tableaux `values` (défaut : 8192). |

La fonction retourne `uri_map` : `{uri: clé_de_groupe_Zarr}`. Un `master.h5`
introuvable est ignoré avec un avertissement `[WARN]`. Les datasets texte
(`dtype` de kind `O`, `S` ou `U`, ex. `name`, `identifier`) sont stockés en
attr JSON sous `texts/<ids>/<chemin>` (champ `values` aplati + `shape`),
lus par `FastImasZarrReader.read_text()` et par le backend `DBEntry.get()`.

### Via la CLI

Le point d'entrée `imas-zarr-serialize` lit un fichier texte d'URIs (une par
ligne, `#` = commentaire), avec un filtre d'IDS optionnel par ligne séparé par
`|` :

```bash
# uris.txt
# Choc 54924 : on ne veut que magnetics et calorimetry
imas:hdf5?path=/afs/eufus.eu/user/g/g2lfleur/public/imasdb/west/3/54924/0 | magnetics,calorimetry
# Autre run : tout sérialiser
imas:hdf5?path=/autre/chemin/vers/run/0

imas-zarr-serialize uris.txt --zarr-path /tmp/test_imas_cache.zarr
imas-zarr-serialize uris.txt --zarr-path /tmp/test_imas_cache.zarr --force   # resérialiser
```

Options : `--ids` (défaut global, surpassé par le `|` d'une ligne), `--tensors`,
`--chunk-size-0`, `--force`, `--max-cache TAILLE` (ex. `2GB`, `512MiB`) pour
borner le store par éviction LRU. Sans `--max-cache`, la commande n'applique
aucune limite (le lecteur, lui, applique 1 GiB par défaut — voir ci-dessous).

## Étape 2 — Lire un tenseur

```python
from imas_zarr_cache import FastImasZarrReader

# Le store n'existe pas encore ? La première lecture le crée à la demande.
reader = FastImasZarrReader("/tmp/test_imas_cache.zarr")

data = reader.read(uri, "magnetics", "flux_loop[]&flux&data", flux_loop=4)
print(data.shape)  # (17344,)
```

Le constructeur accepte `auto_serialize=True` (défaut) et `max_cache_bytes`
(défaut : 1 GiB). Voir « Cache intelligent » ci-dessous.

Signature :

```python
reader.read(uri, ids_name, name, occurrence=0, padding=False, **aos_indices)
```

| Argument | Type | Description |
|---|---|---|
| `uri` | `str` | L'URI exacte passée à la sérialisation. |
| `ids_name` | `str` | Nom **de base** de l'IDS, sans suffixe d'occurrence (ex. `magnetics`, `calorimetry`). |
| `name` | `str` | Nom du tenseur **sans** le nom de l'IDS, avec les niveaux AoS séparés par `&` et suffixés `[]` (ex. `flux_loop[]&flux&data`, `group[]&component[]&power&data`). Ne doit pas contenir de `/`. |
| `occurrence` | `int` | Occurrence de l'IDS : `0` → `magnetics`, `1` → `magnetics_1`, `2` → `magnetics_2`… (défaut : 0). |
| `padding` | `bool` | Pour un tenseur *ragged* (feuilles de formes différentes), empiler les feuilles sélectionnées dans un `ndarray` de forme `(nb_feuilles, *forme_max)` rempli de zéros (défaut : `False`, qui renvoie une `list[np.ndarray]`). Sans effet sur les tenseurs non-ragged. |
| `**aos_indices` | `int` | Un indice par nom d'AoS (sans `[]`) : `flux_loop=4`, `group=2, component=1`. Un AoS omis concatène **toutes** ses feuilles sous le préfixe donné. |

Retour : `numpy.ndarray` contenant uniquement la tranche valide (padding HDF5
retiré via `*_SHAPE` / `*_AOS_SHAPE`), sauf sélection de feuilles *ragged* de
formes différentes sans `padding=True` (liste d'`ndarray`). Les handles Zarr et
les tableaux d'offsets sont mis en cache en RAM : les lectures répétées d'un
même tenseur sont O(1).

Exemples :

```python
# 1 niveau d'AoS
reader.read(uri, "magnetics", "flux_loop[]&flux&data", flux_loop=4)

# 2 niveaux d'AoS imbriqués
reader.read(uri, "calorimetry", "group[]&component[]&power&data", group=2, component=1)

# Niveau partiel : tous les components de group[2]
reader.read(uri, "calorimetry", "group[]&component[]&power&data", group=2)

# Occurrence : magnetics_1
reader.read(uri, "magnetics", "b_field_pol_probe[]&voltage&data", occurrence=1, b_field_pol_probe=4)

# Sans AoS
reader.read(uri, "magnetics", "time")
```

Sous-structure statique : un token sans `*_AOS_SHAPE` (ex. `grid` dans
`profiles_1d[]&grid&rho_tor`) n'est pas un AoS — seul `profiles_1d` est indexable.

### Backend Zarr pour `DBEntry.get()` (`imas_zarr_backend`)

Sans modifier IMAS-Python, `install()` monkeypatche
`DBEntry._select_implementation` : les URI contenant `zarr_store=...`
sont routées vers `ZarrDBEntryImpl`, les autres suivent le chemin
imas-core d'origine (restaurer avec `uninstall()`).

```python
import imas
from imas_zarr_backend import install

install()
uri = "imas:hdf5?path=/data/west/54924/0;zarr_store=/tmp/test_imas_cache.zarr"
with imas.DBEntry(uri, "r", dd_version="3.35.0") as db:
    ids = db.get("spectrometer_visible")  # lu depuis le store Zarr
    ids_slice = db.get_slice("magnetics", 370.0, imas.ids_defs.PREVIOUS_INTERP)
    lazy_ids = db.get("magnetics", lazy=True)  # chargement à la demande
```

Lecture seule : `get()`, `get_slice()`, `get_sample()`, `lazy=True` et
les AoS temporels (ex. `core_profiles/profiles_1d`, interpolation
linéaire du contenu) sont supportés, ainsi que `list_all_occurrences`
et `list_filled_paths`. La conversion de version DD (`nbc_map`) est
appliquée comme dans `get_children` : renommages 1:1, absences et
`type_change` ignorés. `put()` et `delete_data()` lèvent
`NotImplementedError`. Les datasets texte (`name`, `identifier`, ...) sont
stockés en attr JSON sous `texts/` et lus par `get()` (non-lazy et lazy).
`read_dd_version()` est lu dans le store
(attr `dd_versions`, enregistré à la sérialisation). Voir
`examples/get_via_zarr_backend.py` et
`examples/get_slice_via_zarr_backend.py`.

### Vue partagée : `view()` / `AosView`

Pour extraire plusieurs fois sans recopier le tableau, matérialisez-le
une seule fois avec `view()` (contrairement à `read()`, tout `values` est
chargé en RAM dès cet appel) puis sélectionnez en préfixe, dans l'ordre
des AoS. `select()` retourne une nouvelle vue, sans modifier l'originale :

```python
view = reader.view(uri, "spectrometer_visible",
                   "channel[]&grating_spectrometer&processed_line[]&radiance&data")
leaf = view.select(channel=29, processed_line=2).to_array()  # ndarray, vue (pas de copie)
leaf2 = view.select(channel=29).select(processed_line=1).to_array()
leaves = view.select(channel=29).to_array()                   # ragged : list de vues
padded = view.to_array(padding=True)                           # (nb_feuilles, *forme_max)
```

Les extractions non-ragged (`values[start:end]`) et les feuilles ragged
uniques (`reshape`) sont des vues du tableau matérialisé (`np.shares_memory`
vrai) ; la fusion de plusieurs feuilles ragged (`padding` / concaténation)
copie nécessairement. Les indices doivent former un préfixe des AoS, dans
l'ordre : `processed_line` sans `channel` est rejeté.

## Cache intelligent : sérialisation à la demande et limite de taille

`FastImasZarrReader` peut remplir le cache tout seul :

```python
reader = FastImasZarrReader("/tmp/test_imas_cache.zarr",
                            auto_serialize=True,          # défaut
                            max_cache_bytes=1024**3)      # 1 GiB, défaut
```

- **Sérialisation à la demande** : si une lecture échoue avec `KeyError`
  (store absent, URI non sérialisée, ou IDS non sérialisé), le lecteur
  sérialise **uniquement l'IDS résolu** (ex. `magnetics_1`) en mode
  additif — les autres IDS déjà présents dans le groupe shot sont conservés —
  puis relance la lecture. Un tenseur inexistant dans l'IDS relance le
  `KeyError` d'origine. Passer `auto_serialize=False` pour retrouver le
  comportement strict (toute lecture manquante lève `KeyError`).
- **Limite de taille** : après chaque sérialisation, si la taille totale du
  store dépasse `max_cache_bytes`, les groupes shot (URIs) les moins
  récemment utilisés sont évictés (récence suivie dans les attrs
  `last_accessed`, mises à jour au plus une fois par seconde par lecture).
  L'URI vient d'être lue ou sérialisée est toujours protégée : si elle seule
  dépasse la limite, elle est conservée avec un avertissement.
- `serialize_uris_to_zarr` accepte aussi `max_cache_bytes` (défaut : aucune
  limite) et la CLI `--max-cache 2GB` / `--max-cache 512MiB`.

## Erreurs

- `ValueError` : URI invalide, paramètre `path` manquant, occurrence négative,
  `/` dans le nom de tenseur, ou paramètre AoS inconnu.
- `KeyError` : tenseur introuvable dans le store (non sérialisé, IDS filtré, ou
  occurrence absente).
- `IndexError` : indice AoS hors limites (négatif ou ≥ nombre d'éléments du niveau).

Un `master.h5` introuvable n'est pas une exception à la sérialisation : l'URI
est ignorée avec un avertissement `[WARN]` et la suite de la liste est traitée
normalement. Avec `auto_serialize=True`, une lecture sur une telle URI relance
donc le `KeyError` d'origine.

## Inspecter un choc

```bash
python scripts/inspect_master.py --uri "imas:hdf5?path=/.../54924/0"
```

Liste les IDS et leurs datasets (forme, dtype, présence `*_AOS_SHAPE`/`*_SHAPE`),
puis identifie automatiquement des tenseurs représentatifs (1 AoS, 2+ AoS, 0 AoS,
sous-structure statique) ; rapport JSON exporté (défaut : `inspection_result.json`).

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -v
```

Sur ce node, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` est nécessaire : `pytest-qt` est
installé sans Qt et casse la collecte. Les tests utilisent le choc réel 54924
(ignorés si absent) et comparent chaque lecture Zarr à une lecture h5py directe
sans padding. `--keep-zarr` conserve le store créé dans `/tmp/test_imas_cache.zarr`.

## Benchmark

```bash
python benchmarks/bench_real_shot.py
```

Sur le choc 54924 (`magnetics`, `calorimetry`, `core_profiles`) : sérialisation
initiale, temps moyen sur 100 lectures aléatoires d'indices AoS (h5py direct vs
Zarr CSR) et comparaison d'espace disque. Résultats dans `benchmarks/results.json`.

Dernière mesure (`benchmarks/results.json`) : sérialisation en ~1,4 s, lectures
en moyenne 5,7 ms en h5py direct contre 0,30 ms en Zarr CSR (~19× plus rapide).
Espace disque : 32,3 Mo (HDF5) contre 34,4 Mo (Zarr) — les sources sont déjà
gzip-compressées, le gain Zarr vient de la lecture sans padding, pas de la
compression.
