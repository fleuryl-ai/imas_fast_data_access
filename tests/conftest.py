import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--keep-zarr",
        action="store_true",
        default=False,
        help="Conserve les stores Zarr créés par les tests (défaut : suppression propre via tmp_path_factory).",
    )
