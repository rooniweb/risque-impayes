"""Fixtures : un petit jeu FICTIF (300 comptes) et un artefact entraîné dessus, construits une fois par session.

Les tests ne dépendent ni de data/ ni de artefacts/ : ils reconstruisent tout, en quelques secondes.
"""
from __future__ import annotations

import pytest

from src import entrainer, generer_donnees, preparer_dataset
from src.pipeline import construire_artefact

NB_COMPTES_TEST = 300


@pytest.fixture(scope="session")
def donnees_brutes():
    comptes, factures = generer_donnees.generer(nb_comptes=NB_COMPTES_TEST, graine=7)
    comptes = comptes.drop(columns=["cache_montant_base", "cache_logit_base"])
    return comptes, factures.drop(columns="proba_reelle")


@pytest.fixture(scope="session")
def table(donnees_brutes):
    comptes, factures = donnees_brutes
    return entrainer.typer(preparer_dataset.construire(comptes, factures))


@pytest.fixture(scope="session")
def jeux(table):
    return entrainer.decouper(table)


@pytest.fixture(scope="session")
def modele(jeux):
    return entrainer.entrainer_lightgbm(jeux["apprentissage"], jeux["validation"])


@pytest.fixture(scope="session")
def dossier_artefact(tmp_path_factory, modele, jeux):
    dossier = tmp_path_factory.mktemp("artefacts")
    construire_artefact(modele, jeux, dossier)
    return dossier


@pytest.fixture()
def facture_exemple() -> dict:
    from src.api.schemas import Facture
    return dict(Facture.model_config["json_schema_extra"]["example"])
