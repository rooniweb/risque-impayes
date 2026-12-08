"""API de scoring du risque d'impayé (FastAPI).

    uvicorn src.api.app:app --port 8000      # documentation interactive : http://localhost:8000/docs

Le dossier de l'artefact se règle avec la variable d'environnement RISQUE_IMPAYES_ARTEFACTS (défaut : artefacts/).
Le score oriente une relance ; il ne déclenche aucune action automatique (voir docs/PRD.md).
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import Explication, Explications, Facture, InfosModele, LotFactures, Sante, Score, Scores
from src.artefact import DOSSIER_DEFAUT, ModeleScoring

journal = logging.getLogger("risque_impayes.api")


def dossier_artefacts() -> Path:
    return Path(os.environ.get("RISQUE_IMPAYES_ARTEFACTS", DOSSIER_DEFAUT))


@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    app.state.service = ModeleScoring.charger(dossier_artefacts())
    journal.info("Modèle chargé : %s", app.state.service.version)
    yield


app = FastAPI(title="Risque d'impayés — API de scoring",
              description="Probabilité qu'une facture reste impayée 60 jours après l'échéance. "
                          "Modèle LightGBM entraîné sur des données FICTIVES.",
              version="1.0.0", lifespan=cycle_de_vie)


@app.middleware("http")
async def mesurer_latence(request: Request, suivant):
    debut = time.perf_counter()
    reponse = await suivant(request)
    duree_ms = (time.perf_counter() - debut) * 1000
    reponse.headers["X-Duree-Ms"] = f"{duree_ms:.1f}"
    journal.info("%s %s %s %.1f ms", request.method, request.url.path, reponse.status_code, duree_ms)
    return reponse


def _service(request: Request) -> ModeleScoring:
    service = getattr(request.app.state, "service", None)
    if service is None:  # pragma: no cover - protège contre un démarrage incomplet
        raise HTTPException(503, "Modèle non chargé")
    return service


def _scorer(service: ModeleScoring, factures: list[Facture]) -> list[Score]:
    res = service.scorer([f.variables() for f in factures])
    return [Score(id_facture=f.id_facture, **r) for f, r in zip(factures, res)]


@app.get("/sante", response_model=Sante, summary="État du service")
def sante(request: Request) -> Sante:
    return Sante(statut="ok", version_modele=_service(request).version)


@app.get("/modele", response_model=InfosModele, summary="Version, variables, niveaux et métriques mesurées (données fictives)")
def modele(request: Request) -> InfosModele:
    return InfosModele(**_service(request).metadonnees)


@app.post("/score", response_model=Score, summary="Noter une facture")
def score(facture: Facture, request: Request) -> Score:
    return _scorer(_service(request), [facture])[0]


@app.post("/scores", response_model=Scores, summary="Noter un lot de factures (1 000 au plus)")
def scores(lot: LotFactures, request: Request) -> Scores:
    service = _service(request)
    return Scores(version_modele=service.version, scores=_scorer(service, lot.factures))


@app.post("/expliquer", response_model=Explications,
          summary="Noter et expliquer (contributions SHAP des variables les plus influentes)")
def expliquer(lot: LotFactures, request: Request, nb_variables: int = 5) -> Explications:
    if not 1 <= nb_variables <= 23:
        raise HTTPException(422, "nb_variables doit être compris entre 1 et 23")
    service = _service(request)
    lignes = [f.variables() for f in lot.factures]
    scores_ = service.scorer(lignes)
    expl = service.expliquer(lignes, nb_variables)
    return Explications(version_modele=service.version, explications=[
        Explication(id_facture=f.id_facture, **s, **e) for f, s, e in zip(lot.factures, scores_, expl)])
