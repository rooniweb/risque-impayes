"""Audit d'équité du ciblage des relances, par région et par type de client (données fictives).

Le score n'oriente que des relances, mais une relance mal répartie peut peser davantage sur certains groupes :
- des clients qui auraient payé sont relancés pour rien (taux de faux positifs) ;
- les impayés d'un groupe sont moins souvent repérés que ceux d'un autre (rappel).

Le ciblage reproduit la campagne simulée : chaque mois, les 20 % de factures les plus risquées sont relancées.
Mesures par groupe, sur le jeu de test : effectif, taux d'impayé observé, probabilité moyenne prédite (calibration
par groupe), taux de ciblage, rappel, précision, taux de faux positifs et AUC à l'intérieur du groupe.

Comparaison avec un modèle entraîné sans la variable `region` (mêmes hyperparamètres, même arrêt anticipé) :
la région est-elle utile à la performance, et que change son retrait pour le ciblage de chaque région ?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.entrainer import CAPACITE_RELANCE, entrainer_lightgbm, metriques
from src.preparer_dataset import CIBLE, VARIABLES

ATTRIBUTS = ["region", "type_client"]
MESURES_ECARTS = ["taux_ciblage", "rappel", "precision", "taux_faux_positifs"]


def cibler(periodes: np.ndarray, scores: np.ndarray, capacite: float = CAPACITE_RELANCE) -> np.ndarray:
    """Factures relancées : chaque mois, les int(capacite × n) factures au score le plus élevé (tri stable)."""
    periodes, scores = np.asarray(periodes), np.asarray(scores, dtype=float)
    cible = np.zeros(len(scores), dtype=bool)
    for p in np.unique(periodes):
        idx = np.flatnonzero(periodes == p)
        cible[idx[np.argsort(-scores[idx], kind="stable")[:int(len(idx) * capacite)]]] = True
    return cible


def mesures_groupe(y: np.ndarray, proba: np.ndarray, cible: np.ndarray) -> dict:
    """Répartition des relances dans un groupe ; None quand une mesure n'est pas définie (classe absente)."""
    y, proba, cible = np.asarray(y, dtype=int), np.asarray(proba, dtype=float), np.asarray(cible, dtype=bool)
    nb_pos, nb_cibles = int(y.sum()), int(cible.sum())
    nb_neg = len(y) - nb_pos
    vrais_pos = int((cible & (y == 1)).sum())
    res = {"factures": len(y), "taux_impaye": y.mean(), "proba_moyenne": proba.mean(), "taux_ciblage": cible.mean(),
           "rappel": vrais_pos / nb_pos if nb_pos else None,
           "precision": vrais_pos / nb_cibles if nb_cibles else None,
           "taux_faux_positifs": (nb_cibles - vrais_pos) / nb_neg if nb_neg else None,
           "auc": roc_auc_score(y, proba) if 0 < nb_pos < len(y) else None}
    return {k: v if v is None or k == "factures" else round(float(v), 4) for k, v in res.items()}


def par_groupe(groupes: pd.Series, y: np.ndarray, proba: np.ndarray, cible: np.ndarray) -> list[dict]:
    valeurs = groupes.astype(str).to_numpy()
    return [{"groupe": g, **mesures_groupe(y[valeurs == g], proba[valeurs == g], cible[valeurs == g])}
            for g in sorted(set(valeurs))]


def ecarts(lignes: list[dict]) -> dict:
    """Écart maximal entre groupes (max − min) pour chaque mesure de répartition des relances."""
    sortie = {}
    for m in MESURES_ECARTS:
        v = [ligne[m] for ligne in lignes if ligne[m] is not None]
        sortie[m] = round(max(v) - min(v), 4) if v else None
    return sortie


def entrainer_sans(app: pd.DataFrame, val: pd.DataFrame, parametres: dict, exclues: list[str]):
    """Même modèle LightGBM, entraîné sans les variables `exclues` ; renvoie (modèle, variables utilisées)."""
    variables = [v for v in VARIABLES if v not in exclues]
    return entrainer_lightgbm(app, val, parametres, variables), variables


def auditer(jeux: dict, proba_test: np.ndarray, parametres: dict, capacite: float = CAPACITE_RELANCE) -> dict:
    """Rapport d'équité du modèle servi (probabilités `proba_test` sur le test) et comparaison sans la région."""
    test = jeux["test"]
    y, periodes = test[CIBLE].to_numpy(dtype=int), test["periode"].to_numpy()
    proba_test = np.asarray(proba_test, dtype=float)
    cible = cibler(periodes, proba_test, capacite)
    tableaux = {a: par_groupe(test[a], y, proba_test, cible) for a in ATTRIBUTS}

    sans_region, variables = entrainer_sans(jeux["apprentissage"], jeux["validation"], parametres, ["region"])
    p_sans = sans_region.predict(test[variables], num_iteration=sans_region.best_iteration)
    regions_sans = par_groupe(test["region"], y, p_sans, cibler(periodes, p_sans, capacite))
    return {
        "donnees": "FICTIVES (simulateur src/generer_donnees.py, graine fixe) ; la région y agit par construction",
        "jeu": "test", "periodes": f"{test['periode'].min()} à {test['periode'].max()}",
        "regle_ciblage": f"chaque mois, les {capacite * 100:g} % de factures les plus risquées sont relancées",
        "capacite_relance": capacite,
        "ensemble": mesures_groupe(y, proba_test, cible),
        "par_groupe": tableaux,
        "ecarts": {a: ecarts(t) for a, t in tableaux.items()},
        "sans_region": {
            "variables_retirees": ["region"], "nb_arbres": int(sans_region.best_iteration),
            "parametres": parametres,
            "metriques_test": {"avec_region": metriques(y, proba_test), "sans_region": metriques(y, p_sans)},
            "par_region": regions_sans,
            "ecarts_region": ecarts(regions_sans),
        },
    }
