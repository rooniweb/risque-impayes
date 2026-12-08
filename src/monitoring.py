"""Suivi de dérive par PSI (Population Stability Index), en lot.

PSI = Σ (p_cour − p_ref) × ln(p_cour / p_ref) sur des tranches définies sur la population de référence.
Repères usuels : < 0,10 stable ; 0,10 à 0,25 dérive modérée (à surveiller) ; > 0,25 dérive forte (réentraînement à étudier).
La référence (quantiles des scores et des principales variables numériques) est enregistrée dans l'artefact du modèle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4


def bornes_reference(x: np.ndarray, nb: int = 10) -> list[float]:
    """Bornes internes de tranches par quantiles de la référence (valeurs manquantes ignorées)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return []
    return [float(v) for v in np.unique(np.quantile(x, np.linspace(0, 1, nb + 1)[1:-1]))]


def repartition(x: np.ndarray, bornes: list[float]) -> np.ndarray:
    """Part de chaque tranche ; la dernière case compte les valeurs manquantes."""
    x = np.asarray(x, dtype=float)
    manquant = np.isnan(x)
    idx = np.searchsorted(bornes, x[~manquant], side="right")
    comptes = np.bincount(idx, minlength=len(bornes) + 1).astype(float)
    comptes = np.append(comptes, manquant.sum())
    return comptes / max(comptes.sum(), 1)


def psi(ref: np.ndarray, cour: np.ndarray) -> float:
    ref, cour = np.clip(np.asarray(ref), EPS, None), np.clip(np.asarray(cour), EPS, None)
    return float(np.sum((cour - ref) * np.log(cour / ref)))


def niveau_psi(valeur: float) -> str:
    return "stable" if valeur < 0.10 else "modérée" if valeur < 0.25 else "forte"


def construire_reference(df: pd.DataFrame, scores: np.ndarray, variables: list[str]) -> dict:
    ref = {"score": {"bornes": bornes_reference(scores)}}
    ref["score"]["repartition"] = repartition(scores, ref["score"]["bornes"]).round(6).tolist()
    for v in variables:
        b = bornes_reference(df[v].to_numpy(dtype=float))
        ref[v] = {"bornes": b, "repartition": repartition(df[v].to_numpy(dtype=float), b).round(6).tolist()}
    return ref


def rapport_derive(reference: dict, df: pd.DataFrame, scores: np.ndarray) -> list[dict]:
    lignes = []
    for nom, r in reference.items():
        x = scores if nom == "score" else df[nom].to_numpy(dtype=float)
        valeur = psi(np.array(r["repartition"]), repartition(x, r["bornes"]))
        lignes.append({"variable": nom, "psi": round(valeur, 4), "derive": niveau_psi(valeur)})
    return sorted(lignes, key=lambda e: -e["psi"])
