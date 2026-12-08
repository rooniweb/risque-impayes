"""Calibration des probabilités : une probabilité de 30 % doit correspondre à environ 30 % d'impayés observés.

Deux méthodes, ajustées sur le jeu de VALIDATION (jamais sur le test) :
- « platt » : régression logistique sur le logit de la probabilité brute (2 paramètres, peu de risque de surapprentissage) ;
- « isotonique » : fonction en escalier croissante (plus souple, demande plus de données).
Le choix se fait par validation croisée TEMPORELLE à l'intérieur de la validation (ajustement sur la première moitié
des mois, mesure sur la seconde), puis la méthode retenue est réajustée sur toute la validation.

Le calibrateur est sérialisé en JSON (pas de pickle) : il se relit sans exécuter de code.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Calibrateur:
    """Transforme une probabilité brute en probabilité calibrée. Méthodes : identite, platt, isotonique."""

    def __init__(self, methode: str = "identite", parametres: dict | None = None):
        if methode not in ("identite", "platt", "isotonique"):
            raise ValueError(f"Méthode de calibration inconnue : {methode}")
        self.methode = methode
        self.parametres = parametres or {}

    @classmethod
    def ajuster(cls, proba: np.ndarray, y: np.ndarray, methode: str) -> "Calibrateur":
        proba, y = np.asarray(proba, dtype=float), np.asarray(y, dtype=int)
        if methode == "identite":
            return cls("identite")
        if methode == "platt":
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(proba).reshape(-1, 1), y)
            return cls("platt", {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])})
        if methode == "isotonique":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(proba, y)
            return cls("isotonique", {"x": [float(v) for v in iso.X_thresholds_],
                                      "y": [float(v) for v in iso.y_thresholds_]})
        raise ValueError(f"Méthode de calibration inconnue : {methode}")

    def transformer(self, proba: np.ndarray) -> np.ndarray:
        proba = np.asarray(proba, dtype=float)
        if self.methode == "identite":
            return proba
        if self.methode == "platt":
            z = self.parametres["a"] * _logit(proba) + self.parametres["b"]
            return 1 / (1 + np.exp(-z))
        return np.interp(proba, self.parametres["x"], self.parametres["y"])

    def vers_dict(self) -> dict:
        return {"methode": self.methode, "parametres": self.parametres}

    @classmethod
    def depuis_dict(cls, d: dict) -> "Calibrateur":
        return cls(d["methode"], d.get("parametres"))


def erreur_calibration(y: np.ndarray, proba: np.ndarray, nb_tranches: int = 10) -> float:
    """ECE (Expected Calibration Error) : écart moyen |prédit − observé| pondéré par l'effectif, tranches de largeur égale."""
    y, proba = np.asarray(y, dtype=float), np.asarray(proba, dtype=float)
    tranche = np.minimum((proba * nb_tranches).astype(int), nb_tranches - 1)
    ece = 0.0
    for t in np.unique(tranche):
        m = tranche == t
        ece += m.mean() * abs(proba[m].mean() - y[m].mean())
    return float(ece)


def choisir_et_ajuster(proba_val: np.ndarray, y_val: np.ndarray, mois_val: np.ndarray) -> tuple[Calibrateur, list[dict]]:
    """Choisit la méthode (Brier sur la seconde moitié des mois de validation), puis l'ajuste sur toute la validation."""
    proba_val, y_val, mois_val = np.asarray(proba_val), np.asarray(y_val), np.asarray(mois_val)
    mois = np.sort(np.unique(mois_val))
    coupure = mois[len(mois) // 2] if len(mois) > 1 else None
    essais = []
    for methode in ("identite", "platt", "isotonique"):
        if coupure is not None:
            a, b = mois_val < coupure, mois_val >= coupure
            cal = Calibrateur.ajuster(proba_val[a], y_val[a], methode)
            p = cal.transformer(proba_val[b])
            essais.append({"methode": methode, "brier": round(float(brier_score_loss(y_val[b], p)), 5),
                           "ece": round(erreur_calibration(y_val[b], p), 5)})
        else:
            essais.append({"methode": methode, "brier": None, "ece": None})
    valides = [e for e in essais if e["brier"] is not None]
    retenue = min(valides, key=lambda e: e["brier"])["methode"] if valides else "identite"
    return Calibrateur.ajuster(proba_val, y_val, retenue), essais
