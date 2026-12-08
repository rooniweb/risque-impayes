"""Validation temporelle glissante (backtest) avec embargo sur la disponibilité de l'étiquette.

Au jour T où l'on note les factures, on ne connaît l'issue (impayé à 60 jours) que des factures dont
l'échéance + 60 jours est antérieure à T. Le découpage principal du projet (apprentissage avant le 01/01/2026,
validation ensuite) ignore ce délai : les étiquettes de fin 2025 n'étaient en réalité pas encore connues début 2026.
Ce backtest le respecte, et répète l'évaluation sur plusieurs trimestres pour mesurer la stabilité des performances.

Pour chaque origine T :
- apprentissage + validation = factures dont l'étiquette est connue à T (échéance + 60 j < T) ;
- validation (arrêt anticipé) = les 3 derniers mois d'émission de cet ensemble ;
- test = factures émises dans [T, T + 3 mois).
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.calibration import erreur_calibration
from src.preparer_dataset import CIBLE, VARIABLES

HORIZON_JOURS = 60
ORIGINES = ["2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01", "2026-04-01"]


def plis(d: pd.DataFrame, origines: list[str] = ORIGINES, mois_test: int = 3, mois_validation: int = 3):
    """Génère (origine, apprentissage, validation, test) ; d ne contient que des factures à cible connue."""
    for o in origines:
        t = pd.Timestamp(o)
        connu_a_t = d["date_echeance"] + pd.Timedelta(days=HORIZON_JOURS) < t
        historique = d[connu_a_t]
        debut_val = historique["date_emission"].max() - pd.DateOffset(months=mois_validation)
        app = historique[historique["date_emission"] <= debut_val]
        val = historique[historique["date_emission"] > debut_val]
        test = d[(d["date_emission"] >= t) & (d["date_emission"] < t + pd.DateOffset(months=mois_test))]
        if len(app) and len(val) and len(test) and test[CIBLE].nunique() == 2:
            yield o, app, val, test


def backtest(d: pd.DataFrame, entrainer, origines: list[str] = ORIGINES) -> list[dict]:
    """`entrainer(app, val)` doit retourner un booster LightGBM (arrêt anticipé sur val)."""
    lignes = []
    for o, app, val, test in plis(d, origines):
        m = entrainer(app, val)
        p = m.predict(test[VARIABLES], num_iteration=m.best_iteration)
        y = test[CIBLE].to_numpy(dtype=int)
        lignes.append({"origine": o, "apprentissage": len(app), "validation": len(val), "test": len(test),
                       "fin_apprentissage": str(app["date_emission"].max().date()),
                       "taux_impaye_test": round(float(y.mean()), 4), "nb_arbres": int(m.best_iteration),
                       "auc": round(float(roc_auc_score(y, p)), 4),
                       "pr_auc": round(float(average_precision_score(y, p)), 4),
                       "brier": round(float(brier_score_loss(y, p)), 4),
                       "ece": round(erreur_calibration(y, p), 4)})
    return lignes


def resume(lignes: list[dict]) -> dict:
    df = pd.DataFrame(lignes)
    return {k: {"moyenne": round(float(df[k].mean()), 4), "ecart_type": round(float(df[k].std(ddof=0)), 4),
                "min": round(float(df[k].min()), 4), "max": round(float(df[k].max()), 4)}
            for k in ("auc", "pr_auc", "brier", "ece")} | {"nb_plis": len(df)}


if __name__ == "__main__":  # pragma: no cover - exécution manuelle
    from src.entrainer import charger, entrainer_lightgbm

    donnees = charger()
    connues = donnees[donnees[CIBLE].notna()].copy()
    connues[CIBLE] = connues[CIBLE].astype(int)
    res = backtest(connues, lambda a, v: entrainer_lightgbm(a, v))
    print(pd.DataFrame(res).to_string(index=False))
    print(resume(res))
