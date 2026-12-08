"""Artefact de service : tout ce qu'il faut pour noter une facture, sans réentraîner ni relire les données.

Contenu du dossier `artefacts/` :
- `modele_lightgbm.txt` : modèle LightGBM (format texte natif) ;
- `calibrateur.json`    : calibration des probabilités (JSON, pas de pickle) ;
- `metadonnees.json`    : version, variables et catégories attendues, niveaux de risque, métriques mesurées
                          (données fictives), référence de dérive (PSI).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.calibration import Calibrateur
from src.preparer_dataset import CATEGORIELLES, NUMERIQUES, VARIABLES

DOSSIER_DEFAUT = Path(__file__).resolve().parent.parent / "artefacts"

# Niveaux de risque (probabilité CALIBRÉE) et action de recouvrement associée
NIVEAUX = [
    {"niveau": "Faible", "min": 0.00, "max": 0.10, "action": "SMS automatique à l'échéance"},
    {"niveau": "Modéré", "min": 0.10, "max": 0.25,
     "action": "Rappel personnalisé 3 jours avant l'échéance, lien de paiement mobile money"},
    {"niveau": "Élevé", "min": 0.25, "max": 0.50, "action": "Appel d'un agent dès l'échéance, vérification du contact"},
    {"niveau": "Très élevé", "min": 0.50, "max": 1.01,
     "action": "Appel prioritaire, proposition d'échéancier avant que la dette ne s'accumule"},
]


def niveau_de(proba: float) -> dict:
    for n in NIVEAUX:
        if n["min"] <= proba < n["max"]:
            return n
    return NIVEAUX[-1]


def sauvegarder(dossier: Path, modele: lgb.Booster, calibrateur: Calibrateur, metadonnees: dict) -> dict:
    dossier.mkdir(parents=True, exist_ok=True)
    chemin_modele = dossier / "modele_lightgbm.txt"
    modele.save_model(str(chemin_modele), num_iteration=modele.best_iteration or None)
    texte = chemin_modele.read_bytes().replace(b"\r\n", b"\n")
    empreinte = hashlib.sha256(texte).hexdigest()[:12]
    metadonnees = {"version": f"{metadonnees.get('date_entrainement', 'na')}-{empreinte}", "empreinte_modele": empreinte,
                   "variables": VARIABLES, "categorielles": CATEGORIELLES, "numeriques": NUMERIQUES,
                   "niveaux": NIVEAUX, **metadonnees}
    (dossier / "calibrateur.json").write_text(json.dumps(calibrateur.vers_dict(), indent=1), encoding="utf-8")
    (dossier / "metadonnees.json").write_text(json.dumps(metadonnees, ensure_ascii=False, indent=1), encoding="utf-8")
    return metadonnees


@dataclass
class ModeleScoring:
    modele: lgb.Booster
    calibrateur: Calibrateur
    metadonnees: dict

    @classmethod
    def charger(cls, dossier: Path = DOSSIER_DEFAUT) -> "ModeleScoring":
        dossier = Path(dossier)
        modele = lgb.Booster(model_file=str(dossier / "modele_lightgbm.txt"))
        cal = Calibrateur.depuis_dict(json.loads((dossier / "calibrateur.json").read_text(encoding="utf-8")))
        meta = json.loads((dossier / "metadonnees.json").read_text(encoding="utf-8"))
        return cls(modele, cal, meta)

    @property
    def version(self) -> str:
        return self.metadonnees["version"]

    def preparer(self, lignes: list[dict]) -> pd.DataFrame:
        """Construit la matrice de variables dans l'ordre et avec les catégories vues à l'apprentissage."""
        df = pd.DataFrame(lignes).reindex(columns=VARIABLES)
        for c in CATEGORIELLES:
            df[c] = pd.Categorical(df[c], categories=self.metadonnees["categories"][c])
        for c in NUMERIQUES:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        return df

    def probabilites(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        brute = self.modele.predict(x[VARIABLES])
        return brute, np.clip(self.calibrateur.transformer(brute), 0.0, 1.0)

    def scorer(self, lignes: list[dict]) -> list[dict]:
        brute, calibree = self.probabilites(self.preparer(lignes))
        sortie = []
        for pb, pc in zip(brute, calibree):
            n = niveau_de(float(pc))
            sortie.append({"probabilite": round(float(pc), 4), "probabilite_brute": round(float(pb), 4),
                           "niveau": n["niveau"], "action_recommandee": n["action"]})
        return sortie

    def expliquer(self, lignes: list[dict], nb: int = 5) -> list[dict]:
        """Contributions SHAP (TreeSHAP natif de LightGBM), en log-odds de la probabilité BRUTE."""
        x = self.preparer(lignes)
        contrib = self.modele.predict(x[VARIABLES], pred_contrib=True)
        sortie = []
        for ligne, c in zip(x.itertuples(index=False), contrib):
            ordre = np.argsort(-np.abs(c[:-1]), kind="stable")[:nb]
            sortie.append({"valeur_de_base": round(float(c[-1]), 4),
                           "contributions": [{"variable": VARIABLES[i],
                                              "valeur": None if pd.isna(getattr(ligne, VARIABLES[i]))
                                              else (str(getattr(ligne, VARIABLES[i])) if VARIABLES[i] in CATEGORIELLES
                                                    else float(getattr(ligne, VARIABLES[i]))),
                                              "contribution": round(float(c[i]), 4)} for i in ordre]})
        return sortie
