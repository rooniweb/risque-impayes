"""Pipeline complet et reproductible, en une commande.

    python -m src.pipeline                      # données existantes réutilisées, puis tout le reste
    python -m src.pipeline --regenerer-donnees  # régénère aussi les données fictives (graine fixe)
    python -m src.pipeline --etapes service     # seulement l'étape indiquée (et ce qu'elle exige)
    python -m src.pipeline --avec-notebook      # réexécute aussi le notebook d'analyse

Étapes : donnees → features → entrainement (comparaison des modèles, exports de l'étude et de la démo)
→ backtest (validation temporelle glissante) → service (calibration, artefact, référence de dérive, rapport)
→ equite (audit du ciblage par région et type de client, resultats/equite.json) → figures.
Chaque exécution ajoute une ligne à resultats/experiences.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import artefact, calibration, monitoring, suivi_experiences, validation_temporelle
from src.preparer_dataset import CIBLE, VARIABLES

RACINE = Path(__file__).resolve().parent.parent
DATA = RACINE / "data"
RESULTATS = RACINE / "resultats"
ARTEFACTS = RACINE / "artefacts"
JOURNAL = RESULTATS / "experiences.jsonl"
ETAPES = ["donnees", "features", "entrainement", "backtest", "service", "equite", "figures"]
VARIABLES_DERIVE = ["retard_moyen_6m", "retard_derniere_facture", "anciennete_mois", "montant",
                    "nb_impayes_en_cours", "part_a_temps_12m"]


def _mesures(y: np.ndarray, p: np.ndarray) -> dict:
    return {"auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4), "ece": round(calibration.erreur_calibration(y, p), 4)}


def construire_artefact(lgbm, jeux: dict, dossier: Path, complements: dict | None = None) -> dict:
    """Calibre sur la validation, mesure sur le test, enregistre l'artefact de service et sa référence de dérive."""
    app, val, test = jeux["apprentissage"], jeux["validation"], jeux["test"]
    it = lgbm.best_iteration or None
    p_val = lgbm.predict(val[VARIABLES], num_iteration=it)
    cal, essais = calibration.choisir_et_ajuster(p_val, val[CIBLE].to_numpy(dtype=int), val["periode"].to_numpy())
    y = test[CIBLE].to_numpy(dtype=int)
    p_brute = lgbm.predict(test[VARIABLES], num_iteration=it)
    p_cal = cal.transformer(p_brute)
    p_app = lgbm.predict(app[VARIABLES], num_iteration=it)
    reference = monitoring.construire_reference(app, cal.transformer(p_app), VARIABLES_DERIVE)
    meta = {
        "date_entrainement": date.today().isoformat(),
        "donnees": "FICTIVES (simulateur src/generer_donnees.py, graine fixe)",
        "categories": {c: [str(v) for v in app[c].cat.categories] for c in jeux["apprentissage"].select_dtypes("category")},
        "periodes": {"apprentissage": f"{app['periode'].min()} à {app['periode'].max()}",
                     "validation": f"{val['periode'].min()} à {val['periode'].max()}",
                     "test": f"{test['periode'].min()} à {test['periode'].max()}"},
        "effectifs": {"apprentissage": len(app), "validation": len(val), "test": len(test)},
        "nb_arbres": int(lgbm.best_iteration or lgbm.num_trees()),
        "calibration": {"methode": cal.methode, "selection_sur_validation": essais},
        "metriques_test": {"brute": _mesures(y, p_brute), "calibree": _mesures(y, p_cal)},
        "reference_derive": reference,
        **(complements or {}),
    }
    return artefact.sauvegarder(dossier, lgbm, cal, meta)


def _rapport_derive(dossier: Path, a_scorer: pd.DataFrame) -> list[dict]:
    """PSI entre la référence (apprentissage) et le portefeuille courant (factures récentes, issue inconnue)."""
    service = artefact.ModeleScoring.charger(dossier)
    _, p = service.probabilites(a_scorer)
    return monitoring.rapport_derive(service.metadonnees["reference_derive"], a_scorer, p)


def executer(etapes: list[str], regenerer: bool, avec_notebook: bool) -> dict:
    debut = time.time()
    trace: dict = {"etapes": etapes}
    if "donnees" in etapes and (regenerer or not (DATA / "factures.csv").exists()):
        from src import generer_donnees
        generer_donnees.main()
        trace["donnees_regenerees"] = True
    if "features" in etapes and (regenerer or not (DATA / "dataset_modelisation.csv").exists()):
        from src import preparer_dataset
        preparer_dataset.main()
    trace["empreinte_donnees"] = suivi_experiences.empreinte_fichier(DATA / "dataset_modelisation.csv")

    besoin_modele = any(e in etapes for e in ("entrainement", "service", "equite"))
    if besoin_modele:
        from src import entrainer
        print("== Entraînement et comparaison des modèles ==")
        r = entrainer.executer()
        trace["comparaison_test"] = r["comparaison"]
        trace["oracle_test"] = r["oracle"]
        trace["lightgbm"] = {"nb_arbres": r["lightgbm"].best_iteration, "seuil_f1": round(r["seuil"], 4),
                             "parametres": {k: v for k, v in r["lightgbm"].params.items()
                                            if k in ("learning_rate", "num_leaves", "min_child_samples",
                                                     "feature_fraction", "bagging_fraction", "lambda_l2")}}
        print(pd.DataFrame(r["comparaison"]).T.to_string())

    if "backtest" in etapes:
        from src.entrainer import charger, entrainer_lightgbm
        print("\n== Validation temporelle glissante (embargo de 60 jours sur l'étiquette) ==")
        d = charger()
        connues = d[d[CIBLE].notna()].copy()
        connues[CIBLE] = connues[CIBLE].astype(int)
        params = {k: trace.get("lightgbm", {}).get("parametres", {}).get(k)
                  for k in ("num_leaves", "min_child_samples")}
        params = {k: v for k, v in params.items() if v is not None}
        plis = validation_temporelle.backtest(connues, lambda a, v: entrainer_lightgbm(a, v, params))
        trace["backtest"] = {"parametres": params, "plis": plis, "resume": validation_temporelle.resume(plis)}
        print(pd.DataFrame(plis).to_string(index=False))

    if "service" in etapes:
        print("\n== Artefact de service (calibration, référence de dérive) ==")
        meta = construire_artefact(r["lightgbm"], r["jeux"], ARTEFACTS,
                                   {"backtest": trace.get("backtest", {}).get("resume")})
        derive = _rapport_derive(ARTEFACTS, r["jeux"]["a_scorer"])
        trace["service"] = {"version": meta["version"], "calibration": meta["calibration"],
                            "metriques_test": meta["metriques_test"]}
        trace["derive_portefeuille_courant"] = derive
        print(json.dumps(meta["metriques_test"], ensure_ascii=False))
        print(f"Calibration retenue : {meta['calibration']['methode']} ; artefact {meta['version']} -> artefacts/")
        print(pd.DataFrame(derive).to_string(index=False))

    if "equite" in etapes:
        from src import equite
        print("\n== Audit d'équité du ciblage (région, type de client ; modèle servi et modèle sans région) ==")
        _, p_test = artefact.ModeleScoring.charger(ARTEFACTS).probabilites(r["jeux"]["test"])
        params = {k: r["lightgbm"].params[k] for k in ("num_leaves", "min_child_samples")}
        audit = equite.auditer(r["jeux"], p_test, params)
        (RESULTATS / "equite.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
        trace["equite"] = {"ecarts": audit["ecarts"], "ecarts_sans_region": audit["sans_region"]["ecarts_region"],
                           "metriques_test": audit["sans_region"]["metriques_test"]}
        for lignes in audit["par_groupe"].values():
            print(pd.DataFrame(lignes).to_string(index=False))
        print(pd.DataFrame(audit["sans_region"]["metriques_test"]).T.to_string())

    if "figures" in etapes:
        from src import figures
        figures.main()
    if avec_notebook:
        from src import construire_notebook
        construire_notebook.main()

    trace["duree_s"] = round(time.time() - debut, 1)
    trace["commit"] = suivi_experiences.commit_git(RACINE)
    entree = suivi_experiences.journaliser(JOURNAL, trace)
    (RESULTATS / "rapport_pipeline.json").write_text(json.dumps(entree, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nTerminé en {trace['duree_s']} s ; journal : {JOURNAL.relative_to(RACINE)}")
    return entree


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Pipeline risque d'impayés (données fictives)")
    ap.add_argument("--etapes", nargs="+", choices=ETAPES, default=ETAPES)
    ap.add_argument("--regenerer-donnees", action="store_true", help="régénère data/ même si les fichiers existent")
    ap.add_argument("--avec-notebook", action="store_true", help="réexécute aussi le notebook d'analyse")
    a = ap.parse_args(argv)
    etapes = list(a.etapes)
    if "equite" in etapes and "service" not in etapes:  # l'audit porte sur le modèle servi (artefact calibré)
        etapes.insert(etapes.index("equite"), "service")
    if "service" in etapes and "entrainement" not in etapes:
        etapes.insert(etapes.index("service"), "entrainement")
    executer(etapes, a.regenerer_donnees, a.avec_notebook)


if __name__ == "__main__":
    main()
