"""Audit d'équité : règle de ciblage, mesures par groupe, modèle sans région."""
import numpy as np
import pytest

from src import equite
from src.preparer_dataset import CIBLE


def test_ciblage_mois_par_mois():
    # Le mois B a des scores bien plus faibles : il reçoit quand même ses 20 % de relances
    periodes = np.array(["A"] * 10 + ["B"] * 10)
    scores = np.concatenate([np.linspace(0.5, 0.9, 10), np.linspace(0.01, 0.1, 10)])
    cible = equite.cibler(periodes, scores, capacite=0.2)
    assert cible.sum() == 4
    assert set(np.flatnonzero(cible)) == {8, 9, 18, 19}


def test_mesures_cas_construit():
    y = np.array([1, 1, 0, 0, 0])
    proba = np.array([0.9, 0.2, 0.8, 0.1, 0.05])
    cible = np.array([True, False, True, False, False])
    m = equite.mesures_groupe(y, proba, cible)
    assert m["factures"] == 5 and m["taux_impaye"] == 0.4 and m["taux_ciblage"] == 0.4
    assert m["rappel"] == 0.5 and m["precision"] == 0.5 and m["taux_faux_positifs"] == pytest.approx(0.3333)
    assert m["auc"] == pytest.approx(5 / 6, abs=1e-4)
    # Groupe sans impayé : rappel et AUC non définis, pas d'erreur
    sans_impaye = equite.mesures_groupe(np.zeros(3), np.array([0.1, 0.2, 0.3]), np.array([True, False, False]))
    assert sans_impaye["rappel"] is None and sans_impaye["auc"] is None and sans_impaye["taux_faux_positifs"] > 0
    assert equite.ecarts([{**m, "groupe": "a"}, {**sans_impaye, "groupe": "b"}])["rappel"] == 0.0


def test_audit_sur_jeu_fictif(jeux, modele):
    test = jeux["test"]
    proba = modele.predict(test[modele.feature_name()], num_iteration=modele.best_iteration)
    audit = equite.auditer(jeux, proba, {"num_leaves": 15, "min_child_samples": 50})
    cible = equite.cibler(test["periode"].to_numpy(), proba)
    for attribut, lignes in audit["par_groupe"].items():
        # Les groupes forment une partition du test : effectifs et relances se retrouvent au total
        assert sum(ligne["factures"] for ligne in lignes) == len(test)
        assert {ligne["groupe"] for ligne in lignes} == set(test[attribut].astype(str))
        assert sum(ligne["taux_ciblage"] * ligne["factures"] for ligne in lignes) == pytest.approx(cible.sum(), abs=1)
    assert audit["ensemble"]["taux_impaye"] == pytest.approx(test[CIBLE].mean(), abs=1e-4)
    sans = audit["sans_region"]
    assert sans["metriques_test"]["avec_region"]["auc"] == pytest.approx(audit["ensemble"]["auc"], abs=1e-4)
    assert len(sans["par_region"]) == len(audit["par_groupe"]["region"])
    sans_region, variables = equite.entrainer_sans(jeux["apprentissage"], jeux["validation"], {}, ["region"])
    assert "region" not in variables and "region" not in sans_region.feature_name()
