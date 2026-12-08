"""Calibration, dérive (PSI), validation temporelle et journal des expériences."""
import json

import numpy as np
import pandas as pd
import pytest

from src import monitoring, suivi_experiences, validation_temporelle
from src.calibration import Calibrateur, choisir_et_ajuster, erreur_calibration
from src.preparer_dataset import CIBLE


@pytest.fixture()
def proba_mal_calibree():
    r = np.random.default_rng(0)
    vraie = r.uniform(0.02, 0.6, 20_000)
    y = (r.random(20_000) < vraie).astype(int)
    return np.clip(vraie * 1.5, 0, 0.99), y  # surestime systématiquement le risque


@pytest.mark.parametrize("methode", ["platt", "isotonique"])
def test_calibration_reduit_l_erreur(proba_mal_calibree, methode):
    p, y = proba_mal_calibree
    cal = Calibrateur.ajuster(p, y, methode)
    assert erreur_calibration(y, cal.transformer(p)) < erreur_calibration(y, p) / 3
    # Monotone : l'ordre des factures (donc l'AUC) est conservé
    grille = np.linspace(0, 1, 101)
    assert np.all(np.diff(cal.transformer(grille)) >= -1e-12)
    # Aller-retour JSON
    relu = Calibrateur.depuis_dict(json.loads(json.dumps(cal.vers_dict())))
    np.testing.assert_allclose(relu.transformer(p), cal.transformer(p))


def test_choix_calibration_sur_mois(proba_mal_calibree):
    p, y = proba_mal_calibree
    mois = np.repeat(["2026-01", "2026-02", "2026-03", "2026-04"], len(p) // 4)
    cal, essais = choisir_et_ajuster(p, y, mois)
    assert {e["methode"] for e in essais} == {"identite", "platt", "isotonique"}
    assert cal.methode != "identite"


def test_methode_inconnue():
    with pytest.raises(ValueError):
        Calibrateur("magique")


def test_psi():
    r = np.random.default_rng(1)
    ref = r.normal(0, 1, 50_000)
    bornes = monitoring.bornes_reference(ref)
    rep_ref = monitoring.repartition(ref, bornes)
    assert monitoring.psi(rep_ref, monitoring.repartition(r.normal(0, 1, 50_000), bornes)) < 0.01
    decale = monitoring.psi(rep_ref, monitoring.repartition(r.normal(1, 1, 50_000), bornes))
    assert decale > 0.25 and monitoring.niveau_psi(decale) == "forte"
    # Les valeurs manquantes ont leur propre case
    avec_nan = np.where(r.random(50_000) < 0.3, np.nan, r.normal(0, 1, 50_000))
    assert monitoring.repartition(avec_nan, bornes)[-1] == pytest.approx(0.3, abs=0.01)


def test_plis_respectent_l_embargo(table):
    connues = table[table[CIBLE].notna()].copy()
    connues[CIBLE] = connues[CIBLE].astype(int)
    plis = list(validation_temporelle.plis(connues))
    assert len(plis) >= 3
    for origine, app, val, test in plis:
        t = pd.Timestamp(origine)
        for jeu in (app, val):  # aucune étiquette inconnue au jour T
            assert (jeu["date_echeance"] + pd.Timedelta(days=60) < t).all()
        assert app["date_emission"].max() < val["date_emission"].min()
        assert (test["date_emission"] >= t).all()
        assert set(app["id_facture"]).isdisjoint(test["id_facture"])


def test_journal_experiences(tmp_path):
    chemin = tmp_path / "exp.jsonl"
    suivi_experiences.journaliser(chemin, {"auc": 0.7})
    suivi_experiences.journaliser(chemin, {"auc": 0.71})
    lignes = suivi_experiences.lire(chemin)
    assert [l["auc"] for l in lignes] == [0.7, 0.71] and "horodatage" in lignes[0]


def test_empreinte_independante_des_fins_de_ligne(tmp_path):
    (tmp_path / "a.csv").write_bytes(b"x,y\r\n1,2\r\n")
    (tmp_path / "b.csv").write_bytes(b"x,y\n1,2\n")
    assert suivi_experiences.empreinte_fichier(tmp_path / "a.csv") == \
        suivi_experiences.empreinte_fichier(tmp_path / "b.csv")
