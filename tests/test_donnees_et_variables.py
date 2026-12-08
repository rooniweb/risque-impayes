"""Simulateur reproductible et variables calculées sans fuite d'information."""
import numpy as np
import pandas as pd

from src import generer_donnees, preparer_dataset
from src.preparer_dataset import CIBLE, VARIABLES


def test_simulateur_reproductible():
    a = generer_donnees.generer(nb_comptes=50, graine=3)
    b = generer_donnees.generer(nb_comptes=50, graine=3)
    pd.testing.assert_frame_equal(a[0], b[0])
    pd.testing.assert_frame_equal(a[1], b[1])
    c = generer_donnees.generer(nb_comptes=50, graine=4)
    assert not a[1]["montant"].equals(c[1]["montant"])


def test_cible_inconnue_si_horizon_non_atteint(donnees_brutes):
    _, f = donnees_brutes
    pas_encore = f["date_echeance"] + pd.Timedelta(days=60) > generer_donnees.DATE_OBSERVATION
    assert f.loc[pas_encore, CIBLE].isna().all()
    assert f.loc[~pas_encore, CIBLE].notna().all()
    taux = f[CIBLE].dropna().astype(int).mean()
    assert 0.05 < taux < 0.40  # ordre de grandeur plausible sur un petit échantillon fictif


def test_table_une_ligne_par_facture(donnees_brutes, table):
    _, f = donnees_brutes
    assert len(table) == len(f)
    assert table["id_facture"].is_unique
    assert set(VARIABLES) <= set(table.columns)


def _compte(soldes: list[str | None]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Un compte, des factures émises le 3 de chaque mois, échéance à +15 jours."""
    emission = pd.date_range("2025-01-01", periods=len(soldes), freq="MS") + pd.Timedelta(days=2)
    f = pd.DataFrame({"id_facture": range(1, len(soldes) + 1), "id_compte": 1,
                      "periode": [(e - pd.DateOffset(months=1)).strftime("%Y-%m") for e in emission],
                      "date_emission": emission, "date_echeance": emission + pd.Timedelta(days=15),
                      "montant": 10000, "date_solde": pd.to_datetime(soldes)})
    f["delai_paiement_jours"] = (f["date_solde"] - f["date_echeance"]).dt.days
    f[CIBLE] = 0
    c = pd.DataFrame({"id_compte": [1], "type_client": ["PARTICULIER"], "region": ["Dakar"], "univers": ["MOBILE"],
                      "nb_lignes": [1], "mode_paiement": ["ESPECES"], "canal_facture": ["SMS"], "contact_valide": [1],
                      "date_ouverture": [pd.Timestamp("2020-01-01")]})
    return c, f


def test_facture_payee_apres_emission_vue_comme_impayee():
    # Facture 1 (échéance 18/01) payée le 20/02, donc APRÈS l'émission de la facture 2 (03/02).
    c, f = _compte(["2025-02-20", "2025-03-01", None])
    t = preparer_dataset.construire(c, f).set_index("id_facture")
    assert t.loc[2, "derniere_facture_payee"] == 0
    assert t.loc[2, "nb_impayes_en_cours"] == 1
    assert t.loc[2, "retard_derniere_facture"] == (pd.Timestamp("2025-02-03") - pd.Timestamp("2025-01-18")).days
    # Au 03/03, la facture 1 est soldée (retard réel 33 j) et la facture 2 aussi (payée le 01/03).
    assert t.loc[3, "nb_impayes_en_cours"] == 0
    assert t.loc[3, "retard_max_6m"] == 33


def test_aucune_fuite_du_futur(donnees_brutes):
    """Modifier les paiements postérieurs à une émission ne change pas les variables de cette facture."""
    comptes, f = donnees_brutes
    compte = f["id_compte"].value_counts().index[0]
    g = f[f["id_compte"] == compte].sort_values("date_emission").reset_index(drop=True)
    coupe = g["date_emission"].iloc[len(g) // 2]
    modifie = f.copy()
    futur = (modifie["id_compte"] == compte) & (modifie["date_solde"] > coupe)
    modifie.loc[futur, "date_solde"] = pd.NaT
    a = preparer_dataset.construire(comptes, f)
    b = preparer_dataset.construire(comptes, modifie)
    sel = (a["id_compte"] == compte) & (a["date_emission"] <= coupe)
    num = preparer_dataset.NUMERIQUES
    np.testing.assert_allclose(a.loc[sel, num].to_numpy(float), b.loc[sel, num].to_numpy(float), equal_nan=True)
