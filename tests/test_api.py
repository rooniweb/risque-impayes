"""API de scoring : contrat, validation des entrées, cohérence avec le modèle."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.artefact import ModeleScoring
from src.preparer_dataset import VARIABLES



@pytest.fixture()
def client(dossier_artefact, monkeypatch):
    monkeypatch.setenv("RISQUE_IMPAYES_ARTEFACTS", str(dossier_artefact))
    from src.api.app import app
    with TestClient(app) as c:
        yield c


def test_sante_et_modele(client):
    r = client.get("/sante")
    assert r.status_code == 200 and r.json()["statut"] == "ok"
    m = client.get("/modele").json()
    assert m["variables"] == VARIABLES
    assert "FICTIVES" in m["donnees"]
    assert {"brute", "calibree"} <= set(m["metriques_test"])
    assert r.json()["version_modele"] == m["version"]


def test_score_une_facture(client, facture_exemple):
    r = client.post("/score", json=facture_exemple)
    assert r.status_code == 200, r.text
    s = r.json()
    assert 0 <= s["probabilite"] <= 1 and 0 <= s["probabilite_brute"] <= 1
    assert s["niveau"] in ("Faible", "Modéré", "Élevé", "Très élevé")
    assert s["id_facture"] == "F-0001" and s["action_recommandee"]
    assert "x-duree-ms" in r.headers


def test_compte_sans_historique(client, facture_exemple):
    nouveau = {k: facture_exemple[k] for k in ("type_client", "region", "univers", "mode_paiement",
                                              "canal_facture", "nb_lignes", "contact_valide",
                                              "anciennete_mois", "mois_emission", "montant")}
    assert client.post("/score", json=nouveau).status_code == 200


@pytest.mark.parametrize("modif", [{"mode_paiement": "CHEQUE"}, {"mois_emission": 13}, {"montant": -5},
                                   {"part_a_temps_12m": 1.5}, {"variable_inconnue": 1}])
def test_entrees_invalides_rejetees(client, facture_exemple, modif):
    assert client.post("/score", json={**facture_exemple, **modif}).status_code == 422


def test_lot_et_limites(client, facture_exemple):
    r = client.post("/scores", json={"factures": [facture_exemple] * 3})
    assert r.status_code == 200 and len(r.json()["scores"]) == 3
    assert client.post("/scores", json={"factures": []}).status_code == 422
    assert client.post("/scores", json={"factures": [facture_exemple] * 1001}).status_code == 422


def test_api_identique_au_modele(client, dossier_artefact, table):
    """La probabilité brute renvoyée par l'API est celle du booster sur la même facture."""
    service = ModeleScoring.charger(dossier_artefact)
    ligne = table.iloc[40][VARIABLES].to_dict()
    attendu = service.modele.predict(service.preparer([ligne])[VARIABLES])[0]
    corps = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in ligne.items()}
    for k in ("contact_valide", "derniere_facture_payee"):
        corps[k] = None if corps[k] is None else bool(corps[k])
    for k in ("nb_lignes", "mois_emission", "nb_factures_passees", "nb_impayes_en_cours", "nb_impayes_60j_12m"):
        corps[k] = int(corps[k])
    corps = {k: v for k, v in corps.items() if v is not None}
    r = client.post("/score", json=corps)
    assert r.status_code == 200, r.text
    assert r.json()["probabilite_brute"] == pytest.approx(attendu, abs=1e-4)


def test_explication_additive(client, dossier_artefact, facture_exemple):
    """Valeur de base + somme de TOUTES les contributions = logit de la probabilité brute (propriété SHAP)."""
    r = client.post("/expliquer?nb_variables=23", json={"factures": [facture_exemple]})
    assert r.status_code == 200, r.text
    e = r.json()["explications"][0]
    assert len(e["contributions"]) == 23
    logit = e["valeur_de_base"] + sum(c["contribution"] for c in e["contributions"])
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(e["probabilite_brute"], abs=1e-3)
    assert client.post("/expliquer?nb_variables=0", json={"factures": [facture_exemple]}).status_code == 422


def test_artefact_du_depot_se_charge():
    """L'artefact versionné (entraîné sur le jeu fictif complet) se charge et note une facture."""
    from src.artefact import DOSSIER_DEFAUT
    if not (DOSSIER_DEFAUT / "metadonnees.json").exists():
        pytest.skip("artefacts/ absent : lancer python -m src.pipeline")
    service = ModeleScoring.charger(DOSSIER_DEFAUT)
    from src.api.schemas import Facture
    f = Facture(**Facture.model_config["json_schema_extra"]["example"])
    s = service.scorer([f.variables()])[0]
    assert 0 <= s["probabilite"] <= 1
