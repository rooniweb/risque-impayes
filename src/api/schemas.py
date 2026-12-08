"""Schémas Pydantic de l'API de scoring.

Une facture est décrite par les variables calculées À LA DATE D'ÉMISSION (voir DICTIONNAIRE_DONNEES.md).
Les variables d'historique sont facultatives : absentes (null) pour un compte sans historique, comme à l'apprentissage.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TypeClient = Literal["PARTICULIER", "PROFESSIONNEL", "ENTREPRISE"]
Region = Literal["Dakar", "Kaolack", "Louga", "Saint-Louis", "Tambacounda", "Thiès", "Touba", "Ziguinchor"]
Univers = Literal["MOBILE", "FIBRE", "BOX_4G", "FIXE"]
ModePaiement = Literal["MOBILE_MONEY", "ESPECES", "PRELEVEMENT", "CARTE", "VIREMENT"]
CanalFacture = Literal["SMS", "EMAIL", "PAPIER"]

NB_MAX_FACTURES = 1000


def _retard():
    return Field(default=None, ge=-365, le=3650, description="En jours (négatif = payé en avance)")


class Facture(BaseModel):
    """Variables d'une facture à la date d'émission."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "id_facture": "F-0001", "type_client": "PARTICULIER", "region": "Dakar", "univers": "MOBILE",
        "mode_paiement": "ESPECES", "canal_facture": "SMS", "nb_lignes": 1, "contact_valide": False,
        "anciennete_mois": 14.0, "mois_emission": 6, "montant": 12500, "ratio_montant_6m": 1.1,
        "nb_factures_passees": 13, "retard_moyen_6m": 18.5, "retard_max_6m": 40, "retard_derniere_facture": 25,
        "tendance_retard": 6.0, "part_a_temps_12m": 0.25, "nb_impayes_en_cours": 1, "montant_impaye_en_cours": 11800,
        "derniere_facture_payee": False, "retard_habituel_12m": 12, "jours_depuis_dernier_paiement": 41,
        "nb_impayes_60j_12m": 0}})

    id_facture: str | None = Field(default=None, max_length=64, description="Identifiant renvoyé tel quel")
    type_client: TypeClient
    region: Region
    univers: Univers
    mode_paiement: ModePaiement
    canal_facture: CanalFacture
    nb_lignes: int = Field(ge=1, le=10_000)
    contact_valide: bool
    anciennete_mois: float = Field(ge=0, le=1200)
    mois_emission: int = Field(ge=1, le=12)
    montant: float = Field(gt=0, le=1e9, description="Montant en FCFA")
    ratio_montant_6m: float | None = Field(default=None, ge=0, le=1000)
    nb_factures_passees: int = Field(default=0, ge=0, le=10_000)
    retard_moyen_6m: float | None = _retard()
    retard_max_6m: float | None = _retard()
    retard_derniere_facture: float | None = _retard()
    tendance_retard: float | None = Field(default=None, ge=-4000, le=4000)
    part_a_temps_12m: float | None = Field(default=None, ge=0, le=1)
    nb_impayes_en_cours: int = Field(default=0, ge=0, le=10_000)
    montant_impaye_en_cours: float = Field(default=0, ge=0, le=1e10)
    derniere_facture_payee: bool | None = None
    retard_habituel_12m: float | None = _retard()
    jours_depuis_dernier_paiement: float | None = Field(default=None, ge=0, le=36_500)
    nb_impayes_60j_12m: int = Field(default=0, ge=0, le=12)

    def variables(self) -> dict:
        d = self.model_dump(exclude={"id_facture"})
        for k in ("contact_valide", "derniere_facture_payee"):
            d[k] = None if d[k] is None else int(d[k])
        return d


class LotFactures(BaseModel):
    model_config = ConfigDict(extra="forbid")
    factures: list[Facture] = Field(min_length=1, max_length=NB_MAX_FACTURES)


class Score(BaseModel):
    id_facture: str | None
    probabilite: float = Field(description="Probabilité calibrée d'impayé à 60 jours après l'échéance")
    probabilite_brute: float = Field(description="Sortie du modèle avant calibration")
    niveau: Literal["Faible", "Modéré", "Élevé", "Très élevé"]
    action_recommandee: str


class Scores(BaseModel):
    version_modele: str
    scores: list[Score]


class Contribution(BaseModel):
    variable: str
    valeur: float | str | None
    contribution: float = Field(description="Contribution SHAP en log-odds (positive = augmente le risque)")


class Explication(Score):
    valeur_de_base: float
    contributions: list[Contribution]


class Explications(BaseModel):
    version_modele: str
    explications: list[Explication]


class Sante(BaseModel):
    statut: Literal["ok"]
    version_modele: str


class InfosModele(BaseModel):
    version: str
    date_entrainement: str
    donnees: str
    variables: list[str]
    categories: dict[str, list[str]]
    niveaux: list[dict]
    calibration: dict
    metriques_test: dict
    periodes: dict
    backtest: dict | None = None
