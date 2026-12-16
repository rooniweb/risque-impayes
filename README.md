# Risque d'impayés — scoring LightGBM servi par une API

[![CI](https://github.com/rooniweb/risque-impayes/actions/workflows/ci.yml/badge.svg)](https://github.com/rooniweb/risque-impayes/actions/workflows/ci.yml)

Prédire, dès l'émission d'une facture télécom, la probabilité qu'elle reste impayée 60 jours après l'échéance,
pour concentrer les relances de recouvrement là où elles évitent le plus d'impayés.
**Données entièrement fictives** et reproductibles (simulateur à graine fixe).

- Étude de cas (problème, démarche, résultats, limites) : [CONTEXTE_PROJET.md](CONTEXTE_PROJET.md)
- Exigences produit, métriques, feuille de route : [docs/PRD.md](docs/PRD.md)
- Conception technique (architecture, évaluation, API, dérive, équité) : [docs/TRD.md](docs/TRD.md)

## Architecture

![Architecture de Risque d'impayés](docs/schema-architecture.svg)

<sub>Schéma modifiable : ouvrir <code>docs/schema-architecture.excalidraw</code> sur <a href="https://excalidraw.com">excalidraw.com</a>.</sub>

## Résultats (données fictives, mesurés par `python -m src.pipeline`)

Test : 14 050 factures des périodes 2026-03 à 2026-07, jamais vues à l'apprentissage.

| Modèle | AUC | PR-AUC | Rappel dans les 20 % les plus risquées | Brier |
|---|---|---|---|---|
| Règle métier | 0,650 | 0,280 | 35,3 % | — |
| Régression logistique | 0,728 | 0,363 | 44,9 % | 0,122 |
| **LightGBM (servi par l'API)** | **0,725** | **0,364** | **45,2 %** | **0,122** |
| Oracle (vraie probabilité du simulateur, plafond) | 0,797 | 0,517 | 55,1 % | 0,106 |

- Validation temporelle glissante sur 5 trimestres, avec embargo de 60 jours sur l'étiquette : AUC 0,731 ± 0,007.
- Calibration : ECE 0,010 sur le test ; Platt et isotonique n'améliorent pas la validation, l'identité est retenue.
- Ces valeurs ne disent rien de la performance sur des données réelles.
- La CI rejoue `python -m src.pipeline` et vérifie que le modèle, la calibration et ces résultats sont retrouvés à
  l'identique (seule la date d'entraînement, reprise dans la version de l'artefact, change).

## Ce qui est livré

| Jalon | Contenu | Statut |
|---|---|---|
| J0 — Étude | Simulateur, variables sans fuite, comparaison de modèles, SHAP, simulation de campagne, notebook, démo web | Livré |
| J1 — Service ML | Pipeline en une commande, backtest avec embargo, calibration, artefact versionné, API FastAPI, 25 tests, Dockerfile, journal d'expériences, PSI | Livré |
| J3 (en partie) — Intégration continue | GitHub Actions : lint ruff et 25 tests, pipeline rejoué et comparé aux fichiers versionnés, image Docker construite et testée (démarrage, `/sante`, `/score`, refus d'une entrée invalide, utilisateur non root) | Livré |
| J2 à J4 | Variables calculées par l'API depuis l'historique brut, réentraînement planifié, audit d'équité, MLflow et traces de l'API, test A/B et uplift | Prévu — voir [docs/PRD.md §9](docs/PRD.md#9-feuille-de-route) |

## Structure
```
risque-impayes/
├── .github/workflows/ci.yml      # lint, tests, reproductibilité du pipeline, image Docker
├── docs/PRD.md, docs/TRD.md      # exigences produit et conception technique
├── src/
│   ├── pipeline.py               # orchestration en ligne de commande
│   ├── generer_donnees.py        # simulateur de comptes et de factures (graine fixe)
│   ├── preparer_dataset.py       # variables calculées à la date d'émission (sans fuite)
│   ├── entrainer.py              # règle métier, régression logistique, LightGBM, évaluation, export
│   ├── validation_temporelle.py  # backtest glissant avec embargo sur l'étiquette
│   ├── calibration.py            # Platt / isotonique / identité, ECE
│   ├── artefact.py               # artefact de service et ModeleScoring (score, niveau, SHAP)
│   ├── monitoring.py             # dérive (PSI)
│   ├── suivi_experiences.py      # journal JSONL des exécutions
│   ├── api/                      # FastAPI + schémas Pydantic
│   ├── figures.py, construire_notebook.py
├── tests/                        # pytest
├── artefacts/                    # modèle servi, calibrateur, métadonnées (produits par le pipeline)
├── data/                         # comptes, factures, table de modélisation, vérité cachée (fictifs)
├── resultats/                    # resultats.json, figures, experiences.jsonl, rapport_pipeline.json
├── notebooks/                    # l'étude pas à pas, exécutée
├── demo/                         # page web autonome (modèle évalué dans le navigateur)
└── Dockerfile
```

## Reproduire
Python 3.13 recommandé (LightGBM 4.7.0 plante sous Windows : la version 4.6.0 est figée).
```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt      # Windows : .venv/Scripts/python
```
Pipeline complet (réutilise `data/` s'il existe ; ≈ 25 s) :
```bash
.venv/bin/python -m src.pipeline
.venv/bin/python -m src.pipeline --regenerer-donnees --avec-notebook   # tout, depuis zéro
.venv/bin/python -m src.pipeline --etapes backtest                      # une seule étape
```
Tests et lint (les mêmes commandes que la CI) :
```bash
.venv/bin/python -m pytest
.venv/bin/ruff check .
```

## API de scoring
```bash
.venv/bin/uvicorn src.api.app:app --port 8000     # documentation interactive : http://localhost:8000/docs
```
| Méthode | Chemin | Rôle |
|---|---|---|
| GET | `/sante` | État et version du modèle |
| GET | `/modele` | Variables, catégories, niveaux de risque, métriques mesurées |
| POST | `/score` | Une facture → probabilité calibrée, niveau, action recommandée |
| POST | `/scores` | Lot de 1 000 factures au plus |
| POST | `/expliquer` | Scores + contributions SHAP des variables les plus influentes |

```bash
curl -s -X POST localhost:8000/score -H "content-type: application/json" -d '{
  "type_client": "PARTICULIER", "region": "Dakar", "univers": "MOBILE", "mode_paiement": "ESPECES",
  "canal_facture": "SMS", "nb_lignes": 1, "contact_valide": false, "anciennete_mois": 14,
  "mois_emission": 6, "montant": 12500, "retard_derniere_facture": 25, "derniere_facture_payee": false,
  "nb_impayes_en_cours": 1, "montant_impaye_en_cours": 11800}'
```
Docker (image construite et testée par la CI, jamais publiée dans un registre ; voir [docs/TRD.md §9](docs/TRD.md#9-déploiement)) :
```bash
docker build -t risque-impayes-api . && docker run -p 8000:8000 risque-impayes-api
```

## Voir la démo
```bash
python -m http.server 8091 --directory demo
```
puis ouvrir http://localhost:8091. La page lit `resultats.json` et `modele_web.json` ; elle vérifie au chargement que
son moteur JavaScript retrouve les probabilités calculées par LightGBM en Python (écart maximal 0,00005).
