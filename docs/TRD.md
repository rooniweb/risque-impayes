# TRD — Conception technique du service de scoring du risque d'impayé

| | |
|---|---|
| Statut | Version 1.2 — décrit le jalon J1, l'intégration continue (J3) et l'audit d'équité (J2) **livrés** ; les éléments **prévus** sont signalés comme tels |
| Données | **Entièrement fictives**, produites par `src/generer_donnees.py` (graine 42) |
| Documents liés | [PRD.md](PRD.md) · [CONTEXTE_PROJET.md](../CONTEXTE_PROJET.md) · [DICTIONNAIRE_DONNEES.md](../DICTIONNAIRE_DONNEES.md) |

Les chiffres cités ici sont ceux de l'exécution de `python -m src.pipeline` enregistrée dans
`resultats/rapport_pipeline.json` et `resultats/experiences.jsonl` ; ceux de l'audit d'équité (§12) proviennent de
`resultats/equite.json`. Ils ne valent que pour les données fictives.

---

## 1. Architecture

![Architecture du service de scoring](schema-architecture.svg)

<sub>Source modifiable : <code>docs/schema-architecture.excalidraw</code>, à ouvrir sur <a href="https://excalidraw.com">excalidraw.com</a>.</sub>

Hors ligne, `python -m src.pipeline` enchaîne simulateur → variables à la date d'émission → comparaison des modèles
→ backtest → calibration et artefact → audit d'équité, et écrit `data/`, `artefacts/`, `resultats/` et la démo.
En ligne, l'API FastAPI charge l'artefact au démarrage, valide chaque requête (Pydantic) et renvoie la probabilité
calibrée, le niveau de risque, l'action recommandée et, sur demande, les contributions SHAP.

### Organisation du code

| Module | Rôle |
|---|---|
| `src/generer_donnees.py` | Simulateur de comptes et de factures (mécanisme caché, voir §2) |
| `src/preparer_dataset.py` | Table de modélisation : 23 variables calculées à la date d'émission |
| `src/entrainer.py` | Découpage temporel, règle métier, régression logistique, LightGBM, métriques, SHAP, simulation de campagne, export de la démo |
| `src/validation_temporelle.py` | Backtest glissant avec embargo sur l'étiquette |
| `src/calibration.py` | Calibrateurs (JSON), sélection, ECE |
| `src/artefact.py` | Sauvegarde / chargement de l'artefact, `ModeleScoring` (score, niveau, explication) |
| `src/monitoring.py` | PSI, référence de dérive, rapport |
| `src/equite.py` | Audit d'équité du ciblage par région et type de client, comparaison avec un modèle sans région (§12) |
| `src/suivi_experiences.py` | Journal JSONL : commit, empreinte des données, paramètres, métriques |
| `src/pipeline.py` | Orchestration en ligne de commande |
| `src/api/` | Schémas Pydantic et application FastAPI |
| `src/figures.py`, `src/construire_notebook.py` | Figures et notebook de l'étude (J0) |
| `tests/` | 28 tests pytest (données, variables, évaluation, équité, API) |
| `.github/workflows/ci.yml` | Intégration continue : lint, tests, pipeline rejoué, image Docker (voir §13) |

## 2. Données fictives

### 2.1 Génération

5 000 comptes postpayés, 100 885 factures mensuelles (périodes janvier 2024 à septembre 2026). Le simulateur
(`generer_donnees.py`) produit un comportement de paiement réaliste à partir d'un mécanisme **caché** :

- **risque de base par compte** : mode de paiement, type de client, région, canal de facture, effet individuel aléatoire ;
- **interaction** : une facture envoyée par SMS ou e-mail à un contact invalide n'arrive jamais (risque fortement accru) ;
- **état de difficulté** (chaîne de Markov) qui apparaît et dure quelques mois, avec un poids qui dépend du profil ;
- **effets de calendrier** (mois de fête, rentrée, fin d'année) et **factures anormalement élevées** ;
- **résiliation** plus fréquente après un impayé (biais de survie réaliste dans l'historique).

La « vraie » probabilité de chaque facture est écrite dans `data/verite_cachee.csv`. Elle n'existe que parce que les
données sont simulées ; elle sert **uniquement** à calculer le plafond atteignable (« oracle ») et n'entre jamais dans
l'apprentissage.

### 2.2 Cible et censure

`risque_impaye = 1` si la facture n'est pas soldée 60 jours après l'échéance. La date d'observation est le 31/10/2026 :
les factures dont l'échéance + 60 jours dépasse cette date ont une cible **inconnue** (5 294 factures). Elles forment
le « portefeuille courant » que le modèle note, et servent de population courante pour le suivi de dérive.
Taux d'impayé sur les 95 591 factures à cible connue : 17,2 %.

### 2.3 Reproductibilité

- Graine fixe ; `generer(nb_comptes, graine)` est déterministe (testé).
- Le pipeline réutilise `data/` s'il existe ; `--regenerer-donnees` force la régénération.
- Empreinte SHA-256 de la table de modélisation (fins de ligne normalisées) inscrite dans le journal :
  `17f14fafe289b27d` pour l'exécution de référence.

## 3. Variables

23 variables (5 catégorielles, 18 numériques), détaillées dans [DICTIONNAIRE_DONNEES.md](../DICTIONNAIRE_DONNEES.md).

**Règle anti-fuite** : pour une facture émise le jour E, seules les informations connues le jour E sont utilisées.
Une facture précédente payée après E est vue comme « encore impayée, avec (E − échéance) jours de retard ».
Utiliser la date de solde finale gonflerait artificiellement les performances. Deux tests le vérifient : un cas construit
à la main, et un test de propriété (effacer les paiements postérieurs à une date ne change aucune variable des
factures émises avant cette date).

Familles : profil du compte (type, région, offre, mode de paiement, canal, lignes, validité du contact, ancienneté),
facture (montant, ratio au montant habituel, mois), comportement passé (retards moyen, maximal, dernier, tendance,
régularité sur 12 mois, rythme habituel, jours depuis le dernier paiement), encours (nombre et montant des impayés en
cours, impayés à 60 jours constatés).

## 4. Modèles

| Modèle | Détails |
|---|---|
| Règle métier | Score = pire retard sur 6 factures + 30 × nombre d'impayés en cours |
| Régression logistique | Imputation médiane + indicateurs de manquants, standardisation, one-hot, C = 0,5 |
| **LightGBM** (servi) | `objective=binary`, `learning_rate=0.03`, `num_leaves=31`, `min_child_samples=200`, `feature_fraction=0.8`, `bagging_fraction=0.8`, `lambda_l2=5`, arrêt anticipé (100 itérations) sur l'AUC de validation → 213 arbres. Catégories natives, valeurs manquantes natives |

`num_leaves` et `min_child_samples` sont choisis par une grille 3 × 3 jugée sur l'AUC de **validation** ; le test n'est
jamais utilisé pour un choix.

## 5. Explicabilité

- Contributions **SHAP** calculées par l'algorithme TreeSHAP intégré à LightGBM (`predict(pred_contrib=True)`) :
  valeurs exactes pour les arbres, sans dépendance supplémentaire. La bibliothèque `shap` n'apporterait que des
  graphiques ; elle n'est pas utilisée.
- Global : importance = moyenne des |SHAP| sur le test. En tête (données fictives) : mode de paiement (0,266),
  facture précédente déjà payée (0,187), retard de la facture précédente (0,148), retard moyen sur 6 mois (0,140),
  validité du contact (0,095).
- Local : `POST /expliquer` renvoie, pour chaque facture, la valeur de base et les contributions les plus fortes
  (en log-odds de la probabilité brute). Propriété vérifiée par test : base + Σ contributions = logit(p brute).
- Une contribution explique le **modèle**, pas une causalité : « contact invalide » augmente le score parce que le
  simulateur en a fait une cause, ce qui ne serait pas acquis sur des données réelles.

## 6. Protocole d'évaluation

### 6.1 Découpage principal (étude et modèle servi)

| Jeu | Périodes | Factures | Usage |
|---|---|---|---|
| Apprentissage | 2024-01 à 2025-11 | 72 823 | Ajustement |
| Validation | 2025-12 à 2026-02 | 8 718 | Arrêt anticipé, grille, seuil F1, choix et ajustement de la calibration |
| Test | 2026-03 à 2026-07 | 14 050 | Mesure finale uniquement |

Limite connue : ce découpage ne tient pas compte du délai de connaissance de l'étiquette (les étiquettes des dernières
factures d'apprentissage n'étaient pas encore connues au début de la validation). Le backtest ci-dessous le corrige.

### 6.2 Validation temporelle glissante (backtest)

Pour chaque origine T (début de trimestre) : apprentissage et validation = factures dont **échéance + 60 jours < T**
(étiquette réellement connue à T), validation = les 3 derniers mois de cet ensemble, test = factures émises dans
[T, T + 3 mois). Hyperparamètres du modèle retenu, arrêt anticipé propre à chaque pli.

| Origine | Apprentissage | Validation | Test | Taux d'impayé test | AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| 2025-04-01 | 30 179 | 9 472 | 9 163 | 15,9 % | 0,730 | 0,350 | 0,120 | 0,010 |
| 2025-07-01 | 39 651 | 9 244 | 8 983 | 18,7 % | 0,730 | 0,408 | 0,134 | 0,013 |
| 2025-10-01 | 48 895 | 9 116 | 8 855 | 16,3 % | 0,745 | 0,396 | 0,119 | 0,007 |
| 2026-01-01 | 58 011 | 8 916 | 8 718 | 15,9 % | 0,724 | 0,352 | 0,121 | 0,027 |
| 2026-04-01 | 66 927 | 8 820 | 8 553 | 17,3 % | 0,726 | 0,386 | 0,127 | 0,018 |
| **Moyenne (écart-type)** | | | | | **0,731 (0,007)** | **0,378 (0,023)** | **0,124 (0,006)** | **0,015 (0,007)** |

Lecture : la performance est stable d'un trimestre à l'autre ; l'embargo ne la dégrade pas sensiblement par rapport au
découpage principal (AUC 0,725). Biais résiduel à signaler : les deux hyperparamètres ont été choisis sur la validation
du découpage principal, qui recouvre une partie des tests des plis 2026-01 et 2026-04 (grille à refaire dans chaque pli
au jalon J2).

### 6.3 Métriques et résultats

Définitions dans le [PRD §7](PRD.md#7-métriques). Sur le test (données fictives) : AUC 0,725, PR-AUC 0,364,
lift × 2,75 à 10 %, rappel 45,2 % à 20 %, Brier 0,122 ; oracle AUC 0,797. Au seuil F1 choisi sur la validation (0,22) :
précision 34,2 %, rappel 50,4 %.

### 6.4 Calibration

La méthode est choisie **dans la validation** : ajustement sur ses premiers mois, Brier mesuré sur les suivants ;
la méthode gagnante est réajustée sur toute la validation, puis mesurée sur le test.

| Méthode | Brier (fin de validation) | ECE (fin de validation) |
|---|---|---|
| **Identité (retenue)** | **0,11653** | **0,0065** |
| Platt | 0,11679 | 0,0116 |
| Isotonique | 0,11700 | 0,0102 |

La sortie de LightGBM (objectif log-loss, régularisé) est déjà bien calibrée : la calibration n'apporte rien ici et
l'identité est retenue. Sur le test : ECE 0,010, Brier 0,1216. Le mécanisme reste en place pour les réentraînements
futurs ; un test vérifie qu'il corrige un modèle volontairement mal calibré.

## 7. Artefact et versionnement

`artefacts/` contient `modele_lightgbm.txt` (format natif, arbres retenus uniquement), `calibrateur.json` et
`metadonnees.json` : version (`date-empreinte`, ex. `2026-12-08-2bf4f6417972`), variables et catégories attendues,
niveaux de risque et actions, périodes et effectifs, métriques test brutes et calibrées, résumé du backtest, référence
de dérive. Aucun pickle : l'artefact se relit sans exécuter de code. La version est renvoyée par chaque réponse de l'API.

## 8. API

Lancement : `uvicorn src.api.app:app --port 8000` ; documentation OpenAPI interactive sur `/docs`.

| Méthode | Chemin | Rôle |
|---|---|---|
| GET | `/sante` | État et version du modèle |
| GET | `/modele` | Métadonnées : variables, catégories, niveaux, calibration, métriques mesurées (données fictives), backtest |
| POST | `/score` | Une facture → probabilité calibrée, probabilité brute, niveau, action recommandée |
| POST | `/scores` | Lot de 1 à 1 000 factures |
| POST | `/expliquer?nb_variables=5` | Lot → scores + valeur de base + contributions SHAP principales (1 à 23) |

**Contrat d'entrée** (`src/api/schemas.py`) : catégories fermées (`Literal`), bornes numériques, champs inconnus
refusés (`extra="forbid"`), variables d'historique facultatives (`null` pour un compte sans historique, comme à
l'apprentissage). Toute violation → 422 avec le détail Pydantic. `id_facture` facultatif, renvoyé tel quel.

```bash
curl -s -X POST localhost:8000/score -H "content-type: application/json" -d '{
  "id_facture": "F-0001", "type_client": "PARTICULIER", "region": "Dakar", "univers": "MOBILE",
  "mode_paiement": "ESPECES", "canal_facture": "SMS", "nb_lignes": 1, "contact_valide": false,
  "anciennete_mois": 14, "mois_emission": 6, "montant": 12500, "retard_derniere_facture": 25,
  "derniere_facture_payee": false, "nb_impayes_en_cours": 1, "montant_impaye_en_cours": 11800}'
```

**Observabilité** : chaque réponse porte l'en-tête `X-Duree-Ms` ; chaque requête est journalisée (méthode, chemin,
statut, durée). Latence mesurée en local, client de test en processus, 2 vCPU : 6,1 ms en médiane (6,6 ms au 95ᵉ
centile) pour une facture ; 24,5 ms en médiane pour un lot de 1 000. À remesurer derrière un vrai réseau.

**Prévu (J2)** : endpoint acceptant l'historique brut d'un compte (factures et paiements) et calculant les variables
avec le même code que l'apprentissage, pour supprimer le risque d'écart entre variables d'apprentissage et de service.

## 9. Déploiement

- `Dockerfile` : `python:3.13-slim`, `libgomp1` (requis par LightGBM), dépendances minimales
  (`requirements-service.txt`), code et artefact copiés, utilisateur non root, `HEALTHCHECK` sur `/sante`.
- `docker build -t risque-impayes-api . && docker run -p 8000:8000 risque-impayes-api`
- **Statut** : Dockerfile livré ; l'image est construite et testée par la CI à chaque pull request et à chaque push
  sur `main` (job `image-docker`, voir §13). Elle n'est publiée dans aucun registre ni déployée.
- Versions figées dans `requirements*.txt` ; LightGBM reste en 4.6.0 (la 4.7.0 plante sous Windows).
- **Prévu (J3)** : publication de l'image, configuration par variables d'environnement documentée.

## 10. Suivi des expériences

Chaque exécution du pipeline ajoute une ligne à `resultats/experiences.jsonl` : horodatage, commit git (suffixe
`+modifs` si `src/` n'est pas propre), empreinte des données, étapes, paramètres LightGBM, métriques de comparaison,
oracle, backtest complet, calibration, version de l'artefact, PSI, écarts de l'audit d'équité, durée. `resultats/rapport_pipeline.json` contient
la dernière entrée en clair. Choix volontairement léger (aucun serveur) ; MLflow local est prévu au jalon J3.

## 11. Suivi de la dérive

Référence enregistrée dans l'artefact : déciles des scores et de 6 variables numériques sur l'apprentissage (les
valeurs manquantes ont leur propre case). À chaque exécution, PSI entre cette référence et le portefeuille courant
(5 294 factures des périodes 2026-08 et 2026-09, émises en septembre et octobre 2026, issue inconnue).

| Variable | PSI | Niveau |
|---|---|---|
| Part payée à temps sur 12 mois | 0,458 | forte |
| Retard de la facture précédente | 0,457 | forte |
| Retard moyen sur 6 mois | 0,427 | forte |
| Factures impayées en cours | 0,305 | forte |
| Ancienneté | 0,098 | stable (limite) |
| **Score** | **0,053** | **stable** |
| Montant | 0,003 | stable |

Interprétation : la dérive des variables d'historique est en grande partie un **artefact de la fenêtre de données**.
En 2024, les comptes n'ont pas encore d'historique dans le jeu (6,4 % de retards moyens manquants à l'apprentissage
contre 0 % aujourd'hui), et les impayés non soldés s'accumulent au fil du temps (environ 1,1 impayé en cours en moyenne à
l'apprentissage, environ 2,1 dans le portefeuille courant). La distribution des scores, elle, reste stable. Conséquences
retenues : (1) au prochain réentraînement, prendre comme référence une fenêtre glissante récente plutôt que tout
l'apprentissage ; (2) alerter sur le PSI du score et sur la performance retardée (étiquettes connues 75 jours après
l'émission), et traiter le PSI des variables comme un signal de diagnostic. Alertes et planification : prévues (J2).

## 12. Équité, éthique et risques

- **Aucune variable sensible** (âge, sexe, nationalité, quartier). La **région** et le **type de client** sont
  utilisés : ils peuvent agir comme des proxys socio-économiques. Garde-fous : le score n'oriente que l'ordre et la
  forme des relances, jamais une sanction ; audit des taux de ciblage et des erreurs par région et type de client, et
  comparaison avec un modèle sans région, à chaque exécution du pipeline (ci-dessous).
- **Boucle de rétroaction** : une relance efficace rend les clients ciblés moins risqués en apparence. Prévoir un groupe
  témoin et enregistrer les relances effectuées.
- **Données personnelles** : le dépôt ne contient que des données fictives ; l'API ne reçoit aucun identifiant
  personnel (seulement des variables agrégées et un identifiant de facture libre).
- **Sécurité** : pas d'authentification au jalon J1 (service destiné à un réseau interne) ; entrées strictement
  validées ; lot plafonné à 1 000 factures ; artefact sans pickle ; conteneur non root.

### Audit d'équité du ciblage

`src/equite.py` (étape `equite` du pipeline) écrit `resultats/equite.json` ; la CI le rejoue et le compare au fichier
versionné. Ciblage : celui de la campagne simulée, les 20 % de factures les plus risquées **de chaque mois**, selon les
probabilités calibrées du modèle servi. Mesures sur le test (données fictives, périodes 2026-03 à 2026-07) :

| Groupe | Factures | Taux d'impayé observé | Probabilité moyenne prédite | Taux de ciblage | Rappel | Précision | Taux de faux positifs | AUC dans le groupe |
|---|---|---|---|---|---|---|---|---|
| **Ensemble du test** | 14 050 | 16,3 % | 16,6 % | 20,0 % | 45,3 % | 36,8 % | 15,1 % | 0,725 |
| Type : ENTREPRISE | 1 451 | 8,1 % | 8,1 % | 2,7 % | 11,9 % | 35,9 % | 1,9 % | 0,719 |
| Type : PARTICULIER | 10 554 | 17,8 % | 18,2 % | 24,0 % | 49,7 % | 36,9 % | 18,4 % | 0,717 |
| Type : PROFESSIONNEL | 2 045 | 14,1 % | 13,9 % | 11,6 % | 30,2 % | 36,7 % | 8,5 % | 0,713 |
| Région : Dakar | 6 495 | 14,0 % | 14,9 % | 16,1 % | 41,4 % | 36,0 % | 12,0 % | 0,727 |
| Région : Kaolack | 1 158 | 16,7 % | 17,9 % | 21,9 % | 48,2 % | 36,8 % | 16,6 % | 0,704 |
| Région : Louga | 579 | 15,2 % | 16,7 % | 20,2 % | 47,7 % | 35,9 % | 15,3 % | 0,722 |
| Région : Saint-Louis | 1 097 | 17,7 % | 18,6 % | 26,2 % | 51,5 % | 34,8 % | 20,7 % | 0,719 |
| Région : Tambacounda | 584 | 19,2 % | 20,4 % | 28,2 % | 51,8 % | 35,1 % | 22,7 % | 0,691 |
| Région : Thiès | 1 748 | 16,8 % | 15,8 % | 18,0 % | 39,6 % | 36,9 % | 13,6 % | 0,729 |
| Région : Touba | 1 421 | 21,6 % | 18,8 % | 27,6 % | 50,8 % | 39,8 % | 21,2 % | 0,710 |
| Région : Ziguinchor | 968 | 19,4 % | 19,0 % | 24,3 % | 49,5 % | 39,6 % | 18,2 % | 0,736 |

Rappel : part des impayés du groupe qui sont relancés. Précision : part des relances qui visent un impayé. Taux de
faux positifs : part des factures soldées dans les 60 jours suivant l'échéance qui ont quand même été relancées.
Le rappel d'ensemble (45,3 %) diffère légèrement du « rappel à 20 % » du §6.3 (45,2 %), calculé sur les 20 % les plus
risqués de tout le test et non mois par mois.

**Modèle sans la région** (même LightGBM, mêmes hyperparamètres, arrêt anticipé propre : 209 arbres) :

| | Avec la région (modèle servi) | Sans la région |
|---|---|---|
| AUC test | 0,725 | 0,724 |
| PR-AUC test | 0,364 | 0,363 |
| Rappel à 20 % | 45,2 % | 45,1 % |
| Écart de taux de ciblage entre régions (max − min) | 12,2 points | 7,1 points |
| Écart de rappel entre régions | 12,2 points | 8,4 points |
| Écart de taux de faux positifs entre régions | 10,7 points | 5,5 points |
| Écart de précision entre régions | 5,0 points | 8,3 points |
| Touba : probabilité moyenne prédite (21,6 % observé) | 18,8 % | 17,6 % |

Lecture :
- **Type de client** : la précision est presque égale (35,9 % à 36,9 %) et les probabilités moyennes suivent les
  taux observés à moins d'un demi-point : le modèle ne surestime ni ne sous-estime un type de client en moyenne.
  Le ciblage, lui, suit le taux d'impayé : avec une capacité fixe et un classement unique, les impayés d'entreprise
  ne sont repérés qu'à 11,9 %. Si l'enjeu d'une facture d'entreprise justifie un traitement à part, une file de
  relance dédiée y répondrait mieux qu'un changement de modèle (décision métier ; les montants par type ne sont pas
  analysés ici).
- **Région** : les écarts de ciblage et de faux positifs suivent, dans l'ensemble, les écarts de taux d'impayé
  observé, que le simulateur crée par construction. La calibration par région est imparfaite : Touba est
  sous-estimée (18,8 % prédit pour 21,6 % observé) ; les autres régions restent à moins d'un point et demi du taux
  observé.
- **Retirer la région** ne coûte presque rien en performance globale et resserre les écarts de ciblage, de rappel et
  de faux positifs, mais élargit l'écart de précision et sous-estime davantage Touba. Quand les taux d'impayé
  diffèrent entre groupes, on ne peut pas égaliser à la fois précision, rappel et faux positifs : le choix du critère
  (et donc de garder ou non la région) revient au métier et à la conformité. Le rapport documente l'arbitrage ; le
  modèle servi garde la région.
- Sur des données réelles, l'audit serait à rejouer tel quel ; ces chiffres fictifs ne disent rien de clients réels.

## 13. Tests

`pytest` (28 tests, ≈ 3 s en local) : ils reconstruisent un petit jeu fictif (300 comptes) et un artefact temporaire, sans
dépendre de `data/` ni de `artefacts/`.

| Fichier | Couverture |
|---|---|
| `tests/test_donnees_et_variables.py` | Reproductibilité du simulateur, censure de la cible, une ligne par facture, cas anti-fuite construit, propriété « pas de fuite du futur » |
| `tests/test_evaluation.py` | Calibration (Platt, isotonique, sélection, JSON), PSI, embargo du backtest, journal, empreinte |
| `tests/test_equite.py` | Ciblage mois par mois, mesures sur un cas construit (rappel, précision, faux positifs, AUC, groupe sans impayé), audit sur le petit jeu fictif (partition en groupes, modèle sans région) |
| `tests/test_api.py` | `/sante`, `/modele`, score unitaire et en lot, compte sans historique, 5 cas d'entrées invalides, limites de lot, égalité API / modèle, additivité SHAP, chargement de l'artefact versionné |

Lint : `ruff check .` (règles et exclusions dans `pyproject.toml` ; ruff figé dans `requirements.txt`).

### Intégration continue

`.github/workflows/ci.yml` (GitHub Actions, aucun secret) s'exécute sur chaque pull request, sur chaque push sur
`main` et à la demande. Trois jobs en parallèle, Python 3.13 :

| Job | Ce qu'il vérifie |
|---|---|
| `lint-et-tests` | `ruff check .` puis `python -m pytest` (28 tests) |
| `reproductibilite` | `python -m src.pipeline` sur les données fictives du dépôt, puis `git diff --exit-code` sur le modèle, le calibrateur, `resultats/resultats.json`, `resultats/equite.json` et les fichiers de la démo ; `metadonnees.json` est comparé hors date d'entraînement et version. Les métriques de test, l'oracle, la campagne simulée, l'importance SHAP, le choix de la calibration, le résumé du backtest et l'audit d'équité cités dans ces documents sont ainsi recalculés et comparés à chaque exécution (le détail par pli, les PSI du portefeuille courant et les latences ne sont pas comparés) |
| `image-docker` | `docker build`, démarrage du conteneur, attente de `/sante`, `POST /score` (probabilité entre 0 et 1, niveau renseigné), refus d'une entrée invalide (422), exécution sous l'utilisateur 10001 (non root) |

## 14. Limites

- Données simulées : mécanismes choisis par construction ; aucune validation externe.
- Les variables sont fournies déjà calculées à l'API (risque d'écart de calcul côté appelant) : corrigé au jalon J2.
- Hyperparamètres non re-sélectionnés dans chaque pli du backtest (§6.2).
- Audit d'équité sur données simulées, où la région agit par construction ; aucune alerte automatique sur les écarts
  entre groupes (seuils à fixer avec le métier).
- Le montant évité dépend d'une hypothèse d'efficacité des relances (35 %) non mesurée.
- Image Docker construite et testée en CI, mais ni publiée ni déployée ; latence non mesurée derrière un vrai réseau.
