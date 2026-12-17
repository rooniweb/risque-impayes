# PRD — Scoring du risque d'impayé pour prioriser les relances

| | |
|---|---|
| Statut du document | Version 1.2 — jalons J0 et J1 livrés ; intégration continue (J3) et audit d'équité (J2) livrés ; reste de J2 à J4 prévu |
| Données | **Entièrement fictives** (opérateur télécom imaginaire d'Afrique de l'Ouest, simulateur à graine fixe) |
| Documents liés | [TRD.md](TRD.md) (conception technique) · [CONTEXTE_PROJET.md](../CONTEXTE_PROJET.md) (étude de cas) · [DICTIONNAIRE_DONNEES.md](../DICTIONNAIRE_DONNEES.md) |

Toutes les valeurs chiffrées de ce document proviennent d'une exécution réelle de `python -m src.pipeline`
sur les données fictives du dépôt. Elles ne disent rien de la performance sur des données réelles.

---

## 1. Problème

Une équipe de recouvrement ne peut pas relancer toutes les factures postpayées. Aujourd'hui (scénario fictif) :

- elle relance **tard**, une fois le retard constaté dans la balance âgée, quand la dette s'est déjà accumulée ;
- elle relance **dans l'ordre des listes**, sans distinguer le client distrait du client en difficulté ;
- sa capacité est fixe (hypothèse : **20 % des factures** du mois peuvent recevoir une relance humaine).

**Question produit** : dès l'émission d'une facture, estimer la probabilité qu'elle reste impayée **60 jours après
l'échéance**, pour que la capacité de relance aille d'abord là où elle évite le plus d'impayés.

## 2. Utilisateurs

| Utilisateur | Besoin | Ce que le produit lui donne |
|---|---|---|
| Chargé de recouvrement | Savoir qui appeler en premier et quoi proposer | Liste priorisée, niveau de risque, action recommandée, raisons principales du score |
| Responsable recouvrement | Répartir une capacité limitée, mesurer l'effet des campagnes | Niveaux de risque, simulation de campagne, métriques de suivi |
| Analyste finance | Anticiper les encaissements et les provisions | Probabilités **calibrées** (Σ montant × (1 − p) a un sens) |
| Équipe data | Maintenir un modèle fiable dans le temps | Pipeline reproductible, backtest, journal d'expériences, suivi de dérive |
| Équipe SI / intégration | Brancher le score dans les outils existants | API REST documentée (OpenAPI), contrat d'entrée strict, image Docker |

## 3. Objectifs et non-objectifs

**Objectifs**
1. Classer les factures par risque mieux qu'une règle métier simple (pire retard récent + impayés en cours).
2. Fournir des probabilités **fiables en valeur absolue** (calibration), pas seulement un classement.
3. Expliquer chaque score (variables qui le font monter ou descendre).
4. Servir le score par une API stable, versionnée et testée, reproductible de bout en bout.

**Non-objectifs**
- Décider automatiquement d'une suspension de ligne, d'une pénalité ou d'un refus de service : le score **oriente une
  relance**, une personne décide.
- Prédire la date de paiement (modèle de survie) ou l'effet d'une relance (uplift) : prévus, hors jalon J1.
- Traiter des données personnelles réelles : le dépôt ne contient et n'accepte que des données fictives.

## 4. Périmètre

| Dans le périmètre (J1) | Hors périmètre (J1) |
|---|---|
| Génération reproductible des données fictives | Connexion à un système de facturation réel |
| Variables calculées à la date d'émission, sans fuite | Calcul des variables par l'API à partir de l'historique brut (prévu J2) |
| Comparaison règle / régression logistique / LightGBM | Réentraînement planifié et automatique (prévu J2) |
| Validation temporelle glissante, calibration, SHAP | Registre de modèles, tableau de bord de suivi (prévus J3) |
| API FastAPI : score unitaire, lot, explication | Authentification, quotas, multi-locataire |
| Dockerfile, tests, journal d'expériences, PSI | Test A/B réel de l'efficacité des relances (prévu J4) |

## 5. Exigences (MoSCoW)

Statut : **Livré** = présent dans le dépôt et couvert par l'exécution ou les tests ; **Prévu** = non implémenté.

| ID | Priorité | Exigence | Statut |
|---|---|---|---|
| F1 | Must | Générer les données fictives de façon déterministe (graine fixe) | Livré |
| F2 | Must | Calculer les variables uniquement avec l'information disponible à la date d'émission | Livré |
| F3 | Must | Évaluer sur des mois postérieurs à l'apprentissage (jamais de découpage aléatoire) | Livré |
| F4 | Must | Comparer le modèle à une règle métier et à une référence linéaire | Livré |
| F5 | Must | API : noter une facture et un lot, avec niveau de risque et action recommandée | Livré |
| F6 | Must | Refuser les entrées invalides (catégorie inconnue, valeur hors bornes, champ inconnu) | Livré |
| F7 | Must | Pipeline exécutable en une commande, tests automatisés | Livré |
| F8 | Should | Validation temporelle glissante respectant le délai de connaissance de l'étiquette | Livré |
| F9 | Should | Calibration des probabilités, méthode choisie sans regarder le test | Livré |
| F10 | Should | Explication par facture (contributions SHAP) via l'API | Livré |
| F11 | Should | Artefact versionné (empreinte du modèle) et métadonnées exposées par `/modele` | Livré |
| F12 | Should | Journal des expériences (commit, empreinte des données, paramètres, métriques) | Livré |
| F13 | Should | Indicateur de dérive (PSI) des scores et des variables clés | Livré (en lot) |
| F14 | Should | Image Docker de l'API | Livré — image construite et testée par la CI (démarrage, `/sante`, `/score`, refus 422, utilisateur non root) ; non publiée |
| F15 | Could | Calcul des variables par l'API à partir de l'historique de factures du compte | Prévu (J2) |
| F16 | Could | Réentraînement planifié avec règle de promotion (nouveau modèle ≥ modèle en place) | Prévu (J2) |
| F17 | Could | Intégration continue (tests et construction de l'image à chaque commit) | Livré (J3) — GitHub Actions sur chaque pull request et chaque push sur `main` : lint, tests, pipeline rejoué contre les résultats versionnés, image Docker |
| F18 | Could | Suivi d'expériences MLflow et registre de modèles | Prévu (J3) |
| F19 | Could | Analyse d'équité par région et type de client, publiée à chaque entraînement | Livré (J2) — étape `equite` du pipeline : taux de ciblage, rappel, précision, faux positifs, calibration et AUC par groupe, comparaison avec un modèle sans région ; `resultats/equite.json`, rejoué et comparé par la CI |
| F20 | Won't (J1) | Modèle d'uplift et test A/B des relances | Prévu (J4) |
| F21 | Won't (J1) | Modèle de survie (date probable de paiement) | Prévu (J4) |

## 6. Critères d'acceptation (J1)

| ID | Critère | Vérification |
|---|---|---|
| CA1 | `python -m src.pipeline` s'exécute sans erreur et régénère résultats, artefact et journal | Exécution (≈ 25 s sur 2 vCPU) |
| CA2 | Deux générations avec la même graine sont identiques | `test_simulateur_reproductible` |
| CA3 | Modifier un paiement postérieur à une émission ne change pas les variables de cette facture | `test_aucune_fuite_du_futur`, `test_facture_payee_apres_emission_vue_comme_impayee` |
| CA4 | Dans le backtest, aucune étiquette d'apprentissage ou de validation n'est inconnue à la date d'origine | `test_plis_respectent_l_embargo` |
| CA5 | LightGBM bat la règle métier en AUC et en PR-AUC sur le test | Mesuré : 0,725 contre 0,650 (AUC) ; 0,364 contre 0,280 (PR-AUC) |
| CA6 | Écart moyen de calibration (ECE) sur le test ≤ 0,03 | Mesuré : 0,010 |
| CA7 | Stabilité : écart-type de l'AUC sur les plis du backtest ≤ 0,02 | Mesuré : 0,0074 (5 plis) |
| CA8 | L'API renvoie la même probabilité que le modèle chargé directement (à 10⁻⁴ près) | `test_api_identique_au_modele` |
| CA9 | Valeur de base + somme des contributions = logit de la probabilité (additivité SHAP) | `test_explication_additive` |
| CA10 | Entrées invalides refusées avec un code 422 ; lot limité à 1 000 factures | `test_entrees_invalides_rejetees`, `test_lot_et_limites` |
| CA11 | Toute la suite de tests passe | `pytest` : 28 tests réussis (25 au jalon J1, 3 ajoutés avec l'audit d'équité) |

## 7. Métriques

### Définitions

| Métrique | Définition | Pourquoi |
|---|---|---|
| AUC ROC | Probabilité qu'une facture impayée reçoive un score plus élevé qu'une facture payée | Qualité du classement, indépendante du seuil |
| PR-AUC | Aire sous la courbe précision-rappel (précision moyenne) | Plus informative que l'AUC quand la classe positive est minoritaire (≈ 17 %) |
| Rappel à 20 % | Part des impayés présents dans les 20 % de factures les mieux classées | Correspond directement à la capacité de relance |
| Lift à 10 % | Taux d'impayé dans les 10 % les plus risqués / taux moyen | Gain de ciblage par rapport au hasard |
| Brier | Moyenne de (p − y)² | Qualité globale des probabilités |
| ECE | Σ (effectif de la tranche / total) × \|p moyen − taux observé\|, 10 tranches de largeur égale | Calibration : « 30 % » doit vouloir dire 30 % |
| PSI | Σ (p_cour − p_ref) × ln(p_cour / p_ref) sur des tranches de la référence | Dérive : < 0,10 stable, 0,10–0,25 modérée, > 0,25 forte |
| Montant évité simulé | 35 % × montant impayé des factures relancées (20 % par mois) | Valeur métier ; **le 35 % est une hypothèse** à mesurer par test A/B |
| Taux de ciblage, rappel, précision par groupe | Part des factures relancées ; part des impayés relancés ; part des relances qui visent un impayé (relance = 20 % les plus risquées de chaque mois) | Équité : un groupe est-il plus relancé, moins bien servi, ou relancé à tort ? |
| Taux de faux positifs par groupe | Part des factures soldées dans les 60 jours suivant l'échéance (cible 0) qui ont quand même été relancées | Charge imposée à des clients qui auraient payé |
| Latence | Temps de réponse de l'API | Intégration dans un traitement interactif ou en lot |

### Valeurs mesurées (données fictives, test : factures des périodes 2026-03 à 2026-07, 14 050 factures)

| Modèle | AUC | PR-AUC | Lift 10 % | Rappel 20 % | Brier |
|---|---|---|---|---|---|
| Règle métier | 0,650 | 0,280 | × 2,14 | 35,3 % | — |
| Régression logistique | 0,728 | 0,363 | × 2,71 | 44,9 % | 0,122 |
| **LightGBM (servi par l'API)** | **0,725** | **0,364** | **× 2,75** | **45,2 %** | **0,122** |
| Oracle (vraie probabilité du simulateur, plafond) | 0,797 | 0,517 | × 3,70 | 55,1 % | 0,106 |

- Backtest glissant, 5 trimestres (avec embargo de 60 jours) : AUC 0,731 en moyenne (0,724 à 0,745, écart-type 0,007).
- Calibration : ECE 0,010 sur le test ; la validation n'a montré aucun gain de Platt ni de l'isotonique, la calibration
  retenue est donc l'identité (voir TRD §6.4).
- Campagne simulée sur 5 mois (hypothèse de 35 %) : ≈ 8,3 M FCFA d'impayés évités avec LightGBM, 6,9 M avec la règle,
  4,2 M au hasard.
- Équité (détail dans le TRD §12) : les relances visent un vrai impayé aussi souvent quel que soit le type de client
  (précision de 35,9 % à 36,9 %), mais le ciblage suit le taux d'impayé (2,7 % des factures d'entreprise relancées, 24,0 % des
  factures de particulier) ; par région, le taux de ciblage va de 16,1 % à 28,2 %. Un modèle sans la région garde
  la même performance (AUC 0,724) et resserre les écarts de ciblage entre régions (12,2 → 7,1 points), au prix d'un
  écart de précision plus large (5,0 → 8,3 points).
- Latence de l'API mesurée en local (client de test en processus, 2 vCPU) : 6,1 ms (médiane) pour une facture,
  24,5 ms pour un lot de 1 000 factures. Hors réseau : à remesurer en conditions de déploiement.

**Lecture honnête** : la régression logistique fait jeu égal avec LightGBM. LightGBM est servi pour ses explications
par facture, sa gestion native des valeurs manquantes et des catégories, et sa capacité à absorber de futures
variables non linéaires. L'écart avec l'oracle vient surtout de difficultés soudaines qu'aucun historique de paiement
n'annonce : d'autres sources de données (usage, recharges, réclamations) seraient nécessaires pour le réduire.

## 8. Du score à l'action

| Niveau | Probabilité calibrée | Action recommandée |
|---|---|---|
| Faible | < 10 % | SMS automatique à l'échéance |
| Modéré | 10 à 25 % | Rappel personnalisé 3 jours avant l'échéance, lien de paiement mobile money |
| Élevé | 25 à 50 % | Appel d'un agent dès l'échéance, vérification du contact |
| Très élevé | ≥ 50 % | Appel prioritaire, proposition d'échéancier avant que la dette ne s'accumule |

Les seuils sont des choix métier, révisables sans réentraînement (ils figurent dans les métadonnées de l'artefact).

## 9. Feuille de route

| Jalon | Contenu | Statut |
|---|---|---|
| **J0 — Étude** | Simulateur, variables sans fuite, comparaison de modèles, SHAP, simulation de campagne, notebook, démo web | Livré |
| **J1 — Service ML** | Pipeline en une commande, backtest avec embargo, calibration, artefact versionné, API FastAPI, 25 tests, Dockerfile, journal d'expériences, PSI en lot | **Livré** |
| J2 — Exploitation | Rapport d'équité par région et type de client, avec comparaison sans la région : **livré** ; endpoint qui calcule les variables depuis l'historique brut d'un compte ; réentraînement planifié avec règle de promotion ; alertes de dérive : prévus | En cours |
| J3 — Industrialisation | Intégration continue (lint, tests, reproductibilité du pipeline, image Docker) : **livrée** ; MLflow local et registre de modèles ; traces et métriques de l'API : prévus | En cours |
| J4 — Décision | Protocole de test A/B des relances ; modèle d'uplift ; modèle de survie pour la prévision de trésorerie | Prévu |

## 10. Hypothèses et risques

| Risque | Effet | Atténuation |
|---|---|---|
| Données fictives | Les performances ne se transposent pas telles quelles à des données réelles | Mentionné partout ; le pipeline est conçu pour être rejoué sur d'autres données |
| Efficacité des relances (35 %) supposée | La valeur métier simulée peut être fausse | Test A/B avec groupe témoin (J4) |
| Boucle de rétroaction | Les clients relancés paient davantage : le modèle réentraîné apprend un risque plus faible | Garder un groupe témoin non ciblé ; tracer les relances comme variable de contexte |
| Variable géographique (région) | Traitement différencié selon la zone | Le score ne déclenche que des relances ; audit par région et type de client à chaque exécution du pipeline, avec comparaison sans la région (TRD §12) ; le choix du critère d'équité reste une décision métier |
| Dérive des comportements | Baisse silencieuse de la performance | PSI à chaque exécution ; seuils d'alerte ; backtest avant toute promotion |
