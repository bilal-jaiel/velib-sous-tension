# Velib sous tension : prevoir les retours impossibles

Projet du cours Machine Learning et IA fiable, M2 Data Science (Universite Paris-Saclay), 2026-2027.
Auteurs : Bilal Jaiel, Lucas Ribeiro.

## Question

Question B de l'enonce : retour impossible.

- Horizon : **60 minutes** (choix fait sur la periode d'apprentissage, voir `notebooks/02_cible.ipynb`).
- Population : les 80 stations, modele commun, stations en service.
- References : classe majoritaire et persistance de l'etat courant.

### Definition exacte de la cible

Pour une station `s` et un creneau `t` (grille de 15 min, heures UTC) :

```
y(s, t) = 1  si  docks_available(s, t + 60 min) < 2,  0 sinon
```

- `docks_available` = bornettes libres et en etat de marche (et non `capacity - bikes_available`) ;
- la valeur a `t + 60 min` est cherchee par jointure sur le temps (meme station, instant exact), jamais "4 lignes plus loin" ;
- la ligne n'a pas de cible (exclue) s'il n'existe aucun releve a `t + 60 min`, ou si la station est hors service (`is_returning = 0`) a `t` ou a `t + 60 min` ;
- aucune valeur n'est interpolee.

Code : `src/target.py`.

### Decoupage chronologique (`src/split.py`)

| bloc | debut (UTC) | fin (UTC, exclue) |
|---|---|---|
| apprentissage | debut des donnees (25 aout) | 23 sept. 10 h 00 (debut d'une coupure de collecte) |
| validation | 24 sept. 13 h 45 (reprise de la collecte) | 30 sept. 22 h 00 (1er oct. minuit a Paris) |
| test | 30 sept. 22 h 00 | fin des donnees (8 oct.) |

Une ligne n'est gardee que si `t + 60 min` tombe dans le meme bloc que `t`.

## Donnees

Le fichier fige n'est pas versionne.

- Fichier : `velib-2026-10-08.csv.gz` (329 680 lignes, 80 stations, un instantane toutes les 15 minutes, du 25 aout au 8 octobre 2026, heures en UTC)
- Adresse : https://docs.ambroise.cloud/velib/velib-2026-10-08.csv.gz
- md5 : `02ab1e3fdac10579e4ce93d1540a5dc7`
- Source : Velib Metropole, disponibilite en temps reel, Paris Data (https://opendata.paris.fr/explore/dataset/velib-disponibilite-en-temps-reel/), licence ODbL.

Recuperation et verification de l'empreinte :

```
python scripts/get_data.py
```

## Reproduction

Python 3.11, versions figees dans `requirements.txt`.

```
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux / macOS : source .venv/bin/activate)
pip install -r requirements.txt
python scripts/run_all.py       # donnees + md5, notebooks 01 a 04 (environ 6 min)
python scripts/run_all.py --pdf # idem + compilation du rapport (LaTeX requis)
```

`run_all.py` telecharge le fichier fige et verifie son md5, puis execute les notebooks dans l'ordre. Les figures sont ecrites dans `report/figures/`, les tableaux de resultats dans `results/`. Les graines aleatoires sont fixees (2026).

## Resultats (test : 1er - 8 octobre 2026)

| | AUC-PR | rappel | precision | F1 | cout moyen |
|---|---|---|---|---|---|
| classe majoritaire | - | 0,000 | - | 0,000 | 0,414 |
| persistance | - | 0,650 | 0,653 | 0,652 | 0,173 |
| **boosting (retenu sur la validation)** | 0,759 | 0,877 | 0,486 | 0,625 | **0,128** |

Cout moyen par ligne : 5 par saturation ratee, 1 par fausse alerte (seuil regle sur la validation). Le boosting reduit le cout de 26 % par rapport a la persistance (IC 95 % de l'ecart par bootstrap des jours : [-0,055 ; -0,039]) et anticipe 69 % des entrees en saturation, que la persistance manque par construction ; son F1 est un peu plus bas (plus de fausses alertes). Details : `notebooks/04_evaluation.ipynb` et `report/rapport.pdf`.

## Organisation

- `scripts/` : recuperation des donnees (`get_data.py`), reproduction complete (`run_all.py`)
- `src/` : preparation (`data.py`), cible (`target.py`), decoupage (`split.py`), variables (`features.py`), modeles (`models.py`), mesures (`evaluate.py`)
- `notebooks/` : `01_exploration` (donnees), `02_cible` (cible, horizon, decoupage), `03_modeles` (variables, reglages et seuil sur la validation), `04_evaluation` (test, erreurs, apport des variables)
- `results/` : tableaux de resultats (les modeles entraines `*.joblib` ne sont pas versionnes)
- `report/` : rapport (`rapport.tex`, `rapport.pdf`, 6 pages maximum) et figures

## Protocole

- separation chronologique apprentissage / validation / test, sans melange aleatoire ;
- pretraitements et statistiques par station ajustes sur l'apprentissage seulement ;
- variables calculees avec le passe de chaque station, a l'instant exact ;
- heures converties de UTC en heure de Paris pour le calendrier ;
- hyperparametres, seuil et choix du modele sur la validation.

## Licence

Code sous licence MIT (voir `LICENSE`). Les donnees restent sous licence ODbL de Velib Metropole.
