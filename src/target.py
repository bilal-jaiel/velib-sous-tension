"""Definition de la cible : retour impossible a l'horizon h (question B).

Definition exacte
-----------------
Pour une station s et un creneau t (grille de 15 min, UTC) :

    y(s, t) = 1  si  docks_available(s, t + h) < 2
    y(s, t) = 0  sinon

- docks_available = bornettes libres ET en etat de marche (et non capacite - velos) ;
- t + h est cherche par jointure sur le temps (meme station, instant exact t + h),
  et non par decalage de lignes, a cause des trous de collecte ;
- la ligne n'a pas de cible, et est exclue, si :
    * aucun releve n'existe a t + h (trou de collecte, instantane incomplet, fin des donnees) ;
    * la station est hors service a t ou a t + h (is_renting = is_returning = 0) :
      aucun retour n'est alors possible.
- aucune valeur n'est interpolee.
"""
import pandas as pd

SEUIL = 2
HORIZON_MIN = 60  # horizon retenu (voir notebooks/02_cible.ipynb)

RAISONS = [
    "hors service a t",
    "pas de releve a t + h",
    "hors service a t + h",
]


def make_target(df, h=HORIZON_MIN, seuil=SEUIL):
    """Ajoute la cible a l'horizon h (minutes) a un jeu nettoye par src.data.clean.

    Colonnes ajoutees :
    - docks_futur : bornettes libres observees a t + h (NaN si pas de releve)
    - hs_futur    : station hors service a t + h
    - exclusion   : raison d'exclusion (None si la ligne est utilisable)
    - y           : cible (1 / 0), NaN si la ligne est exclue
    """
    if h % 15 != 0 or h <= 0:
        raise ValueError("h doit etre un multiple positif de 15 minutes")
    futur = df[["station_code", "t", "docks_available", "flag_hors_service"]].rename(
        columns={"docks_available": "docks_futur", "flag_hors_service": "hs_futur"}
    )
    # valeur observee a t + h, rattachee a l'instant t
    futur["t"] = futur["t"] - pd.Timedelta(minutes=h)
    out = df.merge(futur, on=["station_code", "t"], how="left")

    exclusion = pd.Series(None, index=out.index, dtype="object")
    exclusion[out["hs_futur"].eq(True)] = "hors service a t + h"
    exclusion[out["docks_futur"].isna()] = "pas de releve a t + h"
    exclusion[out["flag_hors_service"]] = "hors service a t"
    out["exclusion"] = exclusion

    ok = out["exclusion"].isna()
    out["y"] = (out["docks_futur"] < seuil).astype(float).where(ok)
    return out


def usable(df_target):
    """Lignes qui ont une cible."""
    return df_target[df_target["exclusion"].isna()].copy()


def exclusion_table(df_target):
    """Nombre de lignes par raison d'exclusion."""
    counts = df_target["exclusion"].fillna("ligne gardee").value_counts()
    order = ["ligne gardee"] + RAISONS
    return counts.reindex(order, fill_value=0).rename("lignes").to_frame()


def persistence(df, seuil=SEUIL):
    """Reference temporelle : l'etat futur est l'etat courant."""
    return (df["docks_available"] < seuil).astype(int)
