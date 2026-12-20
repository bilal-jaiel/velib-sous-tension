"""Variables explicatives, calculees avec le passe de la station uniquement.

Les valeurs passees sont lues sur la grille complete station x creneau
(src.data.full_grid). Un releve manquant donne NaN.
Les releves hors service sont traites comme manquants.

Les statistiques par station (taux de saturation historique) sont calculees
sur la periode d'apprentissage seulement (t < split.TRAIN_END).
"""
import numpy as np
import pandas as pd

from . import data as D
from .split import TRAIN_END

FEATURE_GROUPS = {
    "etat courant": ["docks_available", "bikes_available", "taux_libres"],
    "passe recent": ["docks_moins_15", "docks_moins_30", "docks_moins_60",
                     "delta_15", "delta_60", "moyenne_1h"],
    "calendrier": ["heure", "heure_sin", "heure_cos", "jour_semaine", "week_end"],
    "station": ["paris", "capacity", "latitude", "longitude",
                "taux_sature_station", "taux_sature_station_heure"],
    "voisinage": ["voisins_taux_libres", "voisins_delta_60"],
}
FEATURES = [f for cols in FEATURE_GROUPS.values() for f in cols]
N_VOISINS = 3


def _neighbours(stations, k=N_VOISINS):
    """k stations les plus proches de chaque station (distance a vol d'oiseau)."""
    lat = np.radians(stations["latitude"].to_numpy())
    lon = np.radians(stations["longitude"].to_numpy())
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    dist = 2 * np.arcsin(np.sqrt(a))
    np.fill_diagonal(dist, np.inf)
    idx = np.argsort(dist, axis=1)[:, :k]
    codes = stations["station_code"].to_numpy()
    return {codes[i]: codes[idx[i]] for i in range(len(codes))}


def build_features(df):
    """Variables pour chaque ligne observee de df (sortie de src.data.clean).

    Renvoie un DataFrame avec station_code, t et les colonnes de FEATURES,
    une ligne par ligne de df (meme ordre que df trie par t puis station).
    """
    stations = (df.groupby("station_code")
                  .agg(capacity=("capacity", "first"), latitude=("latitude", "first"),
                       longitude=("longitude", "first"), paris=("paris", "first"))
                  .reset_index())

    g = D.full_grid(df)[["station_code", "t", "docks_available", "bikes_available",
                         "flag_hors_service", "observed"]]
    g = g.sort_values(["station_code", "t"]).reset_index(drop=True)
    hs = g["flag_hors_service"].eq(True)
    g["docks"] = g["docks_available"].where(~hs)
    g["bikes"] = g["bikes_available"].where(~hs)
    g = g.merge(stations, on="station_code", how="left")

    grp = g.groupby("station_code")["docks"]
    for k, m in [(1, 15), (2, 30), (4, 60)]:
        g[f"docks_moins_{m}"] = grp.shift(k)
    g["delta_15"] = g["docks"] - g["docks_moins_15"]
    g["delta_60"] = g["docks"] - g["docks_moins_60"]
    # moyenne sur t, t-15, t-30 et t-45
    g["moyenne_1h"] = grp.transform(lambda s: s.rolling(4, min_periods=2).mean())
    g["taux_libres"] = g["docks"] / g["capacity"]

    # Calendrier en heure de Paris
    loc = g["t"].dt.tz_convert(D.TZ_LOCAL)
    g["heure"] = loc.dt.hour + loc.dt.minute / 60
    g["heure_sin"] = np.sin(2 * np.pi * g["heure"] / 24)
    g["heure_cos"] = np.cos(2 * np.pi * g["heure"] / 24)
    g["jour_semaine"] = loc.dt.dayofweek
    g["week_end"] = (g["jour_semaine"] >= 5).astype(int)
    g["heure_entiere"] = loc.dt.hour

    # Statistiques par station, apprentissage seulement
    train = g[(g["t"] < TRAIN_END) & g["docks"].notna()].copy()
    train["sature"] = (train["docks"] < 2).astype(float)
    taux_st = train.groupby("station_code")["sature"].mean().rename("taux_sature_station")
    taux_sh = (train.groupby(["station_code", "heure_entiere"])["sature"].mean()
                    .rename("taux_sature_station_heure"))
    g = g.merge(taux_st, on="station_code", how="left")
    g = g.merge(taux_sh, on=["station_code", "heure_entiere"], how="left")
    g["taux_sature_station_heure"] = g["taux_sature_station_heure"].fillna(g["taux_sature_station"])

    # Voisinage : etat moyen des stations les plus proches au meme instant
    voisins = _neighbours(stations)
    taux = g.pivot(index="t", columns="station_code", values="taux_libres")
    d60 = g.pivot(index="t", columns="station_code", values="delta_60")
    vt = pd.DataFrame({s: taux[v].mean(axis=1) for s, v in voisins.items()})
    vd = pd.DataFrame({s: d60[v].mean(axis=1) for s, v in voisins.items()})
    vois = pd.concat({"voisins_taux_libres": vt.stack(), "voisins_delta_60": vd.stack()}, axis=1)
    vois.index.names = ["t", "station_code"]
    g = g.merge(vois.reset_index(), on=["t", "station_code"], how="left")

    g["docks_available"] = g["docks"]
    g["bikes_available"] = g["bikes"]
    g["paris"] = g["paris"].astype(int)

    out = g.loc[g["observed"], ["station_code", "t"] + FEATURES]
    keys = df[["station_code", "t"]]
    return keys.merge(out, on=["station_code", "t"], how="left")


def model_table(df, h):
    """Jeu complet pour la modelisation : cible a l'horizon h, bloc, variables.

    Ne garde que les lignes qui ont une cible et qui appartiennent a un bloc.
    """
    from .split import assign_blocks
    from .target import make_target, usable

    tgt = assign_blocks(usable(make_target(df, h=h)), h=h)
    tgt = tgt[tgt["bloc"].isin(["apprentissage", "validation", "test"])]
    feats = build_features(df)
    cols = ["station_code", "t", "t_local", "name", "commune", "paris", "y", "bloc"]
    table = tgt[cols].merge(feats.drop(columns=["paris"]), on=["station_code", "t"], how="left")
    table["paris"] = table["paris"].astype(int)
    table["y"] = table["y"].astype(int)
    return table.sort_values(["t", "station_code"]).reset_index(drop=True)
