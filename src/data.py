"""Chargement, controle et nettoyage du jeu fige Velib.

- aucune ligne n'est ajoutee ni interpolee ;
- les anomalies sont signalees par des colonnes booleennes (flag_*) ;
- la seule valeur completee est la capacite, caracteristique fixe de la station.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "velib-2026-10-08.csv.gz"
MD5 = "02ab1e3fdac10579e4ce93d1540a5dc7"
FREQ = "15min"
TZ_LOCAL = "Europe/Paris"


def load_raw(path=DATA_PATH):
    """Lit le fichier fige tel quel (heures en UTC)."""
    return pd.read_csv(path, parse_dates=["collected_at_utc", "source_updated_at"])


def clean(raw):
    """Renvoie une copie nettoyee et annotee du jeu brut.

    Colonnes ajoutees :
    - t            : instant de collecte arrondi a la grille de 15 min (UTC)
    - t_local      : meme instant en heure de Paris
    - paris        : station situee a Paris (sinon banlieue)
    - flag_hors_service : station qui n'accepte ni depart ni retour
    - flag_incoherent   : velos + bornettes > capacite declaree
    - flag_capacite_completee : capacite manquante, reprise de la station
    """
    df = raw.copy()
    df["t"] = df["collected_at_utc"].dt.round(FREQ)

    # Le tout premier instantane (11 h 57) est hors grille et tombe sur le
    # creneau de 12 h 00 une fois arrondi : on garde le releve de 12 h 00.
    df = df.sort_values(["station_code", "collected_at_utc"])
    df = df.drop_duplicates(["station_code", "t"], keep="last")

    # Capacite manquante (1 920 lignes, 26 instantanes) : la capacite d'une station
    # ne varie jamais dans le fichier, on reprend donc sa valeur constante.
    df["flag_capacite_completee"] = df["capacity"].isna()
    cap = df.groupby("station_code")["capacity"].transform(
        lambda s: s.dropna().mode().iloc[0]
    )
    df["capacity"] = df["capacity"].fillna(cap).astype(int)

    df["t_local"] = df["t"].dt.tz_convert(TZ_LOCAL)
    df["paris"] = df["commune"].eq("Paris")
    df["flag_hors_service"] = (df["is_renting"] == 0) | (df["is_returning"] == 0)
    df["flag_incoherent"] = (
        df["bikes_available"] + df["docks_available"] > df["capacity"]
    )
    return df.sort_values(["t", "station_code"]).reset_index(drop=True)


def grid_slots(df):
    """Tous les creneaux de 15 min attendus entre le premier et le dernier."""
    return pd.date_range(df["t"].min(), df["t"].max(), freq=FREQ)


def full_grid(df):
    """Grille complete station x creneau, lignes absentes a NaN (observed=False).

    Permet de calculer des decalages exacts dans le temps.
    """
    idx = pd.MultiIndex.from_product(
        [sorted(df["station_code"].unique()), grid_slots(df)],
        names=["station_code", "t"],
    )
    out = df.set_index(["station_code", "t"]).reindex(idx).reset_index()
    out["observed"] = out["collected_at_utc"].notna()
    return out


def collection_gaps(df):
    """Creneaux de 15 min sans aucun releve, regroupes en interruptions."""
    seen = pd.DatetimeIndex(df["t"].unique())
    missing = grid_slots(df).difference(seen)
    if len(missing) == 0:
        return pd.DataFrame(columns=["debut", "fin", "creneaux", "duree"])
    block = (missing.to_series().diff() != pd.Timedelta(FREQ)).cumsum()
    gaps = missing.to_series().groupby(block.values).agg(["min", "max", "size"])
    gaps.columns = ["debut", "fin", "creneaux"]
    gaps["duree"] = gaps["creneaux"] * pd.Timedelta(FREQ)
    return gaps.reset_index(drop=True)


def incomplete_snapshots(df, n_stations=80):
    """Instantanes presents mais avec moins de n_stations stations."""
    per = df.groupby("t").size()
    return per[per < n_stations].rename("stations").reset_index()


def quality_report(raw, df):
    """Tableau recapitulatif des controles, pour le rapport."""
    slots = grid_slots(df)
    rows = {
        "lignes brutes": len(raw),
        "stations": raw["station_code"].nunique(),
        "stations a Paris": raw.loc[raw["commune"] == "Paris", "station_code"].nunique(),
        "instantanes distincts (brut)": raw["collected_at_utc"].nunique(),
        "creneaux attendus (grille 15 min)": len(slots),
        "creneaux observes": df["t"].nunique(),
        "creneaux sans aucun releve": len(slots) - df["t"].nunique(),
        "instantanes incomplets (< 80 stations)": len(incomplete_snapshots(df)),
        "lignes manquantes sur la grille": len(slots) * df["station_code"].nunique() - len(df),
        "doublons station x instant (brut)": int(raw.duplicated(["station_code", "collected_at_utc"]).sum()),
        "lignes hors grille retirees": len(raw) - len(df),
        "valeurs manquantes (toutes colonnes, brut)": int(raw.isna().sum().sum()),
        "capacites completees": int(df["flag_capacite_completee"].sum()),
        "velos + bornettes > capacite": int(df["flag_incoherent"].sum()),
        "mecaniques + electriques != velos": int(
            (df["mechanical_bikes"] + df["electric_bikes"] != df["bikes_available"]).sum()
        ),
        "lignes hors service": int(df["flag_hors_service"].sum()),
        "stations concernees par un hors service": df.loc[df["flag_hors_service"], "station_code"].nunique(),
    }
    return pd.Series(rows, name="valeur").to_frame()


def out_of_service_periods(df):
    """Periodes de hors service par station."""
    hs = df[df["flag_hors_service"]]
    return (
        hs.groupby(["station_code", "name"])["t"]
        .agg(debut="min", fin="max", releves="size")
        .reset_index()
    )


def source_staleness(df):
    """Retard collecte - mise a jour source (minutes) et nombre de releves
    consecutifs ou l'heure de mise a jour de la source ne change pas."""
    d = df.sort_values(["station_code", "t"]).copy()
    d["retard_source_min"] = (
        d["collected_at_utc"] - d["source_updated_at"]
    ).dt.total_seconds() / 60
    changed = d.groupby("station_code")["source_updated_at"].diff().ne(pd.Timedelta(0))
    run_id = changed.groupby(d["station_code"]).cumsum()
    d["releves_source_inchangee"] = d.groupby([d["station_code"], run_id]).cumcount() + 1
    return d


def target_now(df, seuil=2):
    """Indicateur 'retour impossible' a l'instant courant (moins de `seuil`
    bornettes libres)."""
    return (df["docks_available"] < seuil).astype(int)
