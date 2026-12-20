"""Decoupage chronologique apprentissage / validation / test.

Bornes :
- apprentissage : du debut des donnees jusqu'a la coupure de collecte du
  23 septembre (10 h 00 UTC). La coupure de 27 h 45 separe les deux blocs ;
- validation    : de la reprise de la collecte (24 septembre, 13 h 45 UTC)
  jusqu'au 1er octobre, minuit heure de Paris ;
- test          : du 1er octobre, minuit heure de Paris, a la fin des donnees
  (8 octobre).

Une ligne appartient au bloc de son instant t. Elle n'est gardee que si t + h
tombe dans le meme bloc (sinon colonne bloc = "marge").
"""
import pandas as pd

TRAIN_END = pd.Timestamp("2026-09-23 10:00", tz="UTC")    # exclu
VAL_START = pd.Timestamp("2026-09-24 13:45", tz="UTC")
TEST_START = pd.Timestamp("2026-10-01 00:00", tz="Europe/Paris").tz_convert("UTC")

BLOCS = ["apprentissage", "validation", "test"]


def block_of(t):
    """Bloc de chaque instant (Series de dates UTC)."""
    b = pd.Series("hors bloc", index=t.index, dtype="object")
    b[t < TRAIN_END] = "apprentissage"
    b[(t >= VAL_START) & (t < TEST_START)] = "validation"
    b[t >= TEST_START] = "test"
    return b


def assign_blocks(df, h):
    """Ajoute la colonne bloc ; 'marge' si t + h sort du bloc de t."""
    out = df.copy()
    b_t = block_of(out["t"])
    b_futur = block_of(out["t"] + pd.Timedelta(minutes=h))
    out["bloc"] = b_t.where(b_t == b_futur, "marge")
    return out
