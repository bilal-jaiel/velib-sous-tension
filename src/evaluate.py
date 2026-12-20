"""Mesures adaptees a une cible rare, seuil regle par les couts, dispersion."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

COUT_FN = 5.0   # saturation non prevue : l'usager arrive a une station saturee
COUT_FP = 1.0   # fausse alerte


def mean_cost(y, pred, cout_fn=COUT_FN, cout_fp=COUT_FP):
    y, pred = np.asarray(y), np.asarray(pred)
    fn = ((pred == 0) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    return (cout_fn * fn + cout_fp * fp) / len(y)


def metrics(y, pred, score=None, cout_fn=COUT_FN, cout_fp=COUT_FP):
    """Rappel, precision, F1, cout moyen (+ AUC-PR si un score est fourni)."""
    y, pred = np.asarray(y), np.asarray(pred)
    tp = ((pred == 1) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    fn = ((pred == 0) & (y == 1)).sum()
    rappel = tp / (tp + fn) if tp + fn else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * rappel * precision / (rappel + precision) if (tp and not np.isnan(precision)) else 0.0
    out = {
        "rappel": rappel,
        "precision": precision,
        "F1": f1,
        "cout moyen": mean_cost(y, pred, cout_fn, cout_fp),
        "exactitude": (pred == y).mean(),
        "alertes": pred.mean(),
    }
    out["AUC-PR"] = average_precision_score(y, score) if score is not None else np.nan
    return out


def best_threshold(y, score, cout_fn=COUT_FN, cout_fp=COUT_FP):
    """Seuil qui minimise le cout moyen (a regler sur la validation)."""
    seuils = np.arange(0.01, 1.0, 0.01)
    couts = cost_curve(y, score, seuils, cout_fn, cout_fp)
    k = np.argmin(couts)
    return seuils[k], couts[k]


def cost_curve(y, score, thresholds, cout_fn=COUT_FN, cout_fp=COUT_FP):
    return np.array([mean_cost(y, (score >= th).astype(int), cout_fn, cout_fp) for th in thresholds])


def confusion(y, pred):
    m = confusion_matrix(y, pred, labels=[0, 1])
    return pd.DataFrame(m, index=["reel 0", "reel 1"], columns=["predit 0", "predit 1"])


def by_group(df, group_col, preds, cout_fn=COUT_FN, cout_fp=COUT_FP):
    """Mesures par groupe pour plusieurs predictions (dict nom -> colonne de df)."""
    rows = []
    for g, sub in df.groupby(group_col, observed=True):
        for name, col in preds.items():
            m = metrics(sub["y"], sub[col], cout_fn=cout_fn, cout_fp=cout_fp)
            rows.append({group_col: g, "modele": name, "lignes": len(sub),
                         "prevalence": sub["y"].mean(), **m})
    return pd.DataFrame(rows)


def bootstrap_by_day(df, day_col, preds, n_boot=1000, seed=2026, cout_fn=COUT_FN, cout_fp=COUT_FP):
    """Intervalles a 95 % par bootstrap des JOURS (les lignes d'un meme jour sont liees).

    preds : dict nom -> colonne de predictions binaires dans df.
    Renvoie les quantiles 2,5 % / 97,5 % du F1, du rappel, de la precision et du cout,
    ainsi que de l'ecart entre chaque modele et le premier de preds (la reference).
    """
    rng = np.random.default_rng(seed)
    days = df[day_col].unique()
    parts = {d: sub for d, sub in df.groupby(day_col)}
    names = list(preds)
    ref = names[0]
    draws = []
    for _ in range(n_boot):
        sample = pd.concat([parts[d] for d in rng.choice(days, size=len(days), replace=True)])
        row = {}
        for name in names:
            m = metrics(sample["y"], sample[preds[name]], cout_fn=cout_fn, cout_fp=cout_fp)
            for k in ["F1", "rappel", "precision", "cout moyen"]:
                row[(name, k)] = m[k]
        for name in names[1:]:
            for k in ["F1", "cout moyen"]:
                row[(f"{name} - {ref}", k)] = row[(name, k)] - row[(ref, k)]
        draws.append(row)
    draws = pd.DataFrame(draws)
    q = draws.quantile([0.025, 0.975]).T
    q.columns = ["borne basse", "borne haute"]
    q.index = pd.MultiIndex.from_tuples(q.index, names=["modele", "mesure"])
    return q
