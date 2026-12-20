"""Familles de modeles et grilles d'hyperparametres (reglees sur la validation)."""
from itertools import product

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

GRAINE = 2026

FAMILLES = {
    # analyse discriminante lineaire : imputation et normalisation
    # ajustees sur l'apprentissage seulement, dans le pipeline
    "LDA": (
        lambda **p: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                  LinearDiscriminantAnalysis(**p)),
        {"solver": ["svd"]},
    ),
    # CART : arbre maximal, puis elagage cout-complexite ;
    # alpha (prix d'une feuille) choisi sur la validation, alpha = 0 : arbre maximal
    "arbre": (
        lambda **p: DecisionTreeClassifier(random_state=GRAINE, **p),
        {"ccp_alpha": [0.0, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3]},
    ),
    "foret": (
        lambda **p: RandomForestClassifier(n_estimators=200, max_samples=0.5, n_jobs=-1,
                                           random_state=GRAINE, **p),
        {"min_samples_leaf": [10, 50], "max_features": ["sqrt", 0.5]},
    ),
    "boosting": (
        lambda **p: HistGradientBoostingClassifier(max_iter=300, early_stopping=False,
                                                   random_state=GRAINE, **p),
        {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31, 63]},
    ),
}


def grid(params):
    keys = list(params)
    for values in product(*(params[k] for k in keys)):
        yield dict(zip(keys, values))


def tune(family, X_train, y_train, X_val, y_val, log=print):
    """Essaie chaque reglage, l'ajuste sur l'apprentissage, le note sur la validation
    (AUC-PR). Renvoie (meilleur modele ajuste, tableau des essais)."""
    make, params = FAMILLES[family]
    essais, best, best_ap = [], None, -1
    for p in grid(params):
        model = make(**p).fit(X_train, y_train)
        ap = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        essais.append({"famille": family, **{k: str(v) for k, v in p.items()}, "AUC-PR validation": ap})
        log(f"{family} {p} -> AUC-PR validation = {ap:.4f}")
        if ap > best_ap:
            best, best_ap = model, ap
    return best, essais
