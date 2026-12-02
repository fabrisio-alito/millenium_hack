"""Modelos, métricas y validación temporal ("walk-forward" con purga)."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config


def regresion_logistica(C: float = 0.3):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def lightgbm_pequeno(seed: int = 0):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, max_depth=3,
                          min_child_samples=40, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1)


def captura_top(y, p, top=config.TOP_ALERTA) -> float:
    """De todos los atrasos reales, ¿qué % cae dentro del top X % de riesgo? (métrica del jurado)"""
    y, p = np.asarray(y), np.asarray(p)
    if y.sum() == 0:
        return np.nan
    k = int(np.ceil(top * len(p)))
    idx = np.argsort(-p, kind="stable")[:k]
    return y[idx].sum() / y.sum()


def metricas(y, p, en_mora=None) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    m = {"captura_top20": captura_top(y, p), "precision_top20": None, "auc": roc_auc_score(y, p),
         "auc_pr": average_precision_score(y, p), "brier": brier_score_loss(y, p) if (p.min() >= 0 and p.max() <= 1) else np.nan, "tasa_base": y.mean()}
    k = int(np.ceil(config.TOP_ALERTA * len(p)))
    m["precision_top20"] = y[np.argsort(-p, kind="stable")[:k]].mean()
    if en_mora is not None:
        # "nuevos atrasos": solo cuenta los atrasos de clientes que al corte estaban al día,
        # pero el top 20 % se arma sobre todos (así lo vería cobranzas)
        nuevo = (np.asarray(en_mora) == 0)
        idx_top = np.zeros(len(p), bool)
        idx_top[np.argsort(-p, kind="stable")[:k]] = True
        m["captura_top20_nuevos"] = (y[nuevo & idx_top].sum() / y[nuevo].sum()) if y[nuevo].sum() else np.nan
    return m


def cortes_entrenables(corte_prueba: pd.Timestamp, cortes) -> list:
    """Solo cortes cuya etiqueta ya se conocía el día del corte de prueba (purga de 21 días)."""
    margen = pd.Timedelta(days=config.HORIZONTE_DIAS + config.UMBRAL_ATRASO_DIAS)
    return [c for c in cortes if c + margen <= corte_prueba]


def backtest(panel: pd.DataFrame, features: list, fabrica, cortes_prueba=None) -> pd.DataFrame:
    """Para cada corte de prueba entrena con cortes anteriores (sin mirar el futuro) y mide."""
    cortes = sorted(panel["corte"].unique())
    cortes_prueba = cortes_prueba or [c for c in cortes if cortes_entrenables(c, cortes)]
    filas = []
    for cp in cortes_prueba:
        tr = panel[panel["corte"].isin(cortes_entrenables(cp, cortes))]
        te = panel[panel["corte"] == cp]
        modelo = fabrica().fit(tr[features], tr["y"])
        p = modelo.predict_proba(te[features])[:, 1]
        m = metricas(te["y"], p, te.get("en_mora_7_al_corte"))
        m.update(corte_prueba=pd.Timestamp(cp).date(), n_train=len(tr), n_test=len(te))
        filas.append(m)
    return pd.DataFrame(filas).set_index("corte_prueba")


def contribuciones_lineales(modelo, X: pd.DataFrame, features: list) -> pd.DataFrame:
    """Cuánto empuja cada señal el riesgo de cada cliente (exacto para la regresión logística)."""
    imp, esc, lr = modelo.steps[0][1], modelo.steps[1][1], modelo.steps[2][1]
    Z = esc.transform(imp.transform(X[features]))
    coef = lr.coef_[0]
    nombres = list(features) + [f"falta_{features[i]}" for i in imp.indicator_.features_] if imp.add_indicator else list(features)
    return pd.DataFrame(Z * coef, index=X.index, columns=nombres)[list(features)]


def contribuciones(modelo, X: pd.DataFrame, features: list) -> pd.DataFrame:
    """Aporte de cada señal al riesgo: exacto para la logística, SHAP para LightGBM."""
    if hasattr(modelo, "steps"):
        return contribuciones_lineales(modelo, X, features)
    import shap
    valores = shap.TreeExplainer(modelo).shap_values(X[features])
    if isinstance(valores, list):
        valores = valores[1]
    return pd.DataFrame(valores, index=X.index, columns=features)


def comparar(panel: pd.DataFrame, candidatos: dict) -> pd.DataFrame:
    """Backtest de varios modelos lado a lado. candidatos = {nombre: (features, fabrica)}."""
    filas = []
    for nombre, (feats, fab) in candidatos.items():
        bt = backtest(panel, feats, fab)
        r = bt.mean(numeric_only=True)
        r["captura_top20_ult_corte"] = bt["captura_top20"].iloc[-1]
        r.name = nombre
        filas.append(r)
    cols = ["captura_top20", "captura_top20_ult_corte", "captura_top20_nuevos", "precision_top20", "auc", "auc_pr", "brier"]
    return pd.DataFrame(filas)[cols]


def predicciones_cv(panel: pd.DataFrame, features: list, fabrica, k: int = 5, grupo: str = "cliente") -> np.ndarray:
    """Predicciones fuera de muestra con validación cruzada agrupada por cliente
    (un mismo cliente nunca está en entrenamiento y prueba a la vez)."""
    from sklearn.model_selection import GroupKFold
    oof = np.full(len(panel), np.nan)
    for tr, te in GroupKFold(n_splits=k).split(panel, panel["y"], panel[grupo]):
        m = fabrica().fit(panel.iloc[tr][features], panel.iloc[tr]["y"])
        oof[te] = m.predict_proba(panel.iloc[te][features])[:, 1]
    return oof


def comparar_cv(panel: pd.DataFrame, candidatos: dict, k: int = 5) -> pd.DataFrame:
    """Compara modelos sobre LAS MISMAS filas. Métricas por corte (como se usaría) y promediadas."""
    filas = []
    for nombre, (feats, fab) in candidatos.items():
        oof = predicciones_cv(panel, feats, fab, k)
        por_corte = [metricas(g["y"], oof[g.index.map(panel.index.get_loc)])
                     for _, g in panel.groupby("corte") if g["y"].sum() > 0]
        r = pd.DataFrame(por_corte).mean(numeric_only=True)
        r["filas"] = len(panel)
        r.name = nombre
        filas.append(r)
    return pd.DataFrame(filas)[["captura_top20", "precision_top20", "auc", "auc_pr", "brier", "filas"]]


def comparar_cv_repetido(panel: pd.DataFrame, candidatos: dict, repeticiones: int = 20, k: int = 5,
                         base: str = None) -> pd.DataFrame:
    """Repite la validación cruzada agrupada por cliente con particiones al azar distintas.
    Con pocos clientes, una sola partición puede engañar: esto muestra si la mejora es estable."""
    base = base or next(iter(candidatos))
    clientes = panel["cliente"].unique()
    res = {n: [] for n in candidatos}
    for r in range(repeticiones):
        rng = np.random.default_rng(r)
        fold_de = dict(zip(clientes, rng.permutation(len(clientes)) % k))
        folds = panel["cliente"].map(fold_de).to_numpy()
        for nombre, (feats, fab) in candidatos.items():
            oof = np.full(len(panel), np.nan)
            for f in range(k):
                tr, te = folds != f, folds == f
                if panel.loc[tr, "y"].nunique() < 2:
                    continue
                m = fab().fit(panel.loc[tr, feats], panel.loc[tr, "y"])
                oof[te] = m.predict_proba(panel.loc[te, feats])[:, 1]
            caps = [captura_top(g["y"], oof[g.index]) for _, g in panel.groupby("corte") if g["y"].sum() > 0]
            res[nombre].append(np.nanmean(caps))
    R = pd.DataFrame(res)
    t = pd.DataFrame({
        "captura_top20_media": R.mean(),
        "desv_estandar": R.std(),
        "pct_veces_gana_a_A": [(R[c] > R[base]).mean() if c != base else np.nan for c in R.columns],
    })
    t["filas"] = len(panel)
    return t
