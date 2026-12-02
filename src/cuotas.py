"""Entregable 2 (regla nueva de Millennium, 30/11): predicción POR CUOTA.

- Se predicen las 2 cuotas de cada cliente que vencen del 2 al 15/11 (702 cuotas).
- No entran los contratos en mora al corte. Definición que reproduce exactamente las 702:
  alguna cuota vencida hace 7+ días y no completada al corte, CONTANDO las refinanciadas.
- Cuota atrasada = se paga con 7+ días de atraso o sigue impaga al 30/11.
- Pagos: solo hasta el corte (1/11). GPS: hasta el día anterior al vencimiento de la cuota,
  como máximo una semana después del corte (la API da hasta el 8/11).

Entrenamiento: se simula lo mismo en cortes pasados (6 sep - 11 oct): pagos al corte C,
GPS hasta min(vencimiento - 1, C + 7 días), etiqueta observada al 1/11.
"""
import numpy as np
import pandas as pd

from src import config, gps, pagos


def en_mora_regla_millennium(df: pd.DataFrame, corte: pd.Timestamp) -> pd.Series:
    """Clientes con una cuota vencida hace 7+ días sin completar al corte (refinanciadas incluidas)."""
    p = df[df["fe"] <= corte - pd.Timedelta(days=config.UMBRAL_ATRASO_DIAS)]
    abierta = p["f_comp"].isna() | (p["f_comp"] > corte)
    return p[abierta].groupby("cliente").size().gt(0)


def cuota_atrasada(v: pd.DataFrame, fecha_obs: pd.Timestamp) -> pd.Series:
    """1 = 7+ días de atraso o impaga; NaN si todavía no se puede saber. Refinanciada = impaga."""
    limite = v["fe"] + pd.Timedelta(days=config.UMBRAL_ATRASO_DIAS)
    tarde = v["f_comp"].notna() & (v["f_comp"] >= limite)
    impaga = v["f_comp"].isna() & (limite <= fecha_obs)
    y = (tarde | impaga).astype(float)
    y[v["f_comp"].isna() & (limite > fecha_obs)] = np.nan
    return y


def _gps_por_fecha(dia_gps, fechas):
    """features_gps calculadas una vez por cada fecha de corte de GPS distinta."""
    if dia_gps is None or dia_gps.empty:
        return {}
    return {f: gps.features_gps(dia_gps, f) for f in sorted(set(fechas))}


def filas_cuotas(df: pd.DataFrame, corte: pd.Timestamp, dia_gps: pd.DataFrame = None,
                 gps_max: pd.Timestamp = None, con_etiqueta: bool = True) -> pd.DataFrame:
    """Una fila por cuota que vence en (corte, corte+14] de clientes NO en mora al corte."""
    fin = corte + pd.Timedelta(days=config.HORIZONTE_DIAS)
    gps_max = gps_max or corte + pd.Timedelta(days=7)
    mora = en_mora_regla_millennium(df, corte)
    v = df[(df["fe"] > corte) & (df["fe"] <= fin) & ~df["cliente"].isin(mora[mora].index)].copy()

    fp = pagos.features_pagos(df, corte).drop(columns="corte")
    v = v.join(fp, on="cliente")
    v["corte"] = corte
    v["dias_al_vencimiento"] = (v["fe"] - corte).dt.days
    v["orden_en_ventana"] = v.groupby("cliente")["fe"].rank(method="first")
    v["dia_semana_venc"] = v["fe"].dt.dayofweek
    v["pagada_antes_del_corte"] = (v["f_comp"].notna() & (v["f_comp"] <= corte)).astype(int)
    v["pago_parcial_antes_del_corte"] = (v["f_primer"].notna() & (v["f_primer"] <= corte)).astype(int)

    # GPS: hasta el día anterior al vencimiento, sin pasar de gps_max
    v["fecha_gps"] = np.minimum(v["fe"] - pd.Timedelta(days=1), gps_max)
    v["dias_gps_post_corte"] = (v["fecha_gps"] - corte).dt.days
    tablas = _gps_por_fecha(dia_gps, v["fecha_gps"])
    if tablas:
        partes = []
        for f, g in v.groupby("fecha_gps"):
            partes.append(g.join(tablas[f], on="unidad"))
        v = pd.concat(partes)
        # cambio de la semana post-corte vs. la semana previa al corte (solo cuando hay días post-corte)
        previo = gps.features_gps(dia_gps, corte)[["km_dia_7d", "pct_dias_trab_7d"]].add_suffix("_al_corte")
        v = v.join(previo, on="unidad")
        v["cambio_km_post_corte"] = (v["km_dia_7d"] / v["km_dia_7d_al_corte"].replace(0, np.nan) - 1).where(
            v["dias_gps_post_corte"] >= 3)
    if con_etiqueta:
        v["y"] = cuota_atrasada(v, config.CORTE_FINAL)
    return v.set_index(["cliente", "n_cuota"]).sort_index()


FEATURES_CUOTA = ["dias_al_vencimiento", "orden_en_ventana", "dia_semana_venc",
                  "pagada_antes_del_corte", "pago_parcial_antes_del_corte", "dias_gps_post_corte"]
FEATURES_GPS_POST = ["cambio_km_post_corte"]


def panel_cuotas(df, dia_gps=None, cortes=None):
    filas = [filas_cuotas(df, c, dia_gps) for c in (cortes if cortes is not None else config.CORTES_ENTRENAMIENTO)]
    return pd.concat(filas).reset_index()


def llenar_plantilla(plantilla: pd.DataFrame, prob: pd.Series, filas: pd.DataFrame) -> pd.DataFrame:
    """Pone la probabilidad en la plantilla oficial, detectando sus columnas por nombre.
    prob y filas vienen indexadas por (cliente, n_cuota); filas trae 'fe' (vencimiento)."""
    cols = {c.lower(): c for c in plantilla.columns}
    buscar = lambda *claves: next((cols[c] for c in cols if all(k in c for k in claves)), None)
    c_cli = buscar("cliente") or buscar("contrato")
    c_cuota = buscar("n", "cuota") or buscar("cuota")
    c_fecha = buscar("fecha", "esper") or buscar("venc") or buscar("fecha", "pago")
    c_prob = buscar("probab") or "probabilidad"
    if c_cli is None:
        raise KeyError(f"No encuentro la columna de cliente en la plantilla: {list(plantilla.columns)}")
    base = filas[["fe"]].assign(p=prob).reset_index()
    out = plantilla.copy()
    if c_cuota is not None and pd.api.types.is_numeric_dtype(out[c_cuota]):
        llave = dict(zip(zip(base["cliente"], base["n_cuota"]), base["p"]))
        out[c_prob] = [llave.get((a, b)) for a, b in zip(out[c_cli], out[c_cuota])]
    elif c_fecha is not None:
        fechas = pd.to_datetime(out[c_fecha], dayfirst=True, errors="coerce")
        llave = dict(zip(zip(base["cliente"], base["fe"]), base["p"]))
        out[c_prob] = [llave.get((a, b)) for a, b in zip(out[c_cli], fechas)]
    else:
        raise KeyError(f"No sé cómo identificar la cuota en la plantilla: {list(plantilla.columns)}")
    faltan = out[c_prob].isna().sum()
    if faltan:
        print(f"OJO: {faltan} filas de la plantilla sin predicción (revisar llaves)")
    out[c_prob] = out[c_prob].astype(float).round(4)
    return out
