"""Carga del Excel, etiqueta y señales de pago, siempre respetando el corte temporal.

Regla de oro: para un corte C solo se usa lo que se sabía el día C.
- Una cuota está "pagada al corte" si su fecha de completado es <= C.
- El N° de pagos y el Comentario "Fraccionada" se conocen recién al 1 nov:
  NO se usan como señales en cortes simulados (sería fuga del futuro).
"""
import numpy as np
import pandas as pd

from src import config

COLUMNAS = {
    "Código de cliente": "cliente",
    "Código de unidad (API)": "unidad",
    "N° de cuota": "n_cuota",
    "Fecha esperada de pago": "fe",
    "N° de pagos": "n_pagos",
    "Fecha del primer pago": "f_primer",
    "Fecha en que se completó": "f_comp",
    "Días hasta el primer pago": "dias_primer",
    "Días de atraso (hasta completar)": "atraso_final",
    "Comentario": "comentario",
}


def cargar_cuotas(ruta=None) -> pd.DataFrame:
    df = pd.read_excel(ruta or config.EXCEL, sheet_name="Cuotas y pagos").rename(columns=COLUMNAS)
    df["fe"] = pd.to_datetime(df["fe"])
    for c in ["f_primer", "f_comp"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")   # "Sin pagos al 1 nov" -> NaT
    for c in ["dias_primer", "atraso_final"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")      # "No aplica" -> NaN
    df["refinanciada"] = df["comentario"].eq("Refinanciada")
    df = df.sort_values(["cliente", "fe"]).reset_index(drop=True)
    # Una refinanciada se reconoce cuando el cliente paga la cuota siguiente: guardamos esa fecha
    df["f_pago_siguiente"] = df.groupby("cliente")["f_primer"].shift(-1)
    return df


# --- Etiqueta ------------------------------------------------------------------
def _cuota_con_atraso(df: pd.DataFrame, fecha_obs: pd.Timestamp) -> pd.Series:
    """1 si la cuota llegó a UMBRAL días de atraso, 0 si no, NaN si aún no se puede saber."""
    limite = df["fe"] + pd.Timedelta(days=config.UMBRAL_ATRASO_DIAS)
    completada_tarde = df["f_comp"].notna() & (df["f_comp"] >= limite)
    sin_completar_vencida = df["f_comp"].isna() & (limite <= fecha_obs)
    y = (completada_tarde | sin_completar_vencida).astype(float)
    desconocida = df["f_comp"].isna() & (limite > fecha_obs)
    y[desconocida] = np.nan
    if not config.REFINANCIADA_ES_IMPAGA:
        y[df["refinanciada"]] = 0.0
    return y


def etiqueta(df: pd.DataFrame, corte: pd.Timestamp) -> pd.Series:
    """Por cliente: ¿alguna cuota con vencimiento en (corte, corte+HORIZONTE] llegó a 7+ días de atraso?"""
    fin = corte + pd.Timedelta(days=config.HORIZONTE_DIAS)
    ultimo_obs = fin + pd.Timedelta(days=config.UMBRAL_ATRASO_DIAS)
    if ultimo_obs > config.CORTE_FINAL:
        raise ValueError(f"Corte {corte.date()}: la ventana no se puede observar completa con datos al 1 nov.")
    v = df[(df["fe"] > corte) & (df["fe"] <= fin)].copy()
    v["y"] = _cuota_con_atraso(v, config.CORTE_FINAL)
    return v.groupby("cliente")["y"].max().rename("y")


# --- Señales de pago al corte ----------------------------------------------------
def features_pagos(df: pd.DataFrame, corte: pd.Timestamp) -> pd.DataFrame:
    """Una fila por cliente con cuotas por vencer en la ventana, con señales conocidas al corte."""
    fin = corte + pd.Timedelta(days=config.HORIZONTE_DIAS)
    clientes = df.loc[(df["fe"] > corte) & (df["fe"] <= fin), "cliente"].unique()
    d = df[df["cliente"].isin(clientes)].copy()

    pasado = d[d["fe"] <= corte].copy()
    pagada = pasado["f_comp"].notna() & (pasado["f_comp"] <= corte)
    # atraso visto al corte: el real si ya se pagó; si no, los días que lleva abierta (cota inferior)
    pasado["atraso_c"] = np.where(pagada, (pasado["f_comp"] - pasado["fe"]).dt.days,
                                  (corte - pasado["fe"]).dt.days)
    # refinanciada conocida al corte = marcada así y la cuota siguiente ya se pagó antes del corte
    refi_c = (pasado["refinanciada"] & (pasado["f_pago_siguiente"] <= corte)
              & (not config.REFINANCIADA_ES_IMPAGA))
    pasado["abierta"] = ~pagada & ~refi_c
    pasado["parcial"] = pasado["abierta"] & pasado["f_primer"].notna() & (pasado["f_primer"] <= corte)
    pasado.loc[~pasado["abierta"] & ~pagada, "atraso_c"] = 0   # refinanciada: no cuenta como atraso
    pasado["tarde1"] = pasado["atraso_c"] >= 1
    pasado["tarde7"] = pasado["atraso_c"] >= config.UMBRAL_ATRASO_DIAS

    g = pasado.groupby("cliente")
    f = pd.DataFrame(index=pd.Index(clientes, name="cliente"))
    f["n_cuotas_vencidas"] = g.size()
    f["atraso_ultima"] = g["atraso_c"].last()
    f["atraso_prom"] = g["atraso_c"].mean()
    f["atraso_max"] = g["atraso_c"].max()
    f["atraso_prom_ult2"] = g["atraso_c"].apply(lambda s: s.tail(2).mean())
    f["atraso_prom_previas"] = g["atraso_c"].apply(lambda s: s.iloc[:-2].mean() if len(s) > 2 else np.nan)
    f["tendencia_atraso"] = f["atraso_prom_ult2"] - f["atraso_prom_previas"]
    f["pct_tarde1"] = g["tarde1"].mean()
    f["pct_tarde7"] = g["tarde7"].mean()
    f["cuotas_abiertas"] = g["abierta"].sum()
    f["dias_abierta_max"] = pasado[pasado["abierta"]].groupby("cliente")["atraso_c"].max()
    f["en_mora_7_al_corte"] = (f["dias_abierta_max"] >= config.UMBRAL_ATRASO_DIAS).astype(int)
    f["pagos_parciales_abiertos"] = g["parcial"].sum()
    f["refinanciadas_previas"] = refi_c.groupby(pasado["cliente"]).sum()
    f["n_cuota_actual"] = g["n_cuota"].max()          # antigüedad del contrato

    futuro = d[d["fe"] > corte]
    adelantos = futuro["f_primer"].notna() & (futuro["f_primer"] <= corte)
    f["cuotas_adelantadas"] = adelantos.groupby(futuro["cliente"]).sum()

    # días desde el último pago (cualquier cuota) hasta el corte
    pagos_hechos = d.loc[d["f_primer"].notna() & (d["f_primer"] <= corte)]
    ult_pago = pd.concat([pagos_hechos.groupby("cliente")["f_primer"].max(),
                          d.loc[d["f_comp"] <= corte].groupby("cliente")["f_comp"].max()], axis=1).max(axis=1)
    f["dias_desde_ultimo_pago"] = (corte - ult_pago.reindex(f.index)).dt.days

    rellenar0 = ["cuotas_abiertas", "pagos_parciales_abiertos", "refinanciadas_previas",
                 "cuotas_adelantadas", "en_mora_7_al_corte"]
    f[rellenar0] = f[rellenar0].fillna(0)
    f["dias_abierta_max"] = f["dias_abierta_max"].fillna(0)
    f.insert(0, "corte", corte)
    return f


FEATURES_PAGOS = [
    "n_cuotas_vencidas", "atraso_ultima", "atraso_prom", "atraso_max", "atraso_prom_ult2",
    "tendencia_atraso", "pct_tarde1", "pct_tarde7", "cuotas_abiertas", "dias_abierta_max",
    "en_mora_7_al_corte", "pagos_parciales_abiertos", "refinanciadas_previas", "n_cuota_actual",
    "cuotas_adelantadas", "dias_desde_ultimo_pago",
]


def panel(df: pd.DataFrame, cortes=None) -> pd.DataFrame:
    """Apila las 'fotos' de entrenamiento: features + etiqueta por (cliente, corte)."""
    filas = []
    for c in (cortes if cortes is not None else config.CORTES_ENTRENAMIENTO):
        f = features_pagos(df, c).join(etiqueta(df, c))
        filas.append(f)
    return pd.concat(filas).reset_index()
