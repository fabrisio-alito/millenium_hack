"""De los minutos comprimidos (src/compactar.py) a señales diarias y semanales por vehículo.

Reglas del reto que se respetan aquí:
- Sin señal NO es inactividad: los días sin reportes quedan como NaN, nunca como 0 km.
- "Encendido"/ignition y "Movimiento" no son confiables: el movimiento se mide con la velocidad.
- km del día = avance del odómetro (sensor "Odómetro Total", en km).
- Se quitan reportes duplicados (en compactar.py).
- No se usan coordenadas (Ley 29733: no reconstruir domicilios ni rutinas).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


# --- Lectura ----------------------------------------------------------------------
def dias_cubiertos(carpeta: Path) -> pd.DatetimeIndex:
    """Días que SÍ se descargaron (según los nombres de archivo). Un día no descargado no es 'sin señal'."""
    dias = []
    for f in Path(carpeta).glob("*_seg.csv.gz"):
        partes = f.name.replace("_seg.csv.gz", "").split("_")
        ini = pd.Timestamp(partes[0])
        fin = pd.Timestamp(partes[1]) if len(partes) > 1 else ini + pd.Timedelta(days=6)   # formato viejo: 7 días
        dias.append(pd.date_range(ini, fin, freq="D"))
    return pd.DatetimeIndex(sorted(set().union(*dias))) if dias else pd.DatetimeIndex([])


def leer_unidad(carpeta: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    carpeta = Path(carpeta)
    mins = [pd.read_csv(f, parse_dates=["min"]) for f in sorted(carpeta.glob("*_min.csv.gz"))]
    segs = [pd.read_csv(f, parse_dates=["inicio", "fin"]) for f in sorted(carpeta.glob("*_seg.csv.gz"))]
    mins = [m for m in mins if not m.empty]
    segs = [s for s in segs if not s.empty]
    m = pd.concat(mins, ignore_index=True) if mins else pd.DataFrame()
    s = pd.concat(segs, ignore_index=True) if segs else pd.DataFrame()
    if not m.empty:
        m = m.drop_duplicates("min").sort_values("min").reset_index(drop=True)
        m["unidad"] = carpeta.name
    if not s.empty:
        s = s.drop_duplicates(["status", "title", "inicio"]).reset_index(drop=True)
        s["unidad"] = carpeta.name
    return m, s


# --- Días --------------------------------------------------------------------------
def diario(m: pd.DataFrame, s: pd.DataFrame = None) -> pd.DataFrame:
    """Una fila por unidad y día: km, horas en movimiento, cobertura, nocturno, excesos, eventos."""
    if m.empty:
        return pd.DataFrame()
    m = m[(m["min"] >= config.INICIO_HISTORIA) & (m["min"] < config.GPS_HASTA + pd.Timedelta(days=1))].copy()
    m["dia"] = m["min"].dt.normalize()
    # km: avance del odómetro entre minutos consecutivos, descartando saltos imposibles o negativos
    dt_min = m["min"].diff().dt.total_seconds().div(60)
    d_odo = m["odo_max"].diff()
    tope = dt_min.clip(lower=1) / 60 * 150 + 1           # máx. 150 km/h
    m["km"] = d_odo.where((d_odo >= 0) & (d_odo <= tope), np.nan)
    m["min_mov"] = (m["seg_mov"] / 60).clip(upper=1)
    hora = m["min"].dt.hour
    m["min_mov_noche"] = m["min_mov"].where((hora >= 22) | (hora < 5), 0)
    m["exceso"] = m["vel_max"] > 90
    m["sin_gps"] = m["gnss_ok"] < 0.5

    g = m.groupby(["unidad", "dia"])
    d = pd.DataFrame({
        "km": g["km"].sum(min_count=1),
        "horas_mov": g["min_mov"].sum() / 60,
        "horas_mov_noche": g["min_mov_noche"].sum() / 60,
        "horas_cobertura": g.size() / 60,               # minutos con al menos un reporte
        "reportes": g["n"].sum(),
        "excesos_vel": g["exceso"].sum(),
        "pct_sin_ubicacion": g["sin_gps"].mean(),
        "senal_media": g["senal"].mean(),
        "bloqueo": g["bloqueo"].max(),
        "hora_inicio": m[m["min_mov"] > 0].groupby(["unidad", "dia"])["min"].min().dt.hour,
    }).reset_index()

    if s is not None and not s.empty:
        ev = s[s["status"].eq("event")].copy()
        ev["dia"] = ev["inicio"].dt.normalize()
        ev["manip"] = ev["title"].astype(str).str.contains("manipul", case=False)
        e = ev.groupby(["unidad", "dia"]).agg(eventos=("title", "size"), eventos_manipulacion=("manip", "sum"))
        d = d.merge(e.reset_index(), on=["unidad", "dia"], how="left")
    for c in ["eventos", "eventos_manipulacion"]:
        d[c] = d.get(c, pd.Series(0, index=d.index)).fillna(0)

    d.loc[d["km"] > config.KM_MAX_DIA, "km"] = np.nan     # salto de odómetro imposible en un día
    d["dia_con_senal"] = d["horas_cobertura"] * 60 >= config.MIN_REPORTES_DIA
    cols = ["km", "horas_mov", "horas_mov_noche", "excesos_vel", "hora_inicio"]
    d.loc[~d["dia_con_senal"], cols] = np.nan              # sin señal -> NaN, no cero
    return d


def construir_diario(carpeta: Path = None) -> pd.DataFrame:
    carpeta = Path(carpeta or config.GPS_COMPACTO)
    partes, fallos = [], {}
    for u in sorted(p for p in carpeta.iterdir() if p.is_dir()):
        try:
            d = diario(*leer_unidad(u))
            cubiertos = dias_cubiertos(u)
            cubiertos = cubiertos[(cubiertos >= config.INICIO_HISTORIA) & (cubiertos <= config.GPS_HASTA)]
            partes.append(completar_calendario(d, u.name, cubiertos))
        except Exception as e:   # una unidad mala no debe tumbar todo
            fallos[u.name] = f"{type(e).__name__}: {str(e)[:150]}"
    if fallos:
        print(f"{len(fallos)} unidades no se pudieron leer, p. ej.: {list(fallos.items())[:2]}")
    partes = [x for x in partes if not x.empty]
    d = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()
    if d.empty:
        return d
    # Un día sin NINGÚN reporte en NINGUNA unidad no es "sin señal": es que el token no lo cubría
    # (p. ej. el token viejo corta el 31/10 a las 23:59 aunque se pida hasta el 1/11). Se quita.
    senal_global = d.groupby("dia")["dia_con_senal"].sum()
    sin_datos = senal_global[senal_global == 0].index
    if len(sin_datos):
        print("Días sin datos en ninguna unidad (no descargados, se ignoran):",
              [x.strftime("%d/%m") for x in sin_datos][:10])
    return d[~d["dia"].isin(sin_datos)].reset_index(drop=True)


def completar_calendario(d: pd.DataFrame, unidad: str, cubiertos: pd.DatetimeIndex) -> pd.DataFrame:
    """Días descargados sin reportes -> 'sin señal' (NaN). Días NO descargados no aparecen."""
    if len(cubiertos) == 0:
        return pd.DataFrame()
    base = pd.DataFrame({"unidad": unidad, "dia": cubiertos})
    d = base.merge(d, on=["unidad", "dia"], how="left") if not d.empty else base
    d["dia_con_senal"] = d.get("dia_con_senal", pd.Series(False, index=d.index)).fillna(False).astype(bool)
    for c in ["horas_cobertura", "reportes", "eventos", "eventos_manipulacion"]:
        d[c] = d.get(c, pd.Series(0.0, index=d.index)).fillna(0)
    return d


# --- Señales al corte -------------------------------------------------------------
UMBRAL_DIA_TRABAJADO_KM = 30


def _resumen(v: pd.DataFrame, sufijo: str) -> pd.DataFrame:
    g = v.groupby("unidad")
    gc = v[v["dia_con_senal"]].groupby("unidad")
    return pd.DataFrame({
        f"dias_senal_{sufijo}": g["dia_con_senal"].sum(),
        f"dias_bajados_{sufijo}": g.size(),
        f"km_dia_{sufijo}": gc["km"].mean(),
        f"horas_mov_dia_{sufijo}": gc["horas_mov"].mean(),
        f"pct_dias_trab_{sufijo}": gc["km"].apply(lambda s: (s >= UMBRAL_DIA_TRABAJADO_KM).mean()),
        f"pct_noche_{sufijo}": gc["horas_mov_noche"].sum() / gc["horas_mov"].sum().replace(0, np.nan),
        f"excesos_dia_{sufijo}": gc["excesos_vel"].mean(),
        f"hora_inicio_{sufijo}": gc["hora_inicio"].mean(),
        f"manipulacion_{sufijo}": g["eventos_manipulacion"].sum(),
        f"sin_ubicacion_{sufijo}": gc["pct_sin_ubicacion"].mean(),
    })


def features_gps(d: pd.DataFrame, corte: pd.Timestamp) -> pd.DataFrame:
    """Última semana vs. sus 3 semanas previas (deriva del propio vehículo). Solo datos <= corte."""
    ult = d[(d["dia"] > corte - pd.Timedelta(days=7)) & (d["dia"] <= corte)]
    base = d[(d["dia"] > corte - pd.Timedelta(days=28)) & (d["dia"] <= corte - pd.Timedelta(days=7))]
    f = _resumen(ult, "7d").join(_resumen(base, "base"), how="outer")
    f["cobertura_7d"] = f["dias_senal_7d"] / f["dias_bajados_7d"]
    for m in ["km_dia", "horas_mov_dia", "pct_dias_trab"]:
        f[f"cambio_{m}"] = f[f"{m}_7d"] / f[f"{m}_base"].replace(0, np.nan) - 1
    f["cambio_hora_inicio"] = f["hora_inicio_7d"] - f["hora_inicio_base"]
    hasta = d[(d["dia"] <= corte) & (d["dia"] > corte - pd.Timedelta(days=28))].sort_values("dia")
    f["dias_sin_senal_seguidos"] = hasta.groupby("unidad")["dia_con_senal"].apply(
        lambda s: int((~s[::-1].astype(bool)).cumprod().sum()))
    f = f.apply(pd.to_numeric, errors="coerce").astype(float)
    return f[f["dias_bajados_7d"].fillna(0) >= 3]      # sin al menos 3 días bajados, no hay dato (NaN)


FEATURES_GPS = [
    "km_dia_7d", "horas_mov_dia_7d", "pct_dias_trab_7d", "cobertura_7d",
    "cambio_km_dia", "cambio_horas_mov_dia", "cambio_pct_dias_trab", "dias_sin_senal_seguidos",
    "pct_noche_7d", "excesos_dia_7d", "cambio_hora_inicio", "manipulacion_7d", "sin_ubicacion_7d",
]
