"""Resume un bloque crudo de la API (decenas de MB) a tablas chicas.

Formato real de la API:
  historial.items[]  = tramos (status: stop / drive / event ..., title, start, end, stats, positions)
  positions[]        = un reporte cada ~5 s: t (hora de Lima), s (velocidad km/h), sensores{...}
  eventos.items[]    = eventos paginados (no se usan: los tramos "event" ya los traen)

Se guarda:
  <unidad>/<bloque>_min.csv.gz  una fila por minuto con reportes
  <unidad>/<bloque>_seg.csv.gz  una fila por tramo (stop/drive/event) con sus stats
No se guardan coordenadas (Ley 29733: no reconstruir domicilios ni rutinas).
"""
import re

import numpy as np
import pandas as pd

ODOMETRO = "Odómetro Total"
GNSS = "GNSS / GPS"
POT_SENAL = "Potencia Señal"
BAT_EXT = "Batería Ext"
BLOQUEO = "Bloqueo"

_num = re.compile(r"-?\d+(?:[.,]\d+)?")


def numero(v):
    if v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    m = _num.search(str(v))
    return float(m.group().replace(",", ".")) if m else np.nan


def _ts(nodo):
    try:
        return pd.to_datetime(nodo["time"]["timestamp"], unit="s", utc=True).tz_convert("America/Lima").tz_localize(None)
    except (TypeError, KeyError):
        return pd.NaT


def compactar_bloque(crudo: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    items = ((crudo or {}).get("historial") or {}).get("items") or []
    filas, tramos = [], []
    for it in items:
        stats = {s.get("key"): s.get("value") for s in (it.get("stats") or []) if isinstance(s, dict)}
        tramos.append({
            "status": it.get("status"), "title": it.get("title"),
            "inicio": _ts(it.get("start")), "fin": _ts(it.get("end")),
            "stats": "|".join(f"{k}={v}" for k, v in stats.items()),
        })
        for p in it.get("positions") or []:
            s = p.get("sensores") or {}
            filas.append((p.get("id"), p.get("t"), numero(p.get("s")), numero(s.get(ODOMETRO)),
                          s.get(GNSS), numero(s.get(POT_SENAL)), numero(s.get(BAT_EXT)), s.get(BLOQUEO)))

    seg = pd.DataFrame(tramos)
    if not filas:
        return pd.DataFrame(), seg
    p = pd.DataFrame(filas, columns=["id", "t", "vel", "odo_km", "gnss", "senal", "bat_ext", "bloqueo"])
    p["t"] = pd.to_datetime(p["t"], errors="coerce")       # ya viene en hora de Lima
    p = p.dropna(subset=["t"]).drop_duplicates(subset=["id", "t"]).sort_values("t")
    p["min"] = p["t"].dt.floor("min")
    # tiempo que "representa" cada reporte: hasta el siguiente, máx. 60 s (si no, es un hueco)
    p["dt"] = p["t"].shift(-1).sub(p["t"]).dt.total_seconds().clip(upper=60).fillna(5)
    p["mov"] = p["vel"] > 5
    p["dt_mov"] = p["dt"].where(p["mov"], 0)
    p["gnss_ok"] = p["gnss"].astype(str).str.contains("Con ubic", case=False, na=False)
    p["bloq_on"] = p["bloqueo"].astype(str).str.upper().eq("ON")
    g = p.groupby("min")
    m = pd.DataFrame({
        "n": g.size(),
        "vel_max": g["vel"].max(),
        "vel_media": g["vel"].mean(),
        "seg_mov": g["dt_mov"].sum(),           # segundos en movimiento dentro del minuto
        "odo_min": g["odo_km"].min(),
        "odo_max": g["odo_km"].max(),
        "gnss_ok": g["gnss_ok"].mean(),
        "senal": g["senal"].mean(),
        "bat_ext": g["bat_ext"].min(),
        "bloqueo": g["bloq_on"].max(),
    }).reset_index()
    return m, seg


def compactar_crudos_existentes():
    """Convierte los JSON ya bajados en data/gps_raw/<unidad>/<bloque>.json (sin volver a pedirlos)."""
    import json
    from pathlib import Path
    from src import config
    for carpeta in sorted(p for p in config.GPS_RAW.iterdir() if p.is_dir()):
        for f in sorted(carpeta.glob("*.json")):
            destino = config.GPS_COMPACTO / carpeta.name
            destino.mkdir(parents=True, exist_ok=True)
            m, s = compactar_bloque(json.loads(f.read_text(encoding="utf-8")))
            m.to_csv(destino / f"{f.stem}_min.csv.gz", index=False)
            s.to_csv(destino / f"{f.stem}_seg.csv.gz", index=False)
            print(f"{carpeta.name} {f.stem}: {len(m)} minutos, {len(s)} tramos")


if __name__ == "__main__":
    compactar_crudos_existentes()
