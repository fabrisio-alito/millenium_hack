"""Descarga el GPS de cada unidad, lo comprime al vuelo y guarda solo lo que usamos.

Uso (desde la raíz del proyecto):
    python -m src.descargar_gps --solo 1                 # prueba con una unidad
    python -m src.descargar_gps                          # todo, 3 conexiones a la vez
    python -m src.descargar_gps --parte 1 --de 4         # repartir entre 4 laptops (cada una su número)
    python -m src.descargar_gps --dias-por-bloque 3      # si el servidor corta con bloques grandes
    python -m src.descargar_gps --grupo e2 --desde 2026-10-19T00:00:00 --hasta 2026-11-08T23:59:59

- La API exige from/to en ISO-8601 (sin zona = hora de Lima).
- Cada bloque crudo pesa ~20 MB (un reporte cada 5 s). Se resume a 1 fila por minuto
  (src/compactar.py) y el JSON se descarta: ~150 MB -> ~1-2 MB por unidad.
- Se baja primero la semana MÁS RECIENTE de todas las unidades, luego la anterior, etc.
  Si se corta, lo bajado ya sirve para predecir.
- Si un bloque ya está guardado no se vuelve a pedir: se puede cortar (Ctrl+C) y retomar.
- El token se lee de .env (MILLENNIUM_API_KEY).
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from dotenv import load_dotenv

from src import config
from src.compactar import compactar_bloque

_local = threading.local()
_lock = threading.Lock()


def unidades_del_excel() -> list[str]:
    df = pd.read_excel(config.EXCEL, sheet_name="Cuotas y pagos", usecols=["Código de unidad (API)"])
    return sorted(df["Código de unidad (API)"].dropna().astype(str).unique())


def unidades_por_grupo(grupo: str, muestra: int) -> list[str]:
    """e2 = clientes del entregable 2 (351, sin mora al corte); e1 = resto de la plantilla 1;
    entrenamiento = muestra fija (misma en todas las laptops) para entrenar; todas = las 498."""
    from src import cuotas, pagos
    df = pagos.cargar_cuotas()
    cli_uni = df.drop_duplicates("cliente").set_index("cliente")["unidad"]
    todas = sorted(cli_uni.unique())
    if grupo == "todas":
        return todas
    mora = cuotas.en_mora_regla_millennium(df, config.CORTE_FINAL)
    ventana = df[(df["fe"] > config.CORTE_FINAL) & (df["fe"] <= config.CORTE_FINAL + pd.Timedelta(days=14))]
    e2 = sorted(set(cli_uni[ventana.loc[~ventana["cliente"].isin(mora[mora].index), "cliente"].unique()]))
    if grupo == "e2":
        return e2
    if grupo == "e1":
        return sorted(set(cli_uni[ventana["cliente"].unique()]) - set(e2))
    if grupo == "entrenamiento":
        return sorted(pd.Series(todas).sample(n=min(muestra, len(todas)), random_state=2026))
    raise SystemExit(f"Grupo desconocido: {grupo}")


class _SinRespuesta:
    """Respuesta falsa para cuando el servidor corta la conexión o no responde."""
    def __init__(self, motivo):
        self.status_code, self.text, self.headers, self.content = 0, motivo, {}, b""


def _sesion(token):
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["X-API-Key"] = token
    return _local.s


def pedir(sesion: requests.Session, code: str, params: dict, intentos: int = 4):
    """GET con reintentos. Cortes de conexión, timeouts y 5xx: espera creciente (5, 15, 30, 60 s)."""
    url = f"{config.API_BASE}/code/{code}"
    esperas = [5, 15, 30, 60]
    r = None
    for intento in range(intentos):
        try:
            r = sesion.get(url, params=params, timeout=180)
        except requests.exceptions.RequestException as e:
            r = _SinRespuesta(f"{type(e).__name__}: {str(e)[:150]}")
            print(f"  {code} {params.get('from', '')[:10]}: conexión cortada, reintento en {esperas[intento]}s")
            time.sleep(esperas[intento])
            continue
        if r.status_code == 429:
            espera = int(r.headers.get("Retry-After", "30"))
            print(f"  429: espero {espera}s (límite compartido)")
            time.sleep(espera + 1)
            continue
        if r.status_code >= 500:
            print(f"  {code} {params.get('from', '')[:10]}: error {r.status_code}, reintento en {esperas[intento]}s")
            time.sleep(esperas[intento])
            continue
        return r
    return r


def _rutas(code, ini, fin=None):
    carpeta = config.GPS_COMPACTO / code
    nombre = f"{ini:%Y-%m-%d}_{fin:%Y-%m-%d}" if fin is not None else f"{ini:%Y-%m-%d}"
    return carpeta, carpeta / f"{nombre}_min.csv.gz", carpeta / f"{nombre}_seg.csv.gz"


def ya_bajado(code, ini) -> bool:
    carpeta = config.GPS_COMPACTO / code
    return carpeta.exists() and any(carpeta.glob(f"{ini:%Y-%m-%d}*_seg.csv.gz"))


def bajar_bloque(token, code, ini, fin, guardar_crudo=False):
    carpeta, f_min, f_seg = _rutas(code, ini, fin)
    params = {"from": ini.strftime("%Y-%m-%dT%H:%M:%S"), "to": fin.strftime("%Y-%m-%dT%H:%M:%S")}
    t0 = time.time()
    r = pedir(_sesion(token), code, params)
    if r.status_code != 200:
        return False, f"{r.status_code} {r.text[:300]}"
    try:
        crudo = r.json()
    except ValueError:
        return False, "respuesta no es JSON"
    minutos, tramos = compactar_bloque(crudo)
    carpeta.mkdir(parents=True, exist_ok=True)
    if guardar_crudo:
        (config.GPS_RAW / code).mkdir(parents=True, exist_ok=True)
        (config.GPS_RAW / code / f"{ini:%Y-%m-%d}.json").write_text(r.text, encoding="utf-8")
    minutos.to_csv(f_min, index=False)
    tramos.to_csv(f_seg, index=False)       # se escribe al final: marca el bloque como completo
    time.sleep(config.API_PAUSA_SEG)
    return True, f"{len(r.content)/1e6:.0f} MB -> {len(minutos)} min en {time.time()-t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", type=int, default=None, help="descargar solo N unidades (prueba)")
    ap.add_argument("--desde", default="2026-08-31T00:00:00", help="from (ISO-8601, hora de Lima)")
    ap.add_argument("--hasta", default="2026-11-01T23:59:59", help="to (ISO-8601, hora de Lima)")
    ap.add_argument("--dias-por-bloque", type=int, default=7, help="tamaño de cada consulta")
    ap.add_argument("--hilos", type=int, default=3, help="conexiones a la vez (no subir mucho: el límite es compartido)")
    ap.add_argument("--parte", type=int, default=1, help="qué parte bajar si se reparten entre laptops")
    ap.add_argument("--de", type=int, default=1, help="en cuántas partes se reparte")
    ap.add_argument("--grupo", default="todas", choices=["todas", "e2", "e1", "entrenamiento"],
                    help="qué unidades bajar (ver README)")
    ap.add_argument("--muestra", type=int, default=150, help="tamaño de la muestra del grupo entrenamiento")
    ap.add_argument("--guardar-crudo", action="store_true", help="guardar también el JSON completo (pesa mucho)")
    args = ap.parse_args()

    load_dotenv(config.RAIZ / ".env")
    token = os.getenv("MILLENNIUM_API_KEY")
    if not token:
        sys.exit("Falta MILLENNIUM_API_KEY en .env (copien .env.example a .env y peguen el token).")

    desde, hasta = pd.Timestamp(args.desde), pd.Timestamp(args.hasta)
    bloques, ini = [], desde
    while ini <= hasta:
        fin = min(ini + pd.Timedelta(days=args.dias_por_bloque) - pd.Timedelta(seconds=1), hasta)
        bloques.append((ini, fin))
        ini = fin + pd.Timedelta(seconds=1)
    bloques = bloques[::-1]                     # primero lo más reciente

    codigos = unidades_por_grupo(args.grupo, args.muestra)[args.parte - 1::args.de]
    if args.solo:
        codigos = codigos[: args.solo]

    tareas = [(c, i, f) for i, f in bloques for c in codigos if not ya_bajado(c, i)]
    total = len(codigos) * len(bloques)
    print(f"{len(codigos)} unidades x {len(bloques)} bloques = {total} consultas; faltan {len(tareas)}. "
          f"{args.hilos} conexiones. Se puede cortar con Ctrl+C y retomar.")

    config.GPS_COMPACTO.mkdir(parents=True, exist_ok=True)
    errores, hechas = {}, total - len(tareas)
    t0 = time.time()
    ex = ThreadPoolExecutor(max_workers=args.hilos)
    try:
        futuros = {ex.submit(bajar_bloque, token, c, i, f, args.guardar_crudo): (c, i) for c, i, f in tareas}
        for fut in as_completed(futuros):
            c, i = futuros[fut]
            try:
                ok, msg = fut.result()
            except Exception as e:      # un bloque raro no debe tumbar la descarga
                ok, msg = False, f"{type(e).__name__}: {e}"
            with _lock:
                hechas += 1
                if not ok:
                    errores[f"{c} {i:%Y-%m-%d}"] = msg
                    if msg.startswith("401"):
                        print("401: token inválido. Revisen .env.")
                        os._exit(1)
                ritmo = (time.time() - t0) / max(1, hechas - (total - len(tareas)))
                restante = ritmo * (total - hechas) / 60
                print(f"[{hechas}/{total}] {c} {i:%d-%b}: {'OK ' + msg if ok else 'ERROR ' + msg[:80]}"
                      f"  (quedan ~{restante:.0f} min)")
    except KeyboardInterrupt:
        print("\nInterrumpido. Lo descargado queda guardado; vuelvan a correr para continuar.")
        ex.shutdown(wait=False, cancel_futures=True)
        os._exit(0)
    ex.shutdown()
    if errores:
        (config.GPS_COMPACTO / "_errores.json").write_text(json.dumps(errores, indent=2), encoding="utf-8")
        print(f"{len(errores)} bloques con error -> data/gps_compacto/_errores.json "
              "(vuelvan a correr: solo pide lo que falta)")
    print("Listo.")


if __name__ == "__main__":
    main()
