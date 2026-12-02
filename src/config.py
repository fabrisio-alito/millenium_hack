"""Configuración central del proyecto.

Todo lo que pueda cambiar por una regla de negocio está aquí, para ajustarlo
en un solo lugar cuando la organización anuncie el cambio.
"""
from pathlib import Path

import pandas as pd

# --- Rutas -------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"                      # en .gitignore: nunca se sube
EXCEL = DATA / "millennium-cuotas-y-pagos-1nov.xlsx"
PLANTILLA = DATA / "plantilla_predicciones.csv"                 # entregable 1 (por contrato)
PLANTILLA_CUOTAS = DATA / "plantilla_predicciones_cuota.csv"    # entregable 2 (por cuota), nombre oficial
# Nombres oficiales de los entregables (anuncio del 30/11)
SALIDA_E1 = "predicciones_contrato.csv"
SALIDA_E2 = "predicciones_cuota.csv"
GPS_RAW = DATA / "gps_raw"                # JSON crudos (solo si se usa --guardar-crudo; pesan mucho)
GPS_COMPACTO = DATA / "gps_compacto"      # 1 fila por minuto + tramos, por unidad y bloque
GPS_PROCESADO = DATA / "gps_diario.pkl"
SALIDAS = RAIZ / "outputs"                # en .gitignore

# --- Fechas del reto -----------------------------------------------------------
CORTE_FINAL = pd.Timestamp("2026-11-01")  # fecha de corte oficial (domingo)
INICIO_HISTORIA = pd.Timestamp("2026-08-31")
GPS_HASTA = pd.Timestamp("2026-11-08")    # regla nueva: la API da GPS hasta el 8/11 (solo para el entregable 2)

# Cortes simulados para entrenar (domingos). El último debe permitir observar
# la ventana completa: corte + HORIZONTE + UMBRAL <= CORTE_FINAL.
CORTES_ENTRENAMIENTO = pd.date_range("2026-09-06", "2026-10-11", freq="7D")

# --- Reglas de negocio (ajustables) ----------------------------------------------
UMBRAL_ATRASO_DIAS = 7       # "7 o más días de atraso"
HORIZONTE_DIAS = 14          # "en las próximas dos semanas"
REFINANCIADA_ES_IMPAGA = False   # Definiciones: una cuota refinanciada NO es impaga
TOP_ALERTA = 0.20            # cobranzas atiende al 20 % de mayor riesgo

# --- GPS ---------------------------------------------------------------------
API_BASE = "https://millenniumtracker.com/api/integrations/v1"
API_PAUSA_SEG = 1.0          # ~60 req/min: el límite (240/min) es compartido entre equipos
VELOCIDAD_MOVIMIENTO_KMH = 5  # se considera "en movimiento" sobre esta velocidad
HUECO_SIN_SENAL_MIN = 30      # sin reportes por más de esto = sin señal (no es 0 km)
KM_MAX_DIA = 800              # más que esto en un día = error del odómetro (se deja NaN)
ALERTAS_MANIPULACION_SEMANA = 3   # desde cuántas alertas "Posible Manipulacion" en 7 días se revisa el equipo
MIN_REPORTES_DIA = 3          # un día con menos reportes que esto cuenta como "sin señal"
# Ojo: un vehículo estacionado normalmente sigue reportando (velocidad 0). Por eso un día
# con reportes pero sin movimiento = no trabajó; un día sin reportes = sin señal (NaN).
