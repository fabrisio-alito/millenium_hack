"""De probabilidades a una lista que cobranzas entiende sin ayuda: motivo + acción.

Las acciones son gestiones de cobranza sugeridas. Ninguna sanción se aplica sin
revisión de una persona (reglas del reto). Nunca se propone inmovilizar el vehículo.
"""
import numpy as np
import pandas as pd

from src import config

# Cómo se lee cada señal en lenguaje de cobranzas (solo se usan las que suben el riesgo)
FRASES = {
    "atraso_ultima": lambda v: f"pagó su última cuota con {v:.0f} días de atraso",
    "atraso_prom": lambda v: f"se atrasa {v:.1f} días en promedio",
    "atraso_max": lambda v: f"llegó a {v:.0f} días de atraso",
    "atraso_prom_ult2": lambda v: f"en sus 2 últimas cuotas se atrasó {v:.1f} días en promedio",
    "tendencia_atraso": lambda v: f"sus atrasos empeoran ({v:+.0f} días vs. antes)",
    "pct_tarde1": lambda v: f"pagó tarde el {v:.0%} de sus cuotas",
    "pct_tarde7": lambda v: f"se atrasó 7+ días en el {v:.0%} de sus cuotas",
    "cuotas_abiertas": lambda v: f"tiene {v:.0f} cuota(s) sin completar",
    "dias_abierta_max": lambda v: f"tiene una cuota abierta hace {v:.0f} días",
    "en_mora_7_al_corte": lambda v: "ya tiene una cuota con 7+ días de atraso",
    "pagos_parciales_abiertos": lambda v: f"tiene {v:.0f} cuota(s) pagada(s) solo en parte",
    "refinanciadas_previas": lambda v: "tuvo una cuota refinanciada",
    "dias_desde_ultimo_pago": lambda v: f"no registra pagos hace {v:.0f} días",
    "n_cuota_actual": lambda v: f"contrato en la cuota {v:.0f}",
    "n_cuotas_vencidas": lambda v: f"{v:.0f} cuotas en el historial",
    "cuotas_adelantadas": lambda v: "adelantó cuotas",
    # GPS
    "km_dia_7d": lambda v: f"manejó {v:.0f} km/día la última semana",
    "horas_mov_dia_7d": lambda v: f"manejó {v:.1f} h/día la última semana",
    "pct_dias_trab_7d": lambda v: f"trabajó {v*7:.0f} de 7 días",
    "cobertura_7d": lambda v: f"el GPS reportó solo {v*7:.0f} de 7 días",
    "cambio_km_dia": lambda v: f"manejó {abs(v):.0%} {'menos' if v < 0 else 'más'} km que en sus semanas previas",
    "cambio_horas_mov_dia": lambda v: f"manejó {abs(v):.0%} {'menos' if v < 0 else 'más'} horas que antes",
    "cambio_pct_dias_trab": lambda v: f"trabajó {abs(v):.0%} {'menos' if v < 0 else 'más'} días que antes",
    "dias_sin_senal_seguidos": lambda v: f"GPS sin señal hace {v:.0f} días",
    "pct_noche_7d": lambda v: f"{v:.0%} de su manejo fue de noche",
    "excesos_dia_7d": lambda v: f"{v:.1f} excesos de velocidad por día",
    "manipulacion_7d": lambda v: f"{v:.0f} alerta(s) de posible manipulación del GPS en la semana",
    "sin_ubicacion_7d": lambda v: f"el GPS estuvo sin ubicación el {v:.0%} del tiempo",
    "cambio_hora_inicio": lambda v: f"empieza a manejar {abs(v):.1f} h {'más tarde' if v > 0 else 'más temprano'}",
}


# Señales que pesan en el modelo pero no sirven como explicación para cobranzas
NO_MOTIVO = {"n_cuotas_vencidas", "n_cuota_actual"}


def motivos(contrib: pd.DataFrame, X: pd.DataFrame, n: int = 2) -> pd.Series:
    """Las n señales que más empujan el riesgo de cada cliente, en una frase."""
    textos = []
    for i in contrib.index:
        fila = contrib.loc[i].sort_values(ascending=False)
        partes = []
        for feat, aporte in fila.items():
            if aporte <= 0 or len(partes) >= n:
                break
            v = X.at[i, feat]
            if pd.isna(v) or feat not in FRASES or feat in NO_MOTIVO:
                continue
            if feat.startswith("cambio_") and feat != "cambio_hora_inicio" and v >= 0:
                continue   # "manejó más" no se le explica a cobranzas como motivo de riesgo
            partes.append(FRASES[feat](v))
        textos.append((lambda t: t[:1].upper() + t[1:])("; ".join(partes)) if partes else "Riesgo por combinación de señales menores")
    return pd.Series(textos, index=contrib.index)


def accion(fila: pd.Series, en_alerta: bool, umbral_manip: float = None) -> tuple[str, str]:
    """(perfil, acción sugerida). Reglas simples y explicables."""
    umbral_manip = config.ALERTAS_MANIPULACION_SEMANA if umbral_manip is None else umbral_manip
    sin_senal = fila.get("dias_sin_senal_seguidos", 0) >= 3 or fila.get("cobertura_7d", 1) <= 3 / 7
    cambio = fila.get("cambio_km_dia", np.nan)
    cambio_dias = fila.get("cambio_pct_dias_trab", np.nan)
    esfuerzo_bajo = ((pd.notna(cambio) and cambio <= -0.25)
                     or (pd.notna(cambio_dias) and cambio_dias <= -0.25)
                     or fila.get("pct_dias_trab_7d", 1) <= 3 / 7)
    en_mora = fila.get("dias_abierta_max", 0) >= config.UMBRAL_ATRASO_DIAS

    if not en_alerta:
        if esfuerzo_bajo:
            return "Vigilar", "Sin gestión esta semana; revisar de nuevo el próximo corte (bajó su uso)"
        return "Al día", "Sin gestión: seguimiento normal"
    if fila.get("manipulacion_7d", 0) >= umbral_manip:
        return "Alerta de GPS", "Revisión humana del equipo GPS (posible manipulación) antes de cualquier gestión; no es sanción"
    if sin_senal:
        return "Sin señal GPS", "Contactar para confirmar que el vehículo opera y revisar el equipo GPS (no es sanción)"
    sin_dato_uso = pd.isna(cambio)
    if en_mora and esfuerzo_bajo:
        return "Mora + menos trabajo", "Llamada de gestión: entender la caída de ingresos y ofrecer acuerdo de pago fraccionado"
    if en_mora and sin_dato_uso:
        return "Mora", "Llamada de cobranza: entender la causa y acordar fecha de pago o fraccionamiento"
    if en_mora:
        return "Mora, sigue trabajando", "Llamada de cobranza: acordar fecha de pago concreta (sigue manejando, puede pagar)"
    if esfuerzo_bajo:
        return "Menos trabajo, aún al día", "Llamada preventiva antes del vencimiento: preguntar por ingresos y ofrecer fraccionar"
    if fila.get("probabilidad", 0) >= 0.6 or fila.get("pct_tarde7", 0) >= 0.5:
        return "Atrasos repetidos", "Llamada preventiva 2-3 días antes del vencimiento: confirmar fecha y medio de pago"
    return "Riesgo por historial de pago", "Recordatorio por WhatsApp 2 días antes del vencimiento"


def lista_priorizada(base: pd.DataFrame, prob: pd.Series, contrib: pd.DataFrame) -> pd.DataFrame:
    """Lista para cobranzas, ordenada de mayor a menor riesgo."""
    out = base.copy()
    out["probabilidad"] = prob
    out = out.sort_values("probabilidad", ascending=False)
    k = int(np.ceil(config.TOP_ALERTA * len(out)))
    out["prioridad"] = np.arange(1, len(out) + 1)
    out["en_alerta"] = out["prioridad"] <= k
    out["motivo"] = motivos(contrib.loc[out.index], out)
    # "Posible Manipulacion" es un evento frecuente en los datos reales: solo se marca como alerta
    # cuando el vehículo está entre el 5 % con más eventos de la semana (y al menos el mínimo de config)
    umbral = config.ALERTAS_MANIPULACION_SEMANA
    if "manipulacion_7d" in out and out["manipulacion_7d"].notna().any():
        umbral = max(umbral, float(out["manipulacion_7d"].quantile(0.95)) + 1e-9)
    out.attrs["umbral_manipulacion"] = umbral
    pa = out.apply(lambda r: accion(r, r["en_alerta"], umbral), axis=1)
    out["perfil"] = [x[0] for x in pa]
    out["accion_sugerida"] = [x[1] for x in pa]
    out.loc[~out["en_alerta"], "motivo"] = ""
    return out
