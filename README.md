<div align="center">

# 🚗 Del volante a la cuota

### Saber qué cuota va a fallar **antes** de que falle, y qué debe hacer Cobranzas con cada una

<p>
<img src="https://img.shields.io/badge/HACK%5BCIS%5D%20UNI-2026-0E7C86?style=for-the-badge" alt="HACK[CIS] UNI 2026">
<img src="https://img.shields.io/badge/Track-Fintech%20%C2%B7%20Millennium-F2A541?style=for-the-badge" alt="Track Fintech Millennium">
<img src="https://img.shields.io/badge/Equipo-404%20Sleep%20Not%20Found-14213D?style=for-the-badge" alt="Equipo 404 Sleep Not Found">
</p>

<p>
<img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
<img src="https://img.shields.io/badge/scikit--learn-modelo-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/LightGBM-comparación-02569B" alt="LightGBM">
<img src="https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
<img src="https://img.shields.io/badge/Datos-confidenciales%20(Ley%2029733)-B00020" alt="Datos confidenciales">
</p>

<table>
<tr>
<td align="center"><h2>72 %</h2>de las cuotas que se atrasan<br>caen en nuestro top 20 %<br><sub>Entregable 2 · por cuota</sub></td>
<td align="center"><h2>58,5 %</h2>de los contratos que se atrasan<br>caen en nuestro top 20 %<br><sub>Entregable 1 · por contrato (tope posible: 68 %)</sub></td>
<td align="center"><h2>702 / 702</h2>cuotas de la plantilla oficial<br>reproducidas con nuestra definición<br><sub>Regla nueva del 30/11</sub></td>
</tr>
</table>

<sub>Al azar, el top 20 % capturaría el 20 % de los atrasos.</sub>

</div>

---

## 📌 Índice

- [El reto](#-el-reto)
- [Qué entregamos](#-qué-entregamos)
- [Cómo funciona](#️-cómo-funciona)
- [Resultados](#-resultados)
- [Hallazgos](#-hallazgos)
- [Lista para Cobranzas](#-lista-para-cobranzas)
- [Cambio de regla del 30/11](#-cambio-de-regla-del-3011-y-cómo-ajustamos-la-lógica)
- [Cómo reproducirlo](#-cómo-reproducirlo)
- [Estructura del repositorio](#-estructura-del-repositorio)
- [Reglas del reto que respeta el código](#️-reglas-del-reto-que-respeta-el-código)
- [Limitaciones y siguientes pasos](#-limitaciones-y-siguientes-pasos)
- [Uso responsable de los datos](#-uso-responsable-de-los-datos)

---

## 🎯 El reto

> **¿Cómo podemos usar la telemetría GPS para anticipar qué contratos pasarán a tener 7 o más días de atraso en las próximas dos semanas, y qué debería hacer Cobranzas con cada caso?**

Millennium (Lima Bikes y Lizzo) financia el vehículo con el que el conductor trabaja en taxi por aplicativo, y la cuota se paga con lo que gana manejando. La hipótesis del reto: **la forma de usar el vehículo cambia antes de que se deje de pagar**. Nuestro trabajo era comprobarla o refutarla con datos.

<table>
<tr>
<td align="center"><b>21 %</b><br><sub>de las cuotas del 31/8 al 25/10 terminó con 7+ días de atraso o impaga</sub></td>
<td align="center"><b>147 de 498</b><br><sub>contratos ya estaban en mora al 1/11 (30 %)</sub></td>
<td align="center"><b>1 de cada 6</b><br><sub>cuotas de clientes al día se atrasa 7+ días en las 2 semanas siguientes</sub></td>
</tr>
</table>

---

## 📦 Qué entregamos

| Entregable | Archivo | Cómo se genera |
|---|---|---|
| **1 · Predicción por contrato** (obligatorio) | `outputs/predicciones_contrato.csv` · 492 filas | `notebooks/02_gps_modelo_final.ipynb`, solo con datos hasta el 1/11 |
| **2 · Predicción por cuota** (obligatorio, regla del 30/11) | `outputs/predicciones_cuota.csv` · 702 filas | `notebooks/03_entregable2_cuotas.ipynb` |
| **Motivo y acción por caso** (recomendado) | `outputs/lista_cobranzas.xlsx` y `outputs/lista_cobranzas_cuotas.xlsx` | Notebooks 02 y 03 |
| **Explicación de señales y perfiles** (recomendado) | Este README y las notas de los notebooks | — |
| **Hallazgo** (bonus) | [Sección Hallazgos](#-hallazgos) | Notebooks 02 y 03 |

> Las carpetas `outputs/` y `data/` **no se suben** al repositorio (datos confidenciales). Se regeneran corriendo los notebooks.

---

## ⚙️ Cómo funciona

```mermaid
flowchart LR
    A["📄 Excel de cuotas y pagos<br/>498 contratos"] --> C
    B["🛰️ API de GPS<br/>un reporte cada 5 s"] --> B2["Compresión al vuelo<br/>1 fila por minuto"] --> C
    C["🧮 Señales al corte<br/>pagos + uso del vehículo"] --> D["🤖 Modelo de riesgo<br/>regresión logística"]
    D --> E["📋 Lista semanal<br/>riesgo · motivo · acción"]
    E --> F["📞 Cobranzas<br/>llamada · WhatsApp · fraccionar"]
```

<details>
<summary><b>1. Fotos del pasado para entrenar sin mirar el futuro</b></summary>

Solo hay un corte real (1/11) y unos 500 clientes. Simulamos **6 cortes semanales** (domingos del 6/9 al 11/10). En cada uno usamos **solo lo que se sabía ese día** y miramos qué pasó en las 2 semanas siguientes. El 11/10 es el último corte posible: su ventana (12 al 25/10) más 7 días de atraso termina justo el 1/11. Así pasamos de ~500 a ~3,000 ejemplos de entrenamiento.
</details>

<details>
<summary><b>2. Señales de pago</b> (<code>src/pagos.py</code>)</summary>

Atraso de la última cuota, atraso promedio y máximo, tendencia (últimas 2 cuotas contra las anteriores), % de cuotas pagadas tarde, cuotas abiertas al corte, días de la cuota abierta más antigua, pagos parciales en curso, refinanciadas reconocidas al corte, cuotas adelantadas, días desde el último pago y antigüedad del contrato.

El N° de pagos y el comentario «Fraccionada» se conocen recién al 1/11, así que **no se usan** en cortes simulados (sería fuga del futuro).
</details>

<details>
<summary><b>3. Señales de GPS</b> (<code>src/compactar.py</code>, <code>src/gps.py</code>)</summary>

Cada bloque de la API (~20 MB por semana y vehículo) se resume a **1 fila por minuto** (velocidad, odómetro, señal, alertas) y el JSON se descarta: de ~150 MB a ~1-2 MB por unidad. Las coordenadas **nunca se guardan**.

Con eso calculamos, para la última semana y comparado con las 3 semanas previas del mismo vehículo: km por día, horas en movimiento, % de días trabajados, cobertura de señal, días seguidos sin señal, manejo nocturno, excesos de velocidad, hora de inicio de la jornada y alertas de «Posible Manipulación».
</details>

<details>
<summary><b>4. Validación honesta</b> (<code>src/modelo.py</code>)</summary>

- **Validación temporal con purga:** para probar en el corte T solo se entrena con cortes cuya respuesta ya se conocía el día T (21 días antes).
- **Métrica principal:** Recall@20 %, es decir, de todos los atrasos reales, qué % cae dentro del 20 % de mayor riesgo (la métrica del jurado).
- **Pagos contra pagos + GPS:** se comparan sobre **las mismas filas con GPS**, con validación cruzada agrupada por cliente, **repetida 20 veces** con particiones distintas. El GPS solo se usa si gana en al menos el 70 % de las repeticiones.
</details>

---

## 📈 Resultados

### Modelo de solo pagos, validación temporal

| Corte de prueba | Entregable 2 · por cuota (Recall@20 %) | Entregable 1 · por contrato (Recall@20 %) |
|---|:---:|:---:|
| 27/09 | 50,4 % | 45,4 % |
| 04/10 | **72,9 %** | 53,5 % |
| 11/10 | **72,1 %** | **58,5 %** |

<sub>El corte más antiguo tiene poca historia de pagos para entrenar. En el entregable 1 el máximo posible es 68 %, porque hay más contratos atrasados que cupos en el top 20 %.</sub>

### ¿Suma el GPS? (20 repeticiones sobre las mismas filas con GPS)

| Modelo | Entregable 2 · Recall@20 % | Gana a «solo pagos» | Entregable 1 · Recall@20 % | Gana a «solo pagos» |
|---|:---:|:---:|:---:|:---:|
| **A · Solo pagos** (logística) | **57,7 %** | es la base | **60,1 %** | es la base |
| B · Pagos + GPS (logística) | 55,8 % | 2 de 20 veces | 60,6 % | 11 de 20 veces |
| C · Pagos + GPS (LightGBM) | 53,8 % | 2 de 20 veces | 56,5 % | 2 de 20 veces |

<sub>668 cuotas (94 clientes) y 310 contratos-corte (102 vehículos) con GPS. Estas cifras no se comparan con la tabla anterior: son otra muestra y otra validación.</sub>

> **Conclusión:** con estos datos, **el GPS no mejora la predicción** de forma consistente. El historial de pagos explica casi todo. Por regla, los dos entregables usan el **modelo de solo pagos**.

---

## 💡 Hallazgos

<table>
<tr>
<td width="50%" valign="top">

### 1. Quien se atrasa sigue manejando

Cambio de km por día en la semana previa al corte, contra sus 3 semanas anteriores (mediana, clientes al día al corte):

| Grupo | Casos | Cambio de km/día |
|---|:---:|:---:|
| Se atrasaron 7+ días | 33 | **+6,6 %** |
| Siguieron al día | 144 | +2,4 % |

**La hipótesis del reto no se cumple en nuestra muestra:** el uso del vehículo no cae antes del atraso.

</td>
<td width="50%" valign="top">

### 2. Qué cambiaría en el leasing (bonus)

Si el atraso no viene de trabajar menos, **viene de la caja o de la fecha de pago**. Proponemos probar:

- un cobro alineado con la **liquidación de la app** (Yango), o
- un **débito automático** acordado con el cliente,

en vez de esperar a que la cuota venza para llamar.

</td>
</tr>
<tr>
<td valign="top">

### 3. El GPS sirve para elegir la acción

Aunque no mejore la predicción, distingue casos: **menos trabajo** → problema de ingresos, conviene fraccionar. **Sigue manejando** → olvido o caja, basta un recordatorio.

</td>
<td valign="top">

### 4. Una alerta del rastreador es ruido

La alerta **«Posible Manipulación»** se dispara unas **11 veces al día por vehículo** (mediana). Sin recalibrarla no sirve para Cobranzas, así que solo marcamos el 5 % extremo de cada semana.

</td>
</tr>
</table>

---

## 📋 Lista para Cobranzas

Cada semana, Cobranzas recibe un Excel con las cuotas ordenadas por riesgo, el **motivo en palabras** (las 2 señales que más empujan el riesgo) y una **acción sugerida**. Ejemplo de motivo: *«Se atrasó 7+ días en el 89 % de sus cuotas; llegó a 36 días de atraso»*.

| Perfil | Qué vemos | Acción sugerida | Cuotas en alerta (E2) |
|---|---|---|:---:|
| **Atrasos repetidos** | Muchas cuotas con 7+ días de atraso, o riesgo alto | Llamada preventiva 2 o 3 días antes del vencimiento | 63 |
| **Riesgo por historial** | Atrasos cortos y recientes | WhatsApp 2 días antes del vencimiento | 54 |
| **Menos trabajo, aún al día** | Maneja 25 % menos km o días que sus semanas previas | Llamada para entender ingresos y ofrecer fraccionar | 15 |
| **Alerta de GPS** | Está en el 5 % con más alertas de «posible manipulación» | Revisión humana del equipo GPS; no es sanción | 8 |
| **Sin señal GPS** | El GPS no reporta hace 3 días o más | Contactar para confirmar que el vehículo opera | 1 |

<sub>141 cuotas en alerta = 20 % de 702. Una misma persona puede tener un perfil distinto en cada cuota, porque cada una se decide con el GPS disponible hasta el día antes de su vencimiento.</sub>

> 🛡️ **Ninguna acción es una sanción automática.** Todas son gestiones de cobranza que pasan por revisión humana. Nunca se propone inmovilizar el vehículo.

---

## 🔄 Cambio de regla del 30/11 y cómo ajustamos la lógica

**Sí ajustamos la lógica.** Estos son los cambios:

| Antes | Después (regla del 30/11) | Dónde está |
|---|---|---|
| Predicción por contrato | **Predicción por cuota:** cada una de las 2 cuotas que vencen del 2 al 15/11 | `src/cuotas.py`, notebook 03 |
| Todos los clientes | **Sin contratos en mora al corte:** cuota con fecha esperada hasta el 25/10 sin completar, **incluidas las refinanciadas**. Reproduce exactamente las **702 cuotas / 351 clientes** de la plantilla. Entrenamos con esa misma población | `cuotas.en_mora_regla_millennium` |
| Atraso de 7+ días | **7+ días de atraso o impaga al 30/11** (refinanciada sin pago = impaga) | `cuotas.cuota_atrasada` |
| GPS hasta el 1/11 | **GPS hasta el día antes del vencimiento de cada cuota** (máx. 8/11). En el entrenamiento se simula igual: GPS hasta corte + 7 días. Los pagos siguen solo hasta el 1/11 | `cuotas.filas_cuotas` |

El **Entregable 1** se mantiene con la regla original y se reproduce **solo con datos hasta el 1/11**: las señales de GPS filtran siempre por la fecha de corte.

---

## 🚀 Cómo reproducirlo

### 1. Entorno (Windows / PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # si falla: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
Copy-Item .env.example .env           # pegar el token en MILLENNIUM_API_KEY (nunca subir .env)
```

<sub>En macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate` y `cp .env.example .env`.</sub>

### 2. Datos (no incluidos en el repositorio)

Copiar a `data/` los archivos de «Data del reto»:

- `millennium-cuotas-y-pagos-1nov.xlsx`
- `plantilla_predicciones.csv` (entregable 1)
- `plantilla_predicciones_cuota.csv` (entregable 2)

### 3. GPS

La API exige `from` y `to` en ISO-8601 (sin zona horaria se leen en hora de Lima) y responde lento (unos 4 minutos por semana de un vehículo). Por eso el script baja **solo lo necesario, por prioridad**, comprime al vuelo y **se puede cortar y retomar**.

```powershell
python -m src.descargar_gps --solo 1                                   # prueba con una unidad

# Entregable 2: últimas semanas de los 351 clientes (2–8/11 requiere el token nuevo)
python -m src.descargar_gps --grupo e2 --desde 2026-10-26T00:00:00 --hasta 2026-11-08T23:59:59 --hilos 4

# Muestra fija de vehículos para entrenar
python -m src.descargar_gps --grupo entrenamiento --muestra 100 --desde 2026-09-21T00:00:00 --hasta 2026-10-18T23:59:59 --hilos 4
```

<details>
<summary><b>Opciones del script de descarga</b></summary>

| Opción | Qué hace |
|---|---|
| `--grupo e2 \| e1 \| entrenamiento \| todas` | Qué vehículos bajar |
| `--muestra N` | Tamaño de la muestra de entrenamiento (fija y reproducible) |
| `--desde`, `--hasta` | Rango de fechas (ISO-8601, hora de Lima) |
| `--dias-por-bloque N` | Tamaño de cada consulta (7 por defecto; bajar si el servidor corta) |
| `--hilos N` | Conexiones a la vez (el límite de la API es compartido: no subir mucho) |
| `--parte K --de N` | Repartir la descarga entre N laptops |

Si un bloque falla, queda anotado en `data/gps_compacto/_errores.json`. Al volver a correr el comando, solo se pide lo que falta.
</details>

### 4. Notebooks

```powershell
jupyter lab
```

Correr en orden, con *Kernel → Restart Kernel and Run All Cells*:

1. `01_baseline_pagos.ipynb`: modelo de solo pagos (punto de comparación).
2. `03_entregable2_cuotas.ipynb` → `outputs/predicciones_cuota.csv`.
3. `02_gps_modelo_final.ipynb` → `outputs/predicciones_contrato.csv`.

> Si se descarga más GPS, borrar `data/gps_diario.pkl` (caché) antes de volver a correr.

---

## 🗂️ Estructura del repositorio

```text
src/
├── config.py          # fechas, rutas y REGLAS DE NEGOCIO (umbral, horizonte, top %) en un solo lugar
├── pagos.py           # Excel -> etiqueta y señales de pago, con corte temporal estricto
├── cuotas.py          # entregable 2: población sin mora, etiqueta por cuota, GPS hasta el vencimiento
├── descargar_gps.py   # descarga por prioridad, en paralelo, reanudable y con compresión al vuelo
├── compactar.py       # bloque crudo de la API (~20 MB) -> 1 fila por minuto, sin coordenadas
├── gps.py             # minutos -> días -> señales (esfuerzo, deriva, cobertura, alertas)
├── modelo.py          # modelos, Recall@20 %, validación temporal con purga y CV repetida
└── cobranzas.py       # perfil, motivo en palabras y acción sugerida
notebooks/
├── 01_baseline_pagos.ipynb
├── 02_gps_modelo_final.ipynb      # entregable 1
└── 03_entregable2_cuotas.ipynb    # entregable 2
data/      # NO se sube: Excel, plantillas y GPS comprimido
outputs/   # NO se sube: CSV de predicciones y listas de cobranzas
```

Un cambio de regla de negocio se hace en un solo lugar: `src/config.py` (umbral de atraso, horizonte, % de alerta, fechas, umbral de alertas del GPS).

---

## ⚖️ Reglas del reto que respeta el código

| Regla | Cómo se cumple |
|---|---|
| **Corte temporal** | Toda señal se calcula con datos anteriores al corte o al vencimiento. `pagos.etiqueta` rechaza cortes cuya ventana no se puede observar completa |
| **Sin señal no es inactividad** | Un día sin reportes queda como vacío (NaN), nunca como 0 km. Un día **no descargado** tampoco cuenta como «sin señal» |
| **«Ignition» no es confiable** | El movimiento se mide con la velocidad |
| **Kilómetros** | Avance del odómetro («Odómetro Total»), con tope de saltos imposibles; nunca `totaldistance` |
| **Reportes duplicados** | Se eliminan al comprimir |
| **Refinanciadas** | En el entregable 1 no cuentan como impagas. En el 2 se sigue la definición del anuncio |
| **Perfil del vehículo y su contrato** | No se usan coordenadas ni rutinas. Los motivos hablan del contrato y del vehículo |
| **Sin sanciones automáticas** | Todas las acciones son gestiones de cobranza con revisión humana |

---

## 🧭 Limitaciones y siguientes pasos

- **Pocos vehículos con GPS para entrenar** (~100) por la lentitud de la API. Con más datos, el aporte del GPS podría cambiar.
- **Solo 2 meses de historia:** no alcanza para ver estacionalidad.
- **El 31/8 y el 1/11 no tienen GPS** (el token los excluye). El código los trata como días no descargados.
- **Propuesta:** un **piloto de 4 semanas** con la lista semanal en Cobranzas, para medir cuántos atrasos de 7+ días se evitan frente a la línea base.

---

## 🔒 Uso responsable de los datos

- Los datos son **confidenciales** y describen a personas reales (Ley N.° 29733), aunque estén anonimizados.
- `data/`, `outputs/`, `.env` y cualquier `.zip` están en `.gitignore`. **Nunca** se suben al repositorio.
- Antes de cada commit hay que **limpiar las salidas de los notebooks** (muestran códigos de clientes):
  ```powershell
  jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
  ```
- No se intenta identificar clientes ni reconstruir domicilios o rutinas.
- Al cierre del evento, el equipo **elimina todas sus copias** de los datos.

---

<div align="center">

**404 Sleep Not Found** · HACK[CIS] UNI 2026 · Track Fintech powered by Millennium

<sub>Hecho con datos, café y muy pocas horas de sueño ☕</sub>

</div>