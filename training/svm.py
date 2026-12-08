# -*- coding: utf-8 -*-
"""
============================================================================
 SVR para predecir un ÍNDICE NUMÉRICO DE CALIDAD DEL AIRE por hora
 Dataset: Time Series Air Quality Data of India (CSV horario)
============================================================================
 
Qué hace este script, paso a paso:
  1. Carga y limpia el CSV (faltantes "", "None", "NA", valores físicamente imposibles).
  2. Crea la variable objetivo y = índice de contaminación (fórmula documentada abajo).
  3. Construye las características X (meteorología + tiempo), SIN los contaminantes
     que forman y (evita fuga de información).
  4. Divide CRONOLÓGICAMENTE: train (pasado) -> validación -> prueba (futuro).
  5. Compara modelos base (Dummy, Lineal, KNN) y varias configuraciones de SVR
     en validación; elige la mejor por MAE y la evalúa UNA sola vez en prueba.
  6. predecir_lapso_horario(): predice el índice para cada hora de una ventana.
  6. CASO 2: el usuario puede dar el PM2.5 y PM10 que leyó en el momento de la
     consulta; el modelo los usa (junto con cuántas horas faltan) para predecir.
  7. En CADA paso se imprime un reporte (dimensiones, describe, faltantes,
     filas idénticas, atípicos, métricas...) y TODO se guarda en un .txt.
"""
 
import argparse
import time
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
 
from sklearn.pipeline import Pipeline
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
 
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
 
# Rutas calculadas desde la ubicación de ESTE archivo (no desde la terminal)
CARPETA_MODELO = Path(__file__).resolve().parent         # .../model
RAIZ_PROYECTO = CARPETA_MODELO.parent                     # .../Sistema-de-medicion-de-calidad-de-Aire
CSV_POR_DEFECTO = RAIZ_PROYECTO / "Historical Data" / "AP001.csv"
CARPETA_SALIDAS = CARPETA_MODELO / "salidas"              # reportes y predicciones
RUTA_MODELO = CARPETA_MODELO / "modelo_svr_calidad_aire.joblib"
 
 
# ===========================================================================
# 0. CONFIGURACIÓN GENERAL
# ===========================================================================
 
# Valores que en el CSV significan "dato faltante"
VALORES_FALTANTES = ["", " ", "None", "none", "NA", "N/A", "NaN", "nan", "null", "-", "--"]
 
# --- Fórmula del índice (variable objetivo y) -----------------------------
# Para cada contaminante calculamos un SUB-ÍNDICE = concentración / límite de referencia.
# Límites de referencia: estándares nacionales de India (NAAQS) aproximados.
#   - Un sub-índice de 1.0 significa "justo en el límite".
# Luego combinamos los sub-índices con un PROMEDIO PONDERADO usando solo los
# contaminantes disponibles en esa hora, y multiplicamos por 100:
#
#   y = 100 * Σ (w_i * C_i / L_i) / Σ w_i      (i = contaminantes NO faltantes)
#
#   y ≈ 100  -> en promedio, los contaminantes están en su límite.
#   y > 100  -> peor calidad del aire;  y < 100 -> mejor.
CONTAMINANTES_INDICE = {
    #  columna            (límite L_i, peso w_i)
    "PM2.5 (ug/m3)": (60.0, 0.30),
    "PM10 (ug/m3)":  (100.0, 0.25),
    "NO2 (ug/m3)":   (80.0, 0.15),
    "Ozone (ug/m3)": (100.0, 0.15),
    "CO (mg/m3)":    (2.0, 0.15),
}
# Regla de "base suficiente": para calcular y exigimos al menos 1 partícula
# (PM2.5 o PM10) y al menos 3 contaminantes en total. Si no, la fila se descarta.
MIN_CONTAMINANTES = 3
PARTICULAS = ["PM2.5 (ug/m3)", "PM10 (ug/m3)"]
 
# Columnas que JAMÁS deben entrar en X:
#  - las que forman y (fuga directa)
#  - NO y NOx: NOx contiene al NO2 (fuga indirecta)
COLUMNAS_PROHIBIDAS_EN_X = list(CONTAMINANTES_INDICE) + ["NO (ug/m3)", "NOx (ppb)"]
 
# Variables meteorológicas / de dispersión usadas como X (si existen en el CSV)
METEOROLOGICAS = [
    "Temp (degree C)", "RH (%)", "WS (m/s)", "WD (deg)", "SR (W/mt2)",
    "BP (mmHg)", "RF (mm)", "AT (degree C)", "VWS (m/s)",
]
 
# Contaminantes "complementarios" (no forman y). Desactivados por defecto porque
# en inferencia (una hora futura) normalmente NO los conoces todavía.
COMPLEMENTARIOS = ["SO2 (ug/m3)", "NH3 (ug/m3)", "Benzene (ug/m3)",
                   "Toluene (ug/m3)", "Xylene (ug/m3)"]
 
# --- CASO 2: contaminación medida en el momento de la CONSULTA --------------
# El usuario lee el PM2.5 y PM10 actuales (app pública o sensor) a cierta hora
# y pide predicciones para horas posteriores. Para entrenar, a cada hora
# objetivo t se le asigna un horizonte aleatorio k (1..HORIZONTE_MAX) y recibe
# como entrada el PM2.5 y PM10 MEDIDOS EN t - k, más el propio k.
# No hay fuga: solo se usa información de horas ANTERIORES a la predicha.
COLUMNAS_CONSULTA = {"pm25_consulta": "PM2.5 (ug/m3)", "pm10_consulta": "PM10 (ug/m3)"}
HORIZONTE_MAX = 24   # máximo de horas entre la lectura y la hora predicha
SEMILLA = 42         # para que el horizonte aleatorio sea reproducible
TRAMOS_HORIZONTE = ([0, 3, 6, 12, HORIZONTE_MAX], ["1-3 h", "4-6 h", "7-12 h", "13-24 h"])
 
# Variables temporales que construimos a partir de "From Date"
TEMPORALES = ["mes", "hora_objetivo", "dia_semana",
              "hora_sin", "hora_cos", "mes_sin", "mes_cos"]
 
# Rangos físicamente posibles (fuera de esto = error de sensor -> NaN)
RANGOS_FISICOS = {
    "RH (%)": (0, 100), "WD (deg)": (0, 360),
    "Temp (degree C)": (-10, 50), "AT (degree C)": (-10, 50),
    "WS (m/s)": (0, 15), "VWS (m/s)": (-5, 5),
}
 
 
# ===========================================================================
# 1. REPORTE: imprime en consola y acumula todo para guardarlo en .txt
# ===========================================================================
 
class Reporte:
    """Junta todos los mensajes del proceso y al final los guarda en un archivo."""
 
    def __init__(self, ruta_salida="reporte_calidad_aire_svr.txt"):
        self.ruta_salida = ruta_salida
        self.lineas = []
        self.inicio = time.time()
 
    def escribir(self, texto=""):
        texto = str(texto)
        print(texto)
        self.lineas.append(texto)
 
    def titulo(self, texto):
        self.escribir("\n" + "=" * 78)
        self.escribir(f" {texto}")
        self.escribir("=" * 78)
 
    def subtitulo(self, texto):
        self.escribir(f"\n--- {texto} ---")
 
    def tabla(self, df, decimales=3):
        """Escribe un DataFrame/Series completo como texto."""
        if isinstance(df, pd.Series):
            df = df.to_frame()
        df = df.copy()
        num = df.select_dtypes(include="number").columns
        df[num] = df[num].round(decimales)   # solo redondea columnas numéricas
        self.escribir(df.to_string())
 
    def diagnostico_df(self, df, nombre, mostrar_describe=True):
        """Reporte estándar de un DataFrame: lo que pediste en cada paso."""
        self.subtitulo(f"Diagnóstico de '{nombre}'")
        self.escribir(f"Dimensiones (filas, columnas): {df.shape}")
        self.escribir(f"Memoria aprox.: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
 
        self.escribir("\nTipos de dato por columna:")
        self.tabla(df.dtypes.astype(str).rename("dtype"))
 
        n_dup = int(df.duplicated().sum())
        self.escribir(f"\nFilas idénticas (duplicadas completas): {n_dup}")
 
        faltantes = df.isna().sum()
        tabla_falt = pd.DataFrame({
            "faltantes": faltantes,
            "% faltantes": (faltantes / max(len(df), 1) * 100).round(2),
            "valores_unicos": df.nunique(dropna=True),
        })
        self.escribir("\nFaltantes y valores únicos por columna:")
        self.tabla(tabla_falt, 2)
        self.escribir(f"Total de celdas faltantes: {int(faltantes.sum())}")
 
        if mostrar_describe:
            # describe(include="all") da: count, unique, top, freq,
            # mean, std, min, 25%, 50%, 75%, max
            self.escribir("\nEstadística descriptiva (describe include='all'):")
            desc = df.describe(include="all").T
            self.escribir(desc.to_string())
 
    def guardar(self):
        duracion = time.time() - self.inicio
        self.escribir(f"\nTiempo total de ejecución: {duracion:.1f} s")
        with open(self.ruta_salida, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lineas))
        print(f"\n>>> Reporte completo guardado en: {self.ruta_salida}")
 
 
# ===========================================================================
# 2. CARGA Y LIMPIEZA
# ===========================================================================
 
def cargar_y_limpiar_datos(ruta_csv, rep, anio_minimo=None):
    """
    Lee el CSV, convierte faltantes a NaN, parsea fechas, ordena cronológicamente
    y corrige SOLO valores físicamente imposibles (no borra atípicos "raros").
    """
    rep.titulo("PASO 1. CARGA Y LIMPIEZA DE DATOS")
    df = pd.read_csv(ruta_csv, na_values=VALORES_FALTANTES, keep_default_na=True,
                     low_memory=False)
    df.columns = [c.strip() for c in df.columns]  # quita espacios sobrantes
    rep.escribir(f"Archivo: {ruta_csv}")
    rep.diagnostico_df(df, "CSV crudo")
 
    # --- Fechas -----------------------------------------------------------
    if "From Date" not in df.columns:
        raise ValueError("El CSV no tiene la columna 'From Date'.")
    fechas = pd.to_datetime(df["From Date"], errors="coerce")
    if fechas.isna().mean() > 0.5:          # quizá el formato es día-mes-año
        fechas = pd.to_datetime(df["From Date"], errors="coerce", dayfirst=True)
    df["fecha"] = fechas
    n_sin_fecha = int(df["fecha"].isna().sum())
    df = df.dropna(subset=["fecha"])
    rep.escribir(f"\nFilas sin fecha válida eliminadas: {n_sin_fecha}")
 
    # --- Columnas numéricas: forzar a número (texto raro -> NaN) -------------
    columnas_numericas = [c for c in df.columns if c not in ("From Date", "To Date", "fecha")]
    for c in columnas_numericas:
        df[c] = pd.to_numeric(df[c], errors="coerce")
 
    # --- Valores físicamente imposibles -> NaN (criterio explícito) ----------
    rep.subtitulo("Valores físicamente imposibles convertidos a NaN")
    correcciones = {}
    for c in columnas_numericas:
        negativos = df[c] < 0
        # Concentraciones, lluvia, viento, radiación no pueden ser negativos.
        # (Temp y AT sí pueden ser negativas; VWS = viento vertical, también.)
        if c not in ("Temp (degree C)", "AT (degree C)", "VWS (m/s)") and negativos.any():
            correcciones[f"{c} (<0)"] = int(negativos.sum())
            df.loc[negativos, c] = np.nan
    for c, (lo, hi) in RANGOS_FISICOS.items():
        if c in df.columns:
            fuera = (df[c] < lo) | (df[c] > hi)
            if fuera.any():
                correcciones[f"{c} (fuera de [{lo},{hi}])"] = int(fuera.sum())
                df.loc[fuera, c] = np.nan
    if correcciones:
        rep.tabla(pd.Series(correcciones, name="celdas_corregidas"))
    else:
        rep.escribir("Ninguno encontrado.")
 
    # --- Duplicados por marca de tiempo -------------------------------------
    n_dup_fecha = int(df.duplicated(subset=["fecha"]).sum())
    rep.escribir(f"\nMarcas de tiempo repetidas: {n_dup_fecha} "
                 "(se conserva la primera: una medición por hora)")
    df = df.drop_duplicates(subset=["fecha"], keep="first")
 
    # --- Orden cronológico (CLAVE para no mezclar pasado y futuro) ----------
    df = df.sort_values("fecha").reset_index(drop=True)
    rep.escribir(f"Rango temporal: {df['fecha'].min()}  ->  {df['fecha'].max()}")
    rep.subtitulo("Registros por año")
    rep.tabla(df["fecha"].dt.year.value_counts().sort_index().rename("filas"))
 
    # --- Mitigación de sesgo temporal opcional: usar solo años recientes ----
    if anio_minimo is not None:
        antes = len(df)
        df = df[df["fecha"].dt.year >= anio_minimo].reset_index(drop=True)
        rep.escribir(f"\nFiltro anio_minimo={anio_minimo}: {antes} -> {len(df)} filas")
 
    rep.diagnostico_df(df, "datos limpios")
    return df
 
 
def diagnostico_atipicos(df, columnas, rep):
    """
    Inspección EXPLORATORIA de atípicos con IQR y z-score.
    No elimina nada: SVR con epsilon y la mediana del imputador ya son
    razonablemente robustos, y un pico de contaminación puede ser real.
    """
    rep.subtitulo("Inspección de atípicos (solo diagnóstico, no se elimina nada)")
    filas = []
    for c in columnas:
        if c not in df.columns:
            continue
        s = df[c].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        z = (s - s.mean()) / (s.std() if s.std() > 0 else 1)
        filas.append({
            "columna": c,
            "lim_inf_IQR": lim_inf, "lim_sup_IQR": lim_sup,
            "atipicos_IQR": int(((s < lim_inf) | (s > lim_sup)).sum()),
            "%_IQR": round(((s < lim_inf) | (s > lim_sup)).mean() * 100, 2),
            "atipicos_|z|>3": int((z.abs() > 3).sum()),
            "asimetria": s.skew(),
        })
    rep.tabla(pd.DataFrame(filas).set_index("columna"), 2)
 
 
# ===========================================================================
# 3. VARIABLE OBJETIVO
# ===========================================================================
 
def agregar_features_consulta(df, rep, horizonte_max=HORIZONTE_MAX, semilla=SEMILLA):
    """
    CASO 2. Para cada hora t crea:
      horas_adelante = k, aleatorio entre 1 y horizonte_max (semilla fija)
      pm25_consulta / pm10_consulta = PM medido en la hora t - k
    Se calcula ANTES de descartar filas sin y, para aprovechar todas las
    mediciones disponibles como "lecturas de consulta".
    Un k aleatorio por fila (en vez de todos los k) mantiene el tamaño del
    dataset: con todos los k serían 24 veces más filas, imposible para un SVR.
    """
    rep.titulo("PASO 1.5. CONTAMINACIÓN EN EL MOMENTO DE LA CONSULTA (CASO 2)")
    df = df.copy()
    rng = np.random.default_rng(semilla)
    df["horas_adelante"] = rng.integers(1, horizonte_max + 1, size=len(df))
    fecha_lectura = df["fecha"] - pd.to_timedelta(df["horas_adelante"], unit="h")
    for nueva, original in COLUMNAS_CONSULTA.items():
        if original not in df.columns:
            df[nueva] = np.nan
            rep.escribir(f"AVISO: no existe '{original}'; '{nueva}' queda vacía.")
            continue
        serie = df.set_index("fecha")[original]
        # reindex busca el valor de la hora exacta de la lectura (NaN si no existe)
        df[nueva] = serie.reindex(fecha_lectura).to_numpy()
 
    # Verificación anti-fuga: la lectura SIEMPRE es anterior a la hora predicha
    assert (fecha_lectura < df["fecha"]).all(), "¡FUGA! Hay lecturas no anteriores a la hora objetivo"
    rep.escribir(f"Horizonte k aleatorio entre 1 y {horizonte_max} h (semilla {semilla}).")
    rep.escribir("Verificación anti-fuga: OK (toda lectura es al menos 1 h anterior a la hora predicha)")
    rep.subtitulo("Faltantes en las lecturas de consulta")
    rep.tabla(df[list(COLUMNAS_CONSULTA)].isna().mean().mul(100).round(2).rename("% faltantes"))
    rep.subtitulo("Distribución del horizonte k (horas entre lectura y predicción)")
    rep.tabla(df["horas_adelante"].describe())
    return df
 
 
def crear_variable_objetivo(df, rep):
    """Calcula y = índice de contaminación y descarta filas sin base suficiente."""
    rep.titulo("PASO 2. CREACIÓN DE LA VARIABLE OBJETIVO (índice de calidad del aire)")
    rep.escribir("Fórmula: y = 100 * Σ(w_i * C_i / L_i) / Σ w_i  (solo contaminantes presentes)")
    rep.tabla(pd.DataFrame(CONTAMINANTES_INDICE, index=["limite_L", "peso_w"]).T)
 
    presentes = [c for c in CONTAMINANTES_INDICE if c in df.columns]
    faltan = [c for c in CONTAMINANTES_INDICE if c not in df.columns]
    if faltan:
        rep.escribir(f"AVISO: columnas no encontradas (se ignoran en la fórmula): {faltan}")
    if not presentes:
        raise ValueError("No hay ninguna columna de contaminantes para construir y.")
 
    numerador = pd.Series(0.0, index=df.index)
    suma_pesos = pd.Series(0.0, index=df.index)
    for c in presentes:
        limite, peso = CONTAMINANTES_INDICE[c]
        disponible = df[c].notna()
        numerador[disponible] += peso * df.loc[disponible, c] / limite
        suma_pesos[disponible] += peso
 
    n_contaminantes = df[presentes].notna().sum(axis=1)
    hay_particula = df[[c for c in PARTICULAS if c in df.columns]].notna().any(axis=1)
    base_suficiente = (n_contaminantes >= MIN_CONTAMINANTES) & hay_particula
 
    df = df.copy()
    df["indice_calidad_aire"] = np.where(base_suficiente, 100 * numerador / suma_pesos.replace(0, np.nan), np.nan)
    antes = len(df)
    df = df.dropna(subset=["indice_calidad_aire"]).reset_index(drop=True)
 
    rep.escribir(f"\nFilas sin base suficiente para y (descartadas): {antes - len(df)} de {antes}")
    rep.escribir(f"Filas con y válida: {len(df)}")
    rep.subtitulo("Contaminantes disponibles por fila (en filas con y válida)")
    rep.tabla(n_contaminantes[base_suficiente].value_counts().sort_index().rename("filas"))
    rep.subtitulo("Estadística de y")
    rep.tabla(df["indice_calidad_aire"].describe(percentiles=[.05, .25, .5, .75, .95]))
    rep.escribir(f"Asimetría de y: {df['indice_calidad_aire'].skew():.3f}")
    diagnostico_atipicos(df, ["indice_calidad_aire"] + presentes, rep)
 
    rep.subtitulo("Media de y por año (para ver si cambia con el tiempo = sesgo temporal)")
    rep.tabla(df.groupby(df["fecha"].dt.year)["indice_calidad_aire"].agg(["count", "mean", "median", "std"]), 2)
    return df
 
 
# ===========================================================================
# 4. CARACTERÍSTICAS (X)
# ===========================================================================
 
def agregar_features_temporales(df, columna_fecha="fecha"):
    """Crea mes, dia, hora_objetivo, día de la semana y codificación cíclica.
    Se usa IGUAL en entrenamiento y en inferencia (misma lógica = sin errores)."""
    df = df.copy()
    f = df[columna_fecha]
    df["mes"] = f.dt.month
    df["dia"] = f.dt.day
    df["hora_objetivo"] = f.dt.hour
    df["dia_semana"] = f.dt.dayofweek  # 0 = lunes
    # Codificación cíclica: para el modelo las 23 h y las 0 h quedan "cerca"
    df["hora_sin"] = np.sin(2 * np.pi * df["hora_objetivo"] / 24)
    df["hora_cos"] = np.cos(2 * np.pi * df["hora_objetivo"] / 24)
    df["mes_sin"] = np.sin(2 * np.pi * (df["mes"] - 1) / 12)
    df["mes_cos"] = np.cos(2 * np.pi * (df["mes"] - 1) / 12)
    return df
 
 
def construir_features(df, rep, usar_complementarios=False, usar_consulta=True):
    """Define X e y. Verifica explícitamente que no haya fuga de información."""
    rep.titulo("PASO 3. CONSTRUCCIÓN DE CARACTERÍSTICAS (X)")
    df = agregar_features_temporales(df)
 
    meteo = [c for c in METEOROLOGICAS if c in df.columns]
    # Descartamos columnas meteorológicas casi vacías (>90% faltantes): no aportan.
    meteo_utiles = [c for c in meteo if df[c].isna().mean() <= 0.90]
    descartadas = sorted(set(meteo) - set(meteo_utiles))
    if descartadas:
        rep.escribir(f"Meteorológicas descartadas por tener >90% faltantes: {descartadas}")
 
    columnas_x = TEMPORALES + meteo_utiles
    if usar_consulta:
        columnas_x += list(COLUMNAS_CONSULTA) + ["horas_adelante"]
    if usar_complementarios:
        columnas_x += [c for c in COMPLEMENTARIOS if c in df.columns]
 
    # --- Verificación anti-fuga ------------------------------------------------
    fuga = set(columnas_x) & set(COLUMNAS_PROHIBIDAS_EN_X + ["indice_calidad_aire"])
    assert not fuga, f"¡FUGA DE INFORMACIÓN! Columnas prohibidas en X: {fuga}"
    rep.escribir("Verificación anti-fuga: OK (ningún contaminante del MISMO instante, ni NO/NOx, en X;")
    rep.escribir("las lecturas de consulta son de horas anteriores, verificado en el paso 1.5)")
 
    rep.escribir(f"\nColumnas de X ({len(columnas_x)}): {columnas_x}")
    rep.escribir(f"Columnas EXCLUIDAS por fuga: {COLUMNAS_PROHIBIDAS_EN_X}")
    rep.escribir("Objetivo y: indice_calidad_aire")
 
    X = df[columnas_x]
    y = df["indice_calidad_aire"]
    fechas = df["fecha"]
    rep.diagnostico_df(X, "X (características)")
    diagnostico_atipicos(df, meteo_utiles, rep)
 
    rep.subtitulo("Correlación de cada variable de X con y (solo exploratorio)")
    variables = X.loc[:, X.std(numeric_only=True) > 0]   # columnas constantes no tienen correlación
    rep.tabla(variables.corrwith(y).sort_values(key=np.abs, ascending=False).rename("corr_con_y"))
 
    if usar_consulta:
        rep.subtitulo("Correlación PM2.5 de la consulta vs y, según horas de anticipación")
        tramos = pd.cut(df["horas_adelante"], *TRAMOS_HORIZONTE[:1], labels=TRAMOS_HORIZONTE[1])
        corr = df.groupby(tramos, observed=True).apply(
            lambda g: g["pm25_consulta"].corr(g["indice_calidad_aire"]))
        rep.tabla(corr.rename("corr"))
        rep.escribir("(Mientras más cerca está la lectura de la hora predicha, más informa.)")
    return X, y, fechas, meteo_utiles
 
 
# ===========================================================================
# 5. DIVISIÓN CRONOLÓGICA
# ===========================================================================
 
def dividir_cronologicamente(X, y, fechas, rep, prop_train=0.70, prop_val=0.15):
    """
    Divide en bloques de tiempo SIN barajar:
        [ ---- train (pasado) ---- | -- validación -- | -- prueba (futuro) -- ]
    Así el modelo nunca "ve el futuro" durante el entrenamiento.
    """
    rep.titulo("PASO 4. DIVISIÓN CRONOLÓGICA train / validación / prueba")
    n = len(X)
    i_train = int(n * prop_train)
    i_val = int(n * (prop_train + prop_val))
 
    partes = {
        "train": (X.iloc[:i_train], y.iloc[:i_train], fechas.iloc[:i_train]),
        "val":   (X.iloc[i_train:i_val], y.iloc[i_train:i_val], fechas.iloc[i_train:i_val]),
        "test":  (X.iloc[i_val:], y.iloc[i_val:], fechas.iloc[i_val:]),
    }
    filas = []
    for nombre, (Xp, yp, fp) in partes.items():
        filas.append({"conjunto": nombre, "filas": len(Xp), "%": round(len(Xp) / n * 100, 1),
                      "desde": fp.min(), "hasta": fp.max(),
                      "y_media": yp.mean(), "y_std": yp.std(),
                      "faltantes_en_X": int(Xp.isna().sum().sum())})
    rep.tabla(pd.DataFrame(filas).set_index("conjunto"), 2)
 
    # Comprobación: ninguna fecha de train es posterior a una de val/test
    assert partes["train"][2].max() <= partes["val"][2].min() <= partes["test"][2].min()
    rep.escribir("Verificación cronológica: OK (train < validación < prueba)")
    rep.escribir("Si la media de y cambia mucho entre bloques, hay sesgo temporal: "
                 "por eso el SVR entrena con una muestra de TODOS los años del bloque.")
    return partes
 
 
# ===========================================================================
# 6. ENTRENAMIENTO Y EVALUACIÓN
# ===========================================================================
 
def mape_seguro(y_real, y_pred, piso=1.0):
    """MAPE (%) evitando dividir entre 0: el denominador nunca es menor que 'piso'."""
    y_real, y_pred = np.asarray(y_real, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_real - y_pred) / np.maximum(np.abs(y_real), piso)) * 100)
 
 
def calcular_metricas(y_real, y_pred):
    mse = mean_squared_error(y_real, y_pred)
    return {"MAE": mean_absolute_error(y_real, y_pred), "MSE": mse, "RMSE": np.sqrt(mse),
            "MAPE_%": mape_seguro(y_real, y_pred), "R2": r2_score(y_real, y_pred)}
 
 
def construir_pipeline(modelo):
    """Imputación (mediana) + escalado + modelo. Todo se AJUSTA solo con .fit(train)."""
    return Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),
        ("modelo", modelo),
    ])
 
 
def recortar_reciente(Xp, yp, max_filas):
    """SVR es lento con muchas filas: tomamos una MUESTRA ALEATORIA de todo el
    bloque. No hay fuga: todo el bloque de train es anterior a validación."""
    if max_filas is None or len(Xp) <= max_filas:
        return Xp, yp
    idx = Xp.sample(n=max_filas, random_state=42).index
    return Xp.loc[idx], yp.loc[idx]
 
 
def entrenar_y_evaluar_svr(partes, rep, max_filas_svr=15000):
    rep.titulo("PASO 5. ENTRENAMIENTO Y EVALUACIÓN (modelos base + SVR)")
    X_tr, y_tr, _ = partes["train"]
    X_va, y_va, _ = partes["val"]
    X_te, y_te, _ = partes["test"]
 
    X_tr_svr, y_tr_svr = recortar_reciente(X_tr, y_tr, max_filas_svr)
    rep.escribir(f"Filas de entrenamiento: {len(X_tr)} | usadas por SVR/KNN: {len(X_tr_svr)}"
                 f"{' (todas)' if len(X_tr_svr) == len(X_tr) else ' (muestra aleatoria)'}")
 
    # epsilon de SVR depende de la escala de y: lo expresamos como fracción de su std
    std_y = y_tr.std()
    candidatos = {
        "B0 Dummy(media)":       (DummyRegressor(strategy="mean"), False),
        "B1 LinearRegression":   (LinearRegression(), False),
        "B2 KNN(k=15,distance)": (KNeighborsRegressor(n_neighbors=15, weights="distance"), True),
        "S1 SVR C=0.3":           (SVR(kernel="rbf", cache_size=1000, C=0.3, gamma="scale", epsilon=0.1 * std_y), True),
        "S2 SVR C=1":             (SVR(kernel="rbf", cache_size=1000, C=1, gamma="scale", epsilon=0.1 * std_y), True),
        "S3 SVR C=1 g=0.02":      (SVR(kernel="rbf", cache_size=1000, C=1, gamma=0.02, epsilon=0.1 * std_y), True),
        "S4 SVR C=3 g=0.02":      (SVR(kernel="rbf", cache_size=1000, C=3, gamma=0.02, epsilon=0.1 * std_y), True),
        "S5 SVR C=1 g=0.02 e=.3": (SVR(kernel="rbf", cache_size=1000, C=1, gamma=0.02, epsilon=0.3 * std_y), True),
    }
    rep.escribir(f"std(y) en train = {std_y:.3f}  ->  epsilon base = {0.1 * std_y:.3f}")
 
    filas = []
    for nombre, (modelo, recortar) in candidatos.items():
        Xa, ya = (X_tr_svr, y_tr_svr) if recortar else (X_tr, y_tr)
        t0 = time.time()
        print(f"  -> entrenando {nombre} con {len(Xa)} filas...", flush=True)
        pipe = construir_pipeline(modelo).fit(Xa, ya)
        m_tr = calcular_metricas(ya, pipe.predict(Xa))
        m_va = calcular_metricas(y_va, pipe.predict(X_va))
        filas.append({"modelo": nombre,
                      "MAE_train": m_tr["MAE"], "R2_train": m_tr["R2"],
                      **{f"{k}_val": v for k, v in m_va.items()},
                      "seg": round(time.time() - t0, 1)})
        rep.escribir(f"  {nombre:<24} MAE_val={m_va['MAE']:.3f}  R2_val={m_va['R2']:.3f}  "
                     f"({time.time() - t0:.1f}s)")
 
    tabla = pd.DataFrame(filas).set_index("modelo")
    rep.subtitulo("Comparación en VALIDACIÓN (prueba aún sin tocar)")
    rep.tabla(tabla)
 
    # --- Selección: mejor SVR por MAE de validación ---------------------------
    solo_svr = tabla[tabla.index.str.startswith("S")]
    mejor = solo_svr["MAE_val"].idxmin()
    rep.escribir(f"\nSVR seleccionado (menor MAE en validación): {mejor}")
    mejor_base = tabla[tabla.index.str.startswith("B")]["MAE_val"].idxmin()
    rep.escribir(f"Mejor modelo base: {mejor_base}")
 
    # --- Diagnóstico sub/sobreajuste ---------------------------------------
    rep.subtitulo("Diagnóstico de ajuste (train vs validación)")
    for nombre in [mejor, mejor_base]:
        r = tabla.loc[nombre]
        brecha = r["R2_train"] - r["R2_val"]
        if r["R2_train"] < 0.3 and r["R2_val"] < 0.3:
            diag = "posible SUBAJUSTE (bajo en ambos)"
        elif brecha > 0.15:
            diag = "posible SOBREAJUSTE (mucho mejor en train)"
        else:
            diag = "ajuste razonable"
        rep.escribir(f"  {nombre}: R2_train={r['R2_train']:.3f}  R2_val={r['R2_val']:.3f}  "
                     f"brecha={brecha:.3f} -> {diag}")
 
    # --- Reentrenar con train+val y evaluar UNA vez en prueba
    rep.subtitulo("Evaluación FINAL en PRUEBA (una sola vez)")
    X_trva = pd.concat([X_tr, X_va])
    y_trva = pd.concat([y_tr, y_va])
    resultados_test = {}
    modelos_finales = {}
    for nombre in [mejor, mejor_base, "B0 Dummy(media)"]:
        modelo, recortar = candidatos[nombre]
        Xa, ya = recortar_reciente(X_trva, y_trva, max_filas_svr) if recortar else (X_trva, y_trva)
        print(f"  -> reentrenando {nombre} con {len(Xa)} filas (train+val)...", flush=True)
        pipe = construir_pipeline(modelo).fit(Xa, ya)
        modelos_finales[nombre] = pipe
        resultados_test[nombre] = {**{f"{k}_train": v for k, v in calcular_metricas(ya, pipe.predict(Xa)).items()
                                      if k in ("MAE", "R2")},
                                   **calcular_metricas(y_te, pipe.predict(X_te))}
    tabla_test = pd.DataFrame(resultados_test).T
    rep.tabla(tabla_test)
    mejora = 1 - tabla_test.loc[mejor, "MAE"] / tabla_test.loc["B0 Dummy(media)", "MAE"]
    rep.escribir(f"\nEl SVR reduce el MAE en {mejora * 100:.1f}% respecto a predecir siempre la media.")
 
    # Errores por hora del día en prueba (útil para saber en qué horas confiar menos)
    pred_te = modelos_finales[mejor].predict(X_te)
    err = pd.DataFrame({"hora": X_te["hora_objetivo"].values,
                        "abs_err": np.abs(y_te.values - pred_te)})
    rep.subtitulo("MAE del SVR en prueba por hora del día")
    rep.tabla(err.groupby("hora")["abs_err"].mean().rename("MAE"), 2)
 
    return modelos_finales[mejor], mejor, tabla, tabla_test
 
 
# ===========================================================================
# 7. PERFIL HORARIO Y PREDICCIÓN POR LAPSO (Opción A)
# ===========================================================================
 
def construir_perfil_horario(X_entrenamiento, columnas_meteo):
    """
    Mediana de cada variable meteorológica por (mes, hora), calculada SOLO con
    datos de entrenamiento -> sirve para "rellenar" horas futuras sin fuga.
    """
    perfil = X_entrenamiento.groupby(["mes", "hora_objetivo"])[columnas_meteo].median()
    respaldo_hora = X_entrenamiento.groupby("hora_objetivo")[columnas_meteo].median()
    return perfil, respaldo_hora
 
 
def predecir_lapso_horario(modelo, mes, dia, hora_inicio, hora_fin,
                           perfil_horario=None, respaldo_hora=None,
                           valores_usuario=None, anio=None,
                           pm25_actual=None, pm10_actual=None, hora_lectura=None):
    """
    Predice el índice de calidad del aire para CADA hora h de [hora_inicio, hora_fin].
 
    Parámetros
    ----------
    modelo          : Pipeline entrenado (imputar + escalar + SVR).
    mes, dia        : fecha de la petición.
    hora_inicio/fin : ventana (0-23). Si hora_fin < hora_inicio, cruza medianoche
                      (ej. 22 -> 3 = 22, 23, 0, 1, 2, 3).
    perfil_horario  : mediana histórica (mes, hora) de la meteorología (de train).
    respaldo_hora   : mediana por hora, por si falta ese (mes, hora) en el perfil.
    valores_usuario : dict opcional para sobrescribir variables, aplicable a todas
                      las horas {"Temp (degree C)": 30} o por hora
                      {"Temp (degree C)": {7: 22, 8: 24}}.
    anio            : para calcular el día de la semana (por defecto, el actual).
    pm25_actual,
    pm10_actual     : CASO 2. PM2.5 y PM10 que el usuario leyó (ug/m3). Opcionales:
                      si faltan, el imputador usa la mediana (predicción menos precisa).
    hora_lectura    : hora (0-23) del día 'dia' en que se tomó esa lectura. Debe ser
                      anterior o igual a las horas de la ventana.
 
    Devuelve
    --------
    DataFrame con hora_objetivo, indice_predicho y ranking (1 = mejor aire),
    ordenado por hora. Listo para un algoritmo de búsqueda/optimización.
    """
    if not (0 <= hora_inicio <= 23 and 0 <= hora_fin <= 23):
        raise ValueError("Las horas deben estar entre 0 y 23.")
    anio = anio or datetime.now().year
    if hora_fin >= hora_inicio:
        horas = list(range(hora_inicio, hora_fin + 1))
    else:
        horas = list(range(hora_inicio, 24)) + list(range(0, hora_fin + 1))
 
    columnas_modelo = list(modelo.feature_names_in_)
    valores_usuario = valores_usuario or {}
    base = pd.Timestamp(year=anio, month=mes, day=dia)  # lanza error si la fecha no existe
 
    hay_pm = pm25_actual is not None or pm10_actual is not None
    if hay_pm and hora_lectura is None:
        raise ValueError("Indica a qué hora leíste el PM2.5/PM10.")
    fecha_lectura = None
    if hora_lectura is not None:
        if not 0 <= hora_lectura <= 23:
            raise ValueError("La hora de lectura debe estar entre 0 y 23.")
        fecha_lectura = base + pd.Timedelta(hours=hora_lectura)
 
    filas = []
    for i, h in enumerate(horas):
        # Si la ventana cruza medianoche, las horas tempranas son del día siguiente
        fecha_h = base + pd.Timedelta(days=1 if (hora_fin < hora_inicio and h < hora_inicio) else 0, hours=h)
        fila = {"fecha": fecha_h}
 
        # 1) meteorología del perfil histórico (sin fuga: viene de train)
        if perfil_horario is not None:
            if (fecha_h.month, h) in perfil_horario.index:
                fila.update(perfil_horario.loc[(fecha_h.month, h)].to_dict())
            elif respaldo_hora is not None and h in respaldo_hora.index:
                fila.update(respaldo_hora.loc[h].to_dict())
 
        # 2) valores dados por el usuario tienen prioridad
        for col, val in valores_usuario.items():
            fila[col] = val.get(h, fila.get(col)) if isinstance(val, dict) else val
 
        # 3) CASO 2: contaminación leída por el usuario y horas desde esa lectura
        if fecha_lectura is not None:
            k = (fecha_h - fecha_lectura) / pd.Timedelta(hours=1)
            if k < 0:
                raise ValueError(f"La lectura ({hora_lectura:02d}:00) es posterior a las {h:02d}:00 "
                                 "de la ventana: la lectura debe ser anterior a las horas a predecir.")
            # k=0 (predecir la hora de la lectura) se trata como 1; más de 24 h se recorta
            fila["horas_adelante"] = int(min(max(k, 1), HORIZONTE_MAX))
            fila["pm25_consulta"] = np.nan if pm25_actual is None else float(pm25_actual)
            fila["pm10_consulta"] = np.nan if pm10_actual is None else float(pm10_actual)
        filas.append(fila)
 
    entrada = agregar_features_temporales(pd.DataFrame(filas))
    # Columnas que el modelo espera y no tenemos -> NaN (el imputador las rellena)
    entrada = entrada.reindex(columns=columnas_modelo)
 
    pred = modelo.predict(entrada)
    resultado = pd.DataFrame({
        "fecha": [f["fecha"] for f in filas],
        "hora_objetivo": horas,
        "indice_predicho": np.round(pred, 2),
    })
    resultado["horas_desde_lectura"] = [f.get("horas_adelante", np.nan) for f in filas]
    resultado["ranking"] = resultado["indice_predicho"].rank(method="min").astype(int)
    return resultado
 
 
# ===========================================================================
# 7.2 EVALUACIÓN REALISTA: ¿CÓMO FUNCIONA DENTRO DE LA APP?
# ===========================================================================
 
def _clima_tipico(X, perfil, respaldo, columnas_meteo):
    """Reemplaza el clima real por el clima típico (mes, hora), como hace la app."""
    X = X.copy()
    claves = pd.MultiIndex.from_arrays([X["mes"].to_numpy(), X["hora_objetivo"].to_numpy()])
    valores = perfil.reindex(claves)[columnas_meteo]
    respaldo_filas = respaldo.reindex(X["hora_objetivo"].to_numpy())[columnas_meteo]
    valores = valores.fillna(pd.DataFrame(respaldo_filas.to_numpy(), index=valores.index,
                                          columns=columnas_meteo))
    X[columnas_meteo] = valores.to_numpy()
    return X
 
 
def evaluar_escenarios(modelo, partes, perfil, respaldo, columnas_meteo, rep):
    """
    El MAE/R2 del paso 5 usa el clima REAL de cada hora. La app no lo conoce:
    usa el clima típico. Aquí medimos el desempeño en las condiciones reales de uso.
    """
    rep.titulo("PASO 6. ¿QUÉ TAN BIEN FUNCIONA EN LA APP? (escenarios en PRUEBA)")
    X_te, y_te, _ = partes["test"]
    usa_consulta = all(c in X_te.columns for c in COLUMNAS_CONSULTA)
    X_tipico = _clima_tipico(X_te, perfil, respaldo, columnas_meteo)
 
    escenarios = {"ideal": ("A. Clima real" + (" + PM de consulta" if usa_consulta else ""), X_te),
                  "app_con_pm" if usa_consulta else "app": (
                      "B. Clima típico" + (" + PM de consulta (app con PM)" if usa_consulta else " (app)"),
                      X_tipico)}
    if usa_consulta:
        X_sin_pm = X_tipico.copy()
        X_sin_pm[list(COLUMNAS_CONSULTA) + ["horas_adelante"]] = np.nan
        escenarios["app_sin_pm"] = ("C. Clima típico sin PM (usuario no da PM)", X_sin_pm)
 
    metricas = {}
    for clave, (etiqueta, Xs) in escenarios.items():
        metricas[clave] = calcular_metricas(y_te, modelo.predict(Xs))
    tabla = pd.DataFrame(metricas).T
    tabla.insert(0, "escenario", [escenarios[c][0] for c in tabla.index])
    rep.tabla(tabla.set_index("escenario"))
    rep.escribir("A = límite superior (conociendo el clima real). B = lo que vive el usuario de la app.")
 
    if usa_consulta:
        pred_b = modelo.predict(X_tipico)
        tramos = pd.cut(X_te["horas_adelante"], TRAMOS_HORIZONTE[0], labels=TRAMOS_HORIZONTE[1])
        d = pd.DataFrame({"tramo": tramos.values, "y": y_te.to_numpy(), "p": pred_b})
        por_tramo = d.groupby("tramo", observed=True).apply(lambda g: pd.Series({
            "filas": len(g), "MAE": mean_absolute_error(g["y"], g["p"]), "R2": r2_score(g["y"], g["p"])}))
        rep.subtitulo("Escenario B según horas entre la lectura y la hora predicha")
        rep.tabla(por_tramo)
    return metricas
 
 
def _correlacion_orden(a, b):
    """Correlación de Spearman sin scipy: Pearson entre los rankings."""
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return a.corr(b)
 
 
def evaluar_recomendaciones(modelo, perfil, respaldo, df_objetivo, df_limpio, fecha_inicio_test, rep,
                            hora_inicio=7, hora_fin=20, hora_lectura=6):
    """
    Simula la app en cada día de PRUEBA: a las 6:00 el usuario lee el PM y pide
    la mejor hora entre 7 y 20. Mide si la hora recomendada está entre las 3
    horas REALMENTE más limpias del día. Esto mide el propósito del sistema
    (ordenar horas), no solo el nivel absoluto del índice como el R2.
    """
    rep.titulo("PASO 7. ¿ACIERTA LA MEJOR HORA? (simulación de la app en días de PRUEBA)")
    y_fecha = df_objetivo.set_index("fecha")["indice_calidad_aire"]
    lecturas = df_limpio.set_index("fecha")
    horas = list(range(hora_inicio, hora_fin + 1))
 
    # Referencia "sin modelo": la hora que en el pasado fue la más limpia en promedio
    y_pasado = y_fecha[y_fecha.index < fecha_inicio_test]
    promedio_hora = y_pasado.groupby(y_pasado.index.hour).mean().reindex(horas)
    hora_fija = int(promedio_hora.idxmin())
 
    registros = []
    dias = sorted({f.normalize() for f in y_fecha.index if f >= fecha_inicio_test})
    for dia in dias:
        reales = y_fecha.reindex([dia + pd.Timedelta(hours=h) for h in horas])
        reales.index = horas
        reales = reales.dropna()
        if len(reales) < len(horas) - 2:      # día incompleto: se omite
            continue
        top3 = set(reales.nsmallest(3).index)
        lectura = dia + pd.Timedelta(hours=hora_lectura)
        pm25 = lecturas["PM2.5 (ug/m3)"].get(lectura, np.nan) if "PM2.5 (ug/m3)" in lecturas else np.nan
        pm10 = lecturas["PM10 (ug/m3)"].get(lectura, np.nan) if "PM10 (ug/m3)" in lecturas else np.nan
        pm25 = None if pd.isna(pm25) else pm25
        pm10 = None if pd.isna(pm10) else pm10
 
        registro = {"dia": dia}
        for nombre, con_pm in [("con_pm", True), ("sin_pm", False)]:
            usar_lectura = con_pm and (pm25 is not None or pm10 is not None)
            pred = predecir_lapso_horario(
                modelo, dia.month, dia.day, hora_inicio, hora_fin, perfil, respaldo, anio=dia.year,
                pm25_actual=pm25 if usar_lectura else None, pm10_actual=pm10 if usar_lectura else None,
                hora_lectura=hora_lectura if usar_lectura else None)
            pred = pred.set_index("hora_objetivo")["indice_predicho"].reindex(reales.index)
            elegida = int(pred.idxmin())
            registro[f"acierto_{nombre}"] = elegida in top3
            registro[f"ganancia_{nombre}"] = reales.mean() - reales[elegida]
            registro[f"orden_{nombre}"] = _correlacion_orden(pred, reales)
        if hora_fija in reales.index:
            registro["acierto_fija"] = hora_fija in top3
            registro["ganancia_fija"] = reales.mean() - reales[hora_fija]
        registros.append(registro)
 
    r = pd.DataFrame(registros)
    if r.empty:
        rep.escribir("No hay días completos en prueba para esta simulación.")
        return {}
    resumen = pd.DataFrame({
        "acierto_top3_%": [r["acierto_con_pm"].mean() * 100, r["acierto_sin_pm"].mean() * 100,
                           r["acierto_fija"].mean() * 100, 3 / len(horas) * 100],
        "ganancia_media": [r["ganancia_con_pm"].mean(), r["ganancia_sin_pm"].mean(),
                           r["ganancia_fija"].mean(), 0.0],
        "corr_orden_horas": [r["orden_con_pm"].mean(), r["orden_sin_pm"].mean(), np.nan, 0.0],
    }, index=["Modelo con PM de consulta", "Modelo sin PM",
              f"Siempre la misma hora ({hora_fija:02d}:00)", "Hora al azar (esperado)"])
    rep.escribir(f"Días evaluados: {len(r)} | lectura a las {hora_lectura:02d}:00 | "
                 f"ventana {hora_inicio:02d}:00-{hora_fin:02d}:00")
    rep.tabla(resumen, 2)
    rep.escribir("acierto_top3_% = días en que la hora recomendada estuvo entre las 3 realmente más limpias.")
    rep.escribir("ganancia_media = puntos de índice que se evitan vs. salir a una hora promedio de la ventana.")
    rep.escribir("corr_orden_horas = qué tan bien ordena las horas de cada día (1 = orden perfecto).")
    return {"dias": int(len(r)),
            "acierto_top3_con_pm": float(r["acierto_con_pm"].mean() * 100),
            "acierto_top3_sin_pm": float(r["acierto_sin_pm"].mean() * 100),
            "acierto_top3_hora_fija": float(r["acierto_fija"].mean() * 100),
            "hora_fija": hora_fija}
 
# ===========================================================================
# 7.5 GUARDAR Y CARGAR EL MODELO
# ===========================================================================
 
def guardar_modelo(modelo, perfil, respaldo, columnas_meteo, nombre_modelo,
                   metricas_test, rep, ruta=RUTA_MODELO, extras=None):
    """
    Guarda en UN solo archivo todo lo necesario para predecir sin reentrenar:
    el Pipeline (imputador + escalador + SVR), el perfil horario y metadatos.
    """
    import sklearn
    paquete = {
        "modelo": modelo,                       # Pipeline completo ya entrenado
        "perfil_horario": perfil,               # mediana meteorológica (mes, hora)
        "respaldo_hora": respaldo,              # mediana por hora (respaldo)
        "columnas_meteo": columnas_meteo,
        "columnas_x": list(modelo.feature_names_in_),
        "nombre_modelo": nombre_modelo,
        "metricas_test": metricas_test,         # dict con MAE, RMSE, R2...
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
        "version_sklearn": sklearn.__version__, # para detectar incompatibilidades
        "horizonte_max": HORIZONTE_MAX,
        "usa_consulta": all(c in modelo.feature_names_in_ for c in COLUMNAS_CONSULTA),
    }
    paquete.update(extras or {})                # métricas de la app, simulación, etc.
    joblib.dump(paquete, ruta, compress=3)      # compress reduce el tamaño del archivo
    rep.escribir(f"\nModelo guardado en: {ruta}  ({Path(ruta).stat().st_size / 1e6:.2f} MB)")
 
 
def cargar_modelo(ruta=RUTA_MODELO):
    """Carga el paquete guardado y avisa si la versión de scikit-learn cambió."""
    import sklearn
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta primero svm.py para entrenar.")
    paquete = joblib.load(ruta)
    if paquete["version_sklearn"] != sklearn.__version__:
        print(f"AVISO: modelo entrenado con scikit-learn {paquete['version_sklearn']}, "
              f"y tienes {sklearn.__version__}. Podría fallar o dar resultados distintos.")
    return paquete
 
 
# ===========================================================================
# 8. EJECUCIÓN PRINCIPAL
# ===========================================================================
 
def main():
    parser = argparse.ArgumentParser(description="SVR índice de calidad del aire por hora")
    parser.add_argument("--csv", default=str(CSV_POR_DEFECTO), help="Ruta al CSV")
    parser.add_argument("--reporte", default=str(CARPETA_SALIDAS / "reporte_calidad_aire_svr.txt"), help="Ruta al reporte de salida")
    parser.add_argument("--anio_minimo", type=int, default=None,
                        help="Usar solo datos desde este año (mitiga sesgo temporal)")
    parser.add_argument("--max_filas_svr", type=int, default=0,
                        help="Máx. filas para entrenar SVR/KNN. 0 = TODAS (lento, ~1-2 h)")
    parser.add_argument("--sin_consulta", action="store_true",
                        help="No usar el PM2.5/PM10 de la consulta (modelo anterior)")
    parser.add_argument("--complementarios", action="store_true",
                        help="Incluir SO2, NH3, Benceno... en X")
    # parse_known_args: evita errores si se ejecuta dentro de Jupyter/Colab
    args, _ = parser.parse_known_args()
 
    CARPETA_SALIDAS.mkdir(exist_ok=True)   # crea model/salidas si no existe
    if not Path(args.csv).exists():
        raise FileNotFoundError(f"No encontré el CSV en: {Path(args.csv).resolve()}")
 
    rep = Reporte(args.reporte)
    rep.escribir("REPORTE — SVR para índice de calidad del aire por hora")
    rep.escribir(f"Generado: {datetime.now():%Y-%m-%d %H:%M:%S}")
    rep.escribir(f"Parámetros: {vars(args)}")
 
    try:
        usar_consulta = not args.sin_consulta
        max_filas = None if args.max_filas_svr <= 0 else args.max_filas_svr
 
        df_limpio = cargar_y_limpiar_datos(args.csv, rep, args.anio_minimo)
        if usar_consulta:
            df_limpio = agregar_features_consulta(df_limpio, rep)
        df = crear_variable_objetivo(df_limpio, rep)
        X, y, fechas, meteo = construir_features(df, rep, args.complementarios, usar_consulta)
        partes = dividir_cronologicamente(X, y, fechas, rep)
        modelo, nombre_modelo, tabla_val, tabla_test = entrenar_y_evaluar_svr(
            partes, rep, max_filas)
 
        # Perfil horario: con train+val (lo que el modelo final ya "conoce"), nunca con test
        X_conocido = pd.concat([partes["train"][0], partes["val"][0]])
        perfil, respaldo = construir_perfil_horario(X_conocido, meteo)
 
        metricas_esc = evaluar_escenarios(modelo, partes, perfil, respaldo, meteo, rep)
        simulacion = evaluar_recomendaciones(modelo, perfil, respaldo, df, df_limpio,
                                             partes["test"][2].min(), rep)
 
        clave_app = "app_con_pm" if usar_consulta else "app"
        guardar_modelo(modelo, perfil, respaldo, meteo, nombre_modelo,
                       tabla_test.loc[nombre_modelo].to_dict(), rep,
                       extras={"metricas_app": metricas_esc.get(clave_app, {}),
                               "metricas_app_sin_pm": metricas_esc.get("app_sin_pm", {}),
                               "simulacion_recomendacion": simulacion})
 
        rep.titulo("PASO 8. PREDICCIÓN POR HORA EN UN LAPSO (ejemplo)")
        ultimo = fechas.max()
        mes_ej, dia_ej = int(ultimo.month), int(ultimo.day)
        rep.escribir(f"Ejemplo: mes={mes_ej}, día={dia_ej}, ventana 7 h -> 20 h, "
                     "meteorología = perfil histórico (mes, hora)")
        res = predecir_lapso_horario(modelo, mes_ej, dia_ej, 7, 20,
                                     perfil_horario=perfil, respaldo_hora=respaldo,
                                     anio=int(ultimo.year))
        rep.tabla(res, 2)
        mejor_h = res.loc[res["indice_predicho"].idxmin()]
        rep.escribir(f"\nHora con MEJOR aire estimado: {int(mejor_h['hora_objetivo'])}:00 "
                     f"(índice {mejor_h['indice_predicho']:.2f})")
 
        if usar_consulta:
            for titulo, pm25, pm10 in [("aire LIMPIO a las 6:00 (PM2.5=15, PM10=30)", 15, 30),
                                       ("aire CONTAMINADO a las 6:00 (PM2.5=90, PM10=150)", 90, 150)]:
                rep.subtitulo(f"Mismo ejemplo, el usuario leyó {titulo}")
                res2 = predecir_lapso_horario(modelo, mes_ej, dia_ej, 7, 20,
                                              perfil_horario=perfil, respaldo_hora=respaldo,
                                              anio=int(ultimo.year), pm25_actual=pm25,
                                              pm10_actual=pm10, hora_lectura=6)
                rep.tabla(res2[["hora_objetivo", "horas_desde_lectura", "indice_predicho", "ranking"]], 2)
 
        res.to_csv(CARPETA_SALIDAS / "prediccion_lapso_horario.csv", index=False)
        rep.escribir("\nPredicción del lapso guardada en: prediccion_lapso_horario.csv")
 
        rep.titulo("RESUMEN DE DECISIONES CLAVE")
        for linea in [
            "1. y = promedio ponderado de (concentración / límite NAAQS) x 100 con PM2.5, PM10,",
            "   NO2, O3 y CO; solo se calcula si hay >=3 contaminantes y al menos una partícula.",
            "2. X = meteorología + tiempo (mes, hora, día de la semana, seno/coseno) +",
            "   CASO 2: PM2.5/PM10 leídos k horas ANTES de la hora predicha, y k.",
            "   Los contaminantes del mismo instante, y NO/NOx, quedan fuera (assert).",
            "3. Nulos: se convierten a NaN al leer; imposibles físicos -> NaN; el resto se",
            "   imputa con la MEDIANA dentro del Pipeline (ajustada solo con train).",
            "4. StandardScaler dentro del Pipeline: SVR con kernel RBF usa distancias, así que",
            "   todas las variables deben estar en la misma escala.",
            "5. División cronológica 70/15/15: se elige el modelo con validación y la prueba",
            "   se usa una sola vez. SVR entrena con todas las filas (o una muestra aleatoria).",
            "7. Evaluación realista: escenarios con clima típico (como la app) y simulación",
            "   diaria de la recomendación (acierto top-3).",
            "6. Inferencia: la meteorología de horas futuras sale de la mediana histórica",
            "   (mes, hora) calculada sin datos de prueba, o de valores dados por el usuario.",
        ]:
            rep.escribir(linea)
    except Exception as e:
        rep.escribir(f"\n*** ERROR: {type(e).__name__}: {e}")
        raise
    finally:
        rep.guardar()
 
 
if __name__ == "__main__":
    main()