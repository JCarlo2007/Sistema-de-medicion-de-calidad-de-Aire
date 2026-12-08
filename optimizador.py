# -*- coding: utf-8 -*-
"""
optimizador.py — Elige la mejor hora (o bloque de horas) para una actividad
al aire libre, usando las predicciones del modelo SVR de calidad del aire.
 
Algoritmo: BÚSQUEDA EXHAUSTIVA CON VENTANA DESLIZANTE
-----------------------------------------------------
1. El modelo predice el índice para cada hora de la ventana del usuario.
2. Si la actividad dura d horas, se prueban TODOS los bloques de d horas
   consecutivas dentro de la ventana (7-9, 8-10, 9-11, ...).
3. A cada bloque se le calcula un COSTO (menor = mejor):
 
     costo = factor_actividad * índice_promedio          (contaminación inhalada)
           + PESO_CALOR       * exceso de temperatura     (comodidad / seguridad)
           + PESO_PREFERENCIA * horas de distancia a la hora preferida
 
4. Se ordenan los bloques por costo y se devuelven los mejores.
 
¿Por qué búsqueda exhaustiva? Una ventana tiene como máximo 24 horas, así que
hay a lo sumo 24 bloques por revisar: es instantáneo y GARANTIZA encontrar el
óptimo. Algoritmos más complejos (genéticos, recocido simulado...) solo valen
la pena cuando las opciones son demasiadas para revisarlas todas.
"""
 
import calendar
 
import numpy as np
import pandas as pd
 
from training.svm import predecir_lapso_horario
 
# Temperatura AMBIENTE. En AP001 "Temp (degree C)" ronda 30 °C todo el año
# (parece temperatura interna del equipo); "AT" sí se comporta como ambiente.
COLUMNA_TEMPERATURA = "AT (degree C)"
 
# factor: cuánto aire respiras comparado con caminar (más esfuerzo = más
#         contaminante inhalado), por eso multiplica al índice.
# temp_max: temperatura a partir de la cual la actividad se vuelve incómoda.
# sensible: si la actividad involucra grupos sensibles (umbral de aviso más bajo).
ACTIVIDADES = {
    "Caminar / paseo":                   {"factor": 1.0, "temp_max": 32, "sensible": False},
    "Correr / ejercicio intenso":        {"factor": 2.5, "temp_max": 28, "sensible": False},
    "Andar en bicicleta":                {"factor": 2.0, "temp_max": 30, "sensible": False},
    "Trabajo al aire libre":             {"factor": 1.5, "temp_max": 32, "sensible": False},
    "Salida con niños o adultos mayores": {"factor": 1.2, "temp_max": 30, "sensible": True},
}
 
PESO_CALOR = 5.0        # puntos de costo por cada °C sobre temp_max
PESO_PREFERENCIA = 2.0  # puntos de costo por cada hora de distancia a la preferida
 
# Categorías de NUESTRO índice (100 = contaminantes en su límite de referencia).
# No es el AQI oficial: es una escala propia del proyecto.
CATEGORIAS = [
    (50, "Buena", "🟢"),
    (100, "Moderada", "🟡"),
    (150, "Dañina para grupos sensibles", "🟠"),
    (float("inf"), "Mala", "🔴"),
]
 
 
def categorizar(indice):
    """Devuelve (nombre, emoji) de la categoría de un valor del índice."""
    for limite, nombre, emoji in CATEGORIAS:
        if indice < limite:
            return nombre, emoji
    return CATEGORIAS[-1][1], CATEGORIAS[-1][2]
 
 
def validar_fecha(mes, dia, anio=None):
    """Lanza ValueError con un mensaje claro si el día no existe en ese mes."""
    if not 1 <= mes <= 12:
        raise ValueError("El mes debe estar entre 1 y 12.")
    anio = anio or pd.Timestamp.now().year       # mismo año que usa predecir_lapso_horario
    dias_mes = calendar.monthrange(anio, mes)[1]
    if not 1 <= dia <= dias_mes:
        raise ValueError(f"El mes {mes} solo tiene {dias_mes} días.")
 
 
def _temperatura_hora(paquete, mes, hora, valores_usuario):
    """Temperatura para una hora: la del usuario si la dio; si no, la histórica."""
    if valores_usuario and COLUMNA_TEMPERATURA in valores_usuario:
        valor = valores_usuario[COLUMNA_TEMPERATURA]
        if isinstance(valor, dict):
            if hora in valor:
                return float(valor[hora])
        else:
            return float(valor)
    perfil = paquete["perfil_horario"]
    respaldo = paquete["respaldo_hora"]
    if COLUMNA_TEMPERATURA in perfil.columns and (mes, hora) in perfil.index:
        return float(perfil.loc[(mes, hora), COLUMNA_TEMPERATURA])
    if COLUMNA_TEMPERATURA in respaldo.columns and hora in respaldo.index:
        return float(respaldo.loc[hora, COLUMNA_TEMPERATURA])
    return np.nan
 
 
def pronosticar_ventana(paquete, mes, dia, hora_inicio, hora_fin,
                        valores_usuario=None, anio=None,
                        pm25_actual=None, pm10_actual=None, hora_lectura=None):
    """
    Índice predicho + temperatura + categoría para cada hora de la ventana.
    'paquete' es el diccionario que devuelve cargar_modelo().
    """
    validar_fecha(mes, dia, anio)
    pronostico = predecir_lapso_horario(
        paquete["modelo"], mes, dia, hora_inicio, hora_fin,
        perfil_horario=paquete["perfil_horario"],
        respaldo_hora=paquete["respaldo_hora"],
        valores_usuario=valores_usuario, anio=anio,
        pm25_actual=pm25_actual, pm10_actual=pm10_actual, hora_lectura=hora_lectura,
    )
    pronostico["temperatura"] = [
        _temperatura_hora(paquete, f.month, h, valores_usuario)
        for f, h in zip(pronostico["fecha"], pronostico["hora_objetivo"])
    ]
    categorias = pronostico["indice_predicho"].apply(categorizar)
    pronostico["categoria"] = [f"{emoji} {nombre}" for nombre, emoji in categorias]
    return pronostico
 
 
def _distancia_horas(a, b):
    """Distancia entre dos horas en un reloj de 24 h (de 23 a 1 hay 2 horas, no 22)."""
    d = abs(a - b) % 24
    return min(d, 24 - d)
 
 
def evaluar_bloques(pronostico, duracion, actividad, hora_preferida=None,
                    peso_calor=PESO_CALOR, peso_preferencia=PESO_PREFERENCIA):
    """
    Núcleo del algoritmo: revisa todos los bloques de 'duracion' horas
    consecutivas y les asigna un costo. Devuelve la tabla ordenada (mejor primero).
    """
    if actividad not in ACTIVIDADES:
        raise ValueError(f"Actividad desconocida: {actividad}")
    n = len(pronostico)
    if duracion < 1:
        raise ValueError("La duración debe ser de al menos 1 hora.")
    if duracion > n:
        raise ValueError(f"La actividad dura {duracion} h pero la ventana solo tiene {n} h.")
 
    config = ACTIVIDADES[actividad]
    indices = pronostico["indice_predicho"].to_numpy()
    temperaturas = pronostico["temperatura"].to_numpy()
    horas = pronostico["hora_objetivo"].to_numpy()
 
    filas = []
    for i in range(n - duracion + 1):              # ventana deslizante
        idx_bloque = indices[i:i + duracion]
        temp_bloque = temperaturas[i:i + duracion]
 
        indice_promedio = idx_bloque.mean()
        costo_contaminacion = config["factor"] * indice_promedio
 
        exceso = np.clip(temp_bloque - config["temp_max"], 0, None)
        exceso_calor = float(np.nanmean(exceso)) if not np.all(np.isnan(exceso)) else 0.0
        costo_calor = peso_calor * exceso_calor
 
        hora_inicio_bloque = int(horas[i])
        distancia = 0 if hora_preferida is None else _distancia_horas(hora_inicio_bloque, hora_preferida)
        costo_preferencia = peso_preferencia * distancia
 
        hora_fin_bloque = (int(horas[i + duracion - 1]) + 1) % 24
        filas.append({
            "bloque": f"{hora_inicio_bloque:02d}:00 – {hora_fin_bloque:02d}:00",
            "hora_inicio": hora_inicio_bloque,
            "posicion_en_ventana": i,
            "indice_promedio": round(float(indice_promedio), 2),
            "indice_maximo": round(float(idx_bloque.max()), 2),
            "temperatura_promedio": round(float(np.nanmean(temp_bloque)), 1)
                                    if not np.all(np.isnan(temp_bloque)) else np.nan,
            "costo_contaminacion": round(costo_contaminacion, 2),
            "costo_calor": round(costo_calor, 2),
            "costo_preferencia": round(costo_preferencia, 2),
            "costo_total": round(costo_contaminacion + costo_calor + costo_preferencia, 2),
        })
 
    tabla = pd.DataFrame(filas).sort_values(["costo_total", "posicion_en_ventana"])
    tabla = tabla.reset_index(drop=True)
    tabla.insert(0, "lugar", range(1, len(tabla) + 1))
    return tabla
 
 
def recomendar(paquete, mes, dia, hora_inicio, hora_fin, actividad,
               duracion=1, hora_preferida=None, sensible=False,
               valores_usuario=None, anio=None, top_k=3,
               pm25_actual=None, pm10_actual=None, hora_lectura=None):
    """
    Función principal que usa la interfaz. Devuelve un diccionario con:
      pronostico : tabla hora por hora
      opciones   : los top_k mejores bloques
      mejor      : el mejor bloque (dict)
      avisos     : lista de advertencias para el usuario
 
    pm25_actual, pm10_actual, hora_lectura: CASO 2, contaminación que el usuario
    leyó y a qué hora. Opcionales, pero mejoran mucho la estimación.
    """
    pronostico = pronosticar_ventana(paquete, mes, dia, hora_inicio, hora_fin,
                                     valores_usuario, anio,
                                     pm25_actual, pm10_actual, hora_lectura)
    tabla = evaluar_bloques(pronostico, duracion, actividad, hora_preferida)
    mejor = tabla.iloc[0].to_dict()
 
    avisos = []
    config = ACTIVIDADES[actividad]
    umbral = 50 if (sensible or config["sensible"]) else 100
    if mejor["indice_maximo"] >= umbral:
        if sensible or config["sensible"]:
            avisos.append("Incluso en el mejor horario el aire no es 'Bueno' para personas "
                          "sensibles. Considera reducir la duración o hacerlo en interiores.")
        else:
            avisos.append("Incluso en el mejor horario el índice alcanza o supera 100 "
                          "(contaminantes en su límite). Considera reducir la intensidad.")
    if mejor["costo_calor"] > 0:
        avisos.append(f"Se espera calor por encima de {config['temp_max']} °C para esta actividad: "
                      "lleva agua y protección solar.")
    if paquete.get("usa_consulta") and pm25_actual is None and pm10_actual is None:
        avisos.append("No indicaste la contaminación actual: la estimación usa solo clima y "
                      "calendario y es menos precisa. Consulta el PM2.5/PM10 en una app de "
                      "calidad del aire para mejorarla.")
    if hora_preferida is not None and mejor["hora_inicio"] != hora_preferida:
        avisos.append(f"El mejor bloque no empieza a tu hora preferida ({hora_preferida:02d}:00): "
                      "la diferencia de calidad del aire pesó más.")
 
    return {"pronostico": pronostico, "opciones": tabla.head(top_k),
            "todas": tabla, "mejor": mejor, "avisos": avisos}