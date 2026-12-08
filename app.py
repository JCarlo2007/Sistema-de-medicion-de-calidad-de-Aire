# -*- coding: utf-8 -*-
"""
app.py — Interfaz web (Gradio) del Sistema de medición de calidad del aire.
 
Flujo:  usuario llena el formulario
        -> optimizador.recomendar()  (usa el modelo SVR guardado en .joblib)
        -> se muestran: recomendación, gráfica y tabla hora por hora.
 
Ejecutar desde la raíz del proyecto (con el venv activado):
    python app.py
"""
 
import sys
from datetime import date, datetime
from pathlib import Path
 
import matplotlib
matplotlib.use("Agg")  # dibuja sin abrir ventanas (necesario en servidores)
import matplotlib.pyplot as plt
import gradio as gr
 
# Asegura que Python encuentre las carpetas del proyecto aunque se ejecute desde otro lugar
RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
 
from training.svm import cargar_modelo
from optimizador import ACTIVIDADES, COLUMNA_TEMPERATURA, recomendar
 
# El modelo se carga UNA sola vez al iniciar la app (no en cada clic)
PAQUETE = cargar_modelo()
 
MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
         "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]
SIN_PREFERENCIA = "Sin preferencia"
OPCIONES_HORA = [SIN_PREFERENCIA] + [f"{h:02d}:00" for h in range(24)]
 
COLORES = {"Buena": "#2e9e5b", "Moderada": "#e0b000",
           "Dañina para grupos sensibles": "#e07b00", "Mala": "#c0392b"}
 
 
def graficar(pronostico, mejor, duracion):
    """Barras del índice por hora, coloreadas por categoría, con el mejor bloque resaltado."""
    fig, ax = plt.subplots(figsize=(9, 4))
    etiquetas = [f"{h:02d}" for h in pronostico["hora_objetivo"]]
    colores = [COLORES.get(c.split(" ", 1)[1], "#888888") for c in pronostico["categoria"]]
    posiciones = range(len(pronostico))
 
    ax.bar(posiciones, pronostico["indice_predicho"], color=colores)
    inicio = mejor["posicion_en_ventana"]
    ax.axvspan(inicio - 0.5, inicio + duracion - 0.5, color="#3b82f6", alpha=0.15,
               label="Mejor horario")
    ax.axhline(50, color="#2e9e5b", linestyle="--", linewidth=1)
    ax.axhline(100, color="#c0392b", linestyle="--", linewidth=1)
 
    ax.set_xticks(list(posiciones))
    ax.set_xticklabels(etiquetas)
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Índice de contaminación (menor = mejor)")
    ax.set_title("Índice estimado por hora")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig
 
 
def construir_texto(resultado, actividad, duracion):
    mejor = resultado["mejor"]
    texto = [
        f"## ✅ Mejor horario: **{mejor['bloque']}**",
        f"**Actividad:** {actividad} ({duracion} h)  ",
        f"**Índice promedio:** {mejor['indice_promedio']} · "
        f"**máximo:** {mejor['indice_maximo']}  ",
    ]
    if mejor["temperatura_promedio"] == mejor["temperatura_promedio"]:  # no es NaN
        texto.append(f"**Temperatura estimada:** {mejor['temperatura_promedio']} °C")
 
    texto.append("\n### Otras buenas opciones")
    for _, fila in resultado["opciones"].iloc[1:].iterrows():
        texto.append(f"- {fila['lugar']}. {fila['bloque']} — índice promedio {fila['indice_promedio']}")
    if len(resultado["opciones"]) == 1:
        texto.append("- (no hay más bloques en la ventana)")
 
    if resultado["avisos"]:
        texto.append("\n### ⚠️ Avisos")
        texto += [f"- {a}" for a in resultado["avisos"]]
    return "\n".join(texto)
 
 
def ejecutar(mes_nombre, dia, hora_inicio, hora_fin, actividad, duracion,
             hora_preferida, sensible, usar_pm, pm25, pm10, hora_lectura,
             usar_clima, temperatura, viento):
    """Función que Gradio llama al presionar el botón."""
    try:
        mes = MESES.index(mes_nombre) + 1
        preferida = None if hora_preferida == SIN_PREFERENCIA else int(hora_preferida[:2])
        valores = None
        if usar_clima:
            valores = {COLUMNA_TEMPERATURA: float(temperatura), "WS (m/s)": float(viento)}
 
        resultado = recomendar(
            PAQUETE, mes, int(dia), int(hora_inicio), int(hora_fin), actividad,
            duracion=int(duracion), hora_preferida=preferida, sensible=sensible,
            valores_usuario=valores, anio=date.today().year,
            pm25_actual=float(pm25) if usar_pm else None,
            pm10_actual=float(pm10) if usar_pm else None,
            hora_lectura=int(hora_lectura) if usar_pm else None,
        )
    except ValueError as error:  # errores esperables (fecha inválida, ventana corta...)
        return f"### ⚠️ {error}", None, None
 
    pronostico = resultado["pronostico"]
    tabla = pronostico[["hora_objetivo", "indice_predicho", "categoria", "temperatura"]].copy()
    tabla["hora_objetivo"] = tabla["hora_objetivo"].map(lambda h: f"{h:02d}:00")
    tabla["temperatura"] = tabla["temperatura"].round(1)
    tabla.columns = ["Hora", "Índice", "Calidad", "Temp. (°C)"]
 
    return (construir_texto(resultado, actividad, int(duracion)),
            graficar(pronostico, resultado["mejor"], int(duracion)),
            tabla)
 
 
# ---------------------------------------------------------------------------
# Diseño de la interfaz
# ---------------------------------------------------------------------------
hoy = date.today()
# Métricas en condiciones de la app (clima típico); si no existen, las de prueba
metricas = PAQUETE.get("metricas_app") or PAQUETE.get("metricas_test", {})
metricas_sin_pm = PAQUETE.get("metricas_app_sin_pm", {})
simulacion = PAQUETE.get("simulacion_recomendacion", {})
USA_PM = bool(PAQUETE.get("usa_consulta"))
 
with gr.Blocks(title="Calidad del aire — mejor horario") as demo:
    gr.Markdown(
        "# 🌤️ ¿A qué hora salir?\n"
        "Elige tu actividad y tu ventana de tiempo: el sistema estima la calidad del aire "
        "hora por hora y recomienda el mejor momento."
    )
 
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📅 Cuándo")
            with gr.Row():
                mes = gr.Dropdown(MESES, value=MESES[hoy.month - 1], label="Mes")
                dia = gr.Slider(1, 31, value=hoy.day, step=1, label="Día")
            with gr.Row():
                hora_inicio = gr.Slider(0, 23, value=7, step=1, label="Desde (hora)")
                hora_fin = gr.Slider(0, 23, value=20, step=1, label="Hasta (hora)")
            gr.Markdown("<small>Si 'Hasta' es menor que 'Desde', la ventana cruza la medianoche.</small>")
 
            gr.Markdown("### 🏃 Actividad")
            actividad = gr.Dropdown(list(ACTIVIDADES), value="Caminar / paseo", label="Tipo")
            duracion = gr.Slider(1, 6, value=1, step=1, label="Duración (horas)")
            hora_preferida = gr.Dropdown(OPCIONES_HORA, value=SIN_PREFERENCIA,
                                         label="Hora de inicio preferida")
            sensible = gr.Checkbox(label="Soy (o me acompaña) una persona sensible: asma, "
                                         "embarazo, enfermedad respiratoria...")
 
            with gr.Group(visible=USA_PM):
                gr.Markdown("### Contaminación ahora\n"
                            "<small>Consultar el PM2.5 y PM10 actuales Mejora mucho la estimación.</small>")
                usar_pm = gr.Checkbox(value=USA_PM, label="Ingresar la contaminación que leí")
                # Rangos acotados a lo observado en el entrenamiento
                pm25 = gr.Slider(0, 300, value=30, step=1, label="PM2.5 (µg/m³)")
                pm10 = gr.Slider(0, 500, value=60, step=1, label="PM10 (µg/m³)")
                hora_lectura = gr.Slider(0, 23, value=datetime.now().hour, step=1,
                                         label="Hora de la lectura (debe ser antes de la ventana)")
 
            gr.Markdown("### 🌡️ Clima (opcional)")
            usar_clima = gr.Checkbox(label="Usar mis propios valores de clima "
                                           "(si no, se usa el clima típico de esa fecha)")
            # Rangos limitados a lo que el modelo vio al entrenar: fuera de ellos no es confiable
            temperatura = gr.Slider(10, 35, value=25, step=0.5, label="Temperatura (°C)")
            viento = gr.Slider(0, 3, value=1, step=0.1, label="Viento (m/s)")
 
            boton = gr.Button("Buscar mejor horario", variant="primary")
 
        with gr.Column(scale=2):
            salida_texto = gr.Markdown("Llena el formulario y presiona **Buscar mejor horario**.")
            salida_grafica = gr.Plot(label="Índice por hora")
            salida_tabla = gr.Dataframe(label="Detalle hora por hora", interactive=False)
 
    with gr.Accordion("! Informacion adicional", open=False):
        gr.Markdown(
            "- **Índice:** combina PM2.5, PM10, NO2, O3 y CO respecto a sus límites de referencia. "
            "100 = contaminantes en su límite. Menos de 50 = Buena, 50–100 = Moderada, "
            "100–150 = Dañina para grupos sensibles, más de 150 = Mala. "
            "Es una escala propia del proyecto, **no el AQI oficial**.\n"
            "- **Modelo:** SVR entrenado con datos históricos (2016–2023) de la estación AP001 "
            "(India), a partir de clima y calendario. Es una estimación, no un pronóstico oficial.\n"
            f"- **Precisión en condiciones de la app:** error absoluto medio ≈ "
            f"{metricas.get('MAE', float('nan')):.1f} puntos del índice (R² = {metricas.get('R2', float('nan')):.2f})"
            + (f"; sin la contaminación actual: MAE ≈ {metricas_sin_pm.get('MAE', float('nan')):.1f}, "
               f"R² = {metricas_sin_pm.get('R2', float('nan')):.2f}" if metricas_sin_pm else "")
            + ".\n"
            + (f"- **Simulación en {simulacion.get('dias', 0)} días reales:** la hora recomendada estuvo "
               f"entre las 3 más limpias del día el {simulacion.get('acierto_top3_con_pm', float('nan')):.0f}% "
               f"de las veces (al azar sería 21%).\n" if simulacion else "")
            + "- **Optimización:** se prueban todos los bloques de horas posibles y se elige el de "
            "menor costo (contaminación × esfuerzo + calor + distancia a tu hora preferida)."
        )
 
    boton.click(
        ejecutar,
        inputs=[mes, dia, hora_inicio, hora_fin, actividad, duracion,
                hora_preferida, sensible, usar_pm, pm25, pm10, hora_lectura,
                usar_clima, temperatura, viento],
        outputs=[salida_texto, salida_grafica, salida_tabla],
    )
 
 
if __name__ == "__main__":
    demo.launch()