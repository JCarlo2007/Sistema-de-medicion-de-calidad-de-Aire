import gradio as gr
import pandas as pd
import datetime

CALIDADES = {
    "buena": "Buena (Optimo)",
    "regular": "Regular (Precaucion Moderada)",
    "mala": "Mala (Precaucion Alta)"
}

EXPLICACIONES = {
    "mala": "Concentraciones elevadas para '{actividad}': PM2.5 ({pm25}), PM10 ({pm10}), NO2 ({no2}), SO2 ({so2}), CO ({co}), O3 ({ozono}). Proximidad industrial: {prox}, Densidad poblacional: {dens}.",
    "regular": "Niveles moderados considerando la exigencia de '{actividad}': PM2.5 ({pm25}), PM10 ({pm10}), NO2 ({no2}), SO2 ({so2}), CO ({co}). Temperatura: {temp} C.",
    "buena": "Excelente dispersion de contaminantes para '{actividad}'. PM2.5 ({pm25}), PM10 ({pm10}), Humedad: {hum}%."
}

RECOMENDACIONES = {
    "mala": "No se recomienda realizar '{actividad}' al aire libre debido al riesgo respiratorio elevado por contaminantes multiples.",
    "regular": "Puedes realizar '{actividad}', pero se sugiere reducir la intensidad o disminuir el tiempo de exposicion.",
    "buena": "Las condiciones son totalmente favorables para realizar '{actividad}' al aire libre sin restricciones."
}

HORARIOS = {
    "mala": "Mejor alternativa sugerida: Entre las 06:00 AM y 08:00 AM (disipacion matutina fuera de tu ventana {hora_inicio}-{hora_fin}).",
    "regular": "Tu ventana actual ({hora_inicio} - {hora_fin}) es aceptable si moderas el esfuerzo fisico.",
    "buena": "Cualquier hora dentro de tu ventana seleccionada ({hora_inicio} - {hora_fin}) es ideal."
}

def evaluar_calidad_aire(pm25, pm10, no2, so2, co, ozono, temperatura, humedad, proximidad, densidad, actividad, hora_inicio, hora_fin, archivo_csv):
    if archivo_csv is not None:
        try:
            df = pd.read_csv(archivo_csv.name)
            total_registros = len(df)
            prom_pm25 = df["PM2.5"].mean()
            prom_pm10 = df["PM10"].mean()
            prom_temp = df["Temperature"].mean() if "Temperature" in df.columns else temperatura
            
            resumen_csv = (
                f"Analisis masivo de CSV completado ({total_registros} registros procesados).\n"
                f"Promedios del Dataset -> PM2.5: {prom_pm25:.2f} | PM10: {prom_pm10:.2f} | Temp: {prom_temp:.2f} C.\n"
                f"Evaluacion basada en el promedio general del archivo:\n"
            )
            pm25 = prom_pm25
            pm10 = prom_pm10
            temperatura = prom_temp
        except Exception as e:
            resumen_csv = "Error al procesar el archivo CSV, usando valores manuales de los deslizadores.\n"
    else:
        resumen_csv = "Evaluacion basada en parametros manuales de entrada.\n"

    if actividad in ["Ejercicio (Correr/Trota)", "Traslado diario (Bici/Pie)"]:
        limite_pm25_mala = 35.0
        limite_pm10_mala = 60.0
        limite_ozono_mala = 0.07
    else:
        limite_pm25_mala = 55.0
        limite_pm10_mala = 90.0
        limite_ozono_mala = 0.09

    if pm25 > limite_pm25_mala or pm10 > limite_pm10_mala or ozono > limite_ozono_mala or no2 > 40.0:
        clave = "mala"
    elif pm25 > 20.0 or pm10 > 35.0:
        clave = "regular"
    else:
        clave = "buena"

    calidad = CALIDADES[clave]
    explicacion = EXPLICACIONES[clave].format(
        actividad=actividad, pm25=round(pm25, 2), pm10=round(pm10, 2), 
        no2=round(no2, 2), so2=round(so2, 2), co=round(co, 2), ozono=ozono, 
        temp=round(temperatura, 2), hum=humedad, prox=proximidad, dens=densidad
    )
    recomendacion = RECOMENDACIONES[clave].format(actividad=actividad)
    horario_sugerido = HORARIOS[clave].format(hora_inicio=hora_inicio, hora_fin=hora_fin)

    explicacion_final = resumen_csv + explicacion
    return calidad, explicacion_final, recomendacion, horario_sugerido

def buscar_mejor_horario_simulado(actividad, hora_inicio, hora_fin):
    calidad_simulada = CALIDADES["buena"]
    explicacion = f"El sistema analizo el comportamiento historico para '{actividad}' y determino que la radiacion y trafico disminuyen en este bloque."
    recomendacion = f"Para la actividad de tipo '{actividad}', el momento optimo dentro de tu disponibilidad es al inicio del rango."
    horario_sugerido = f"Horario Optimo Encontrado: {hora_inicio} (Menor indice de contaminacion proyectado)."
    return calidad_simulada, explicacion, recomendacion, horario_sugerido

def restablecer_campos():
    return (20.0, 30.0, 25.0, 10.0, 1.5, 0.05, 30.0, 60.0, 5.0, 500.0, 
            "Ejercicio (Correr/Trota)", "07:00", "10:00", None, "", "", "", "")

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Sistema Inteligente de Calidad del Aire y Recomendación de Actividades")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Parametros del Dataset y Ambientales")
            pm25_in = gr.Slider(label="PM2.5 (ug/m3)", minimum=0, maximum=150, value=20.0, step=0.5)
            pm10_in = gr.Slider(label="PM10 (ug/m3)", minimum=0, maximum=200, value=30.0, step=1.0)
            no2_in = gr.Slider(label="NO2 (ppb)", minimum=0, maximum=100, value=25.0, step=0.5)
            so2_in = gr.Slider(label="SO2 (ppb)", minimum=0, maximum=50, value=10.0, step=0.5)
            co_in = gr.Slider(label="CO (ppm)", minimum=0.0, maximum=10.0, value=1.5, step=0.1)
            ozono_in = gr.Slider(label="Ozono - O3 (ppm)", minimum=0.0, maximum=0.2, value=0.05, step=0.01)
            
            with gr.Row():
                temp_in = gr.Number(label="Temperatura (C)", value=30.0)
                hum_in = gr.Number(label="Humedad (%)", value=60.0)

            with gr.Row():
                prox_in = gr.Number(label="Proximidad Industrial", value=5.0)
                dens_in = gr.Number(label="Densidad Poblacional", value=500.0)

            gr.Markdown("### Restricciones")
            actividad_in = gr.Dropdown(
                choices=["Caminar", "Ejercicio (Correr/Trota)", "Traslado diario (Bici/Pie)", "Actividad Recreativa"],
                label="Tipo de Actividad",
                value="Ejercicio (Correr/Trota)"
            )

            with gr.Row():
                hora_ini = gr.Textbox(label="Ventana Inicio (ej. 07:00)", value="07:00")
                hora_fin = gr.Textbox(label="Ventana Fin (ej. 10:00)", value="10:00")

            csv_in = gr.File(label="Cargar Dataset CSV de Kaggle")

            with gr.Row():
                btn_evaluar = gr.Button("Evaluar calidad", variant="primary")
                btn_buscar = gr.Button("Buscar mejor horario")
                btn_reset = gr.Button("Restablecer", variant="secondary")

        with gr.Column(scale=1):
            gr.Markdown("### Resultados")
            out_calidad = gr.Textbox(label="Indice de Calidad del Aire Simulado")
            out_explicacion = gr.Textbox(label="Explicacion breve del resultado")
            out_recomendacion = gr.Textbox(label="Recomendacion general para la actividad")
            out_horario = gr.Textbox(label="Horario alternativo sugerido")

    btn_evaluar.click(
        fn=evaluar_calidad_aire,
        inputs=[pm25_in, pm10_in, no2_in, so2_in, co_in, ozono_in, temp_in, hum_in, prox_in, dens_in, actividad_in, hora_ini, hora_fin, csv_in],
        outputs=[out_calidad, out_explicacion, out_recomendacion, out_horario]
    )

    btn_buscar.click(
        fn=buscar_mejor_horario_simulado,
        inputs=[actividad_in, hora_ini, hora_fin],
        outputs=[out_calidad, out_explicacion, out_recomendacion, out_horario]
    )

    btn_reset.click(
        fn=restablecer_campos,
        outputs=[pm25_in, pm10_in, no2_in, so2_in, co_in, ozono_in, temp_in, hum_in, prox_in, dens_in, actividad_in, 
                 hora_ini, hora_fin, csv_in, out_calidad, out_explicacion, out_recomendacion, out_horario]
    )

if __name__ == "__main__":
    demo.launch()