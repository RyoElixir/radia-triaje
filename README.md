# RadIA: copiloto visual de triaje

Aplicación web que analiza radiografías frontales de tórax, las ordena por prioridad y
marca con Grad-CAM++ la zona que más pesó en la respuesta.

**Prototipo académico** (PEP801, Ingeniería en Data Science, AIEP). No es un dispositivo
médico. No subas placas de pacientes reales.

![Lista de trabajo y caso abierto](docs/img/2_lista_y_caso.png)

## Probar en tu computador

Necesitas Python 3.11 o superior e internet la primera vez (se descargan las librerías).

- **Windows:** doble clic en `iniciar_windows.bat`.
- **Mac o Linux:**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Se abre en `http://localhost:8501`. Pulsa **Probar con placas de ejemplo**.

## Publicar en Streamlit Community Cloud

1. Crea un repositorio en GitHub y sube el contenido de esta carpeta, incluida `.streamlit`.
2. Entra a `share.streamlit.io` con tu cuenta de GitHub y elige **Create app**.
3. Selecciona el repositorio, la rama `main` y el archivo `app.py`.
4. En las opciones avanzadas elige Python 3.12 y pulsa **Deploy**.

La bitácora vive en el disco del servidor: en Streamlit Cloud se borra al reiniciar la
app y es común a todos los visitantes. No contiene imágenes, nombres de archivo ni datos del paciente.

Con Docker: `docker build -t radia . && docker run -p 8501:8501 radia`

## Resultados en placas de prueba

| Población | Placas | Exactitud | Sensibilidad (IC 95%) | Especificidad | AUC |
|---|---|---|---|---|---|
| Niños de 1 a 5 años | 624 | 88,8% | 96,9% (94,7 a 98,2) | 75,2% | 0,902 |
| Adultos | 292 | 79,5% | 94,0% (89,1 a 96,8) | 63,8% | 0,883 |

Los límites del modelo están en la app, en **Desempeño del modelo**.

## Estructura

| Ruta | Contenido |
|---|---|
| `app.py` | Interfaz: analizar, cuadro de mando, desempeño |
| `radia/lectura.py` | Lectura de JPG, PNG y DICOM con anonimización en memoria |
| `radia/red.py` | Red, preprocesamiento CLAHE y Grad-CAM++ |
| `radia/motor.py` | Inferencia, corte de alerta y control de imágenes fuera de rango |
| `radia/registro.py` | Bitácora SQLite y cálculo de KPI |
| `radia/informe.py` | Informe PDF |
| `modelo/` | Pesos FP16 y métricas |
| `entrenamiento/` | Preparación de datos, entrenamiento y evaluación |
| `pruebas/` | Pruebas automáticas: `pip install pytest && python -m pytest pruebas -q` |

## Datos y licencias

- Placas pediátricas: Kermany et al. (2018), Mendeley Data, CC BY 4.0.
- Placas de adultos: NIH Clinical Center, ChestX-ray8 (Wang et al., 2017), selección de Ozturk et al. (2020).
- Pesos iniciales: EfficientNet-Lite0 (ImageNet), licencia Apache 2.0.
