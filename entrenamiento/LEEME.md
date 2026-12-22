# Reentrenar el modelo

Desde la raíz del repositorio, con `pip install scikit-learn` además de `requirements.txt`:

1. `python entrenamiento/1_preparar_datos.py CARPETA_PEDIATRICA CARPETA_ADULTOS`
2. Deja en `datos/` los pesos de ImageNet (`lite0.pth`) y `adulto_meta.csv` (ver `2_entrenar.py`).
3. `python entrenamiento/2_entrenar.py v1 4` y luego `python entrenamiento/2_entrenar.py v2 9`
4. `python entrenamiento/3_evaluar.py`

En un computador de 2 núcleos sin GPU tarda cerca de una hora. Estos scripts son la versión
ordenada de los que produjeron los pesos entregados; al repetirlos, las cifras pueden variar un poco.
