"""Prepara los datos: escala a 256 × 256, aplica CLAHE y separa por paciente.

Uso: python entrenamiento/1_preparar_datos.py CARPETA_PEDIATRICA CARPETA_ADULTOS

CARPETA_PEDIATRICA  contiene train/, val/ y test/ con NORMAL/ y PNEUMONIA/
CARPETA_ADULTOS     contiene No_findings/ y Pneumonia/
"""
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radia.red import preprocesar  # noqa: E402

ped, adu = Path(sys.argv[1]), Path(sys.argv[2])
sal = Path("datos")
sal.mkdir(exist_ok=True)
filas = []
for p in sorted(ped.glob("*/*/*.jp*g")):
    parte, clase, f = p.parts[-3:]
    m = re.match(r"person(\d+)_", f)
    g = "P" + m[1] if m else "N" + re.sub(r"-\d+\.jpeg$", "", f)
    # En test/ la numeración de pacientes parte de cero: se marca aparte
    filas.append((str(p), "pediatrico", parte, int(clase == "PNEUMONIA"), ("T" if parte == "test" else "") + g))
for clase in ("No_findings", "Pneumonia"):
    for p in sorted((adu / clase).iterdir()):
        filas.append((str(p), "adulto", "nih", int(clase == "Pneumonia"), "H" + p.name.split("_")[0]))
d = pd.DataFrame(filas, columns=["path", "fuente", "orig", "y", "paciente"])
cv2.setNumThreads(1)
with ThreadPoolExecutor() as e:
    X = np.stack(list(e.map(lambda p: preprocesar(cv2.imread(p, cv2.IMREAD_GRAYSCALE)), d.path)))
np.save(sal / "X.npy", X)

r = np.random.RandomState(42)
d["split"] = ""
k = d.fuente == "pediatrico"
d.loc[k & (d.orig == "test"), "split"] = "test"      # test oficial, intacto


def repartir(mascara, partes):
    g = np.array(sorted(d[mascara].paciente.unique()))
    r.shuffle(g)
    a = 0
    for nombre, q in partes:
        b = a + int(round(q * len(g)))
        d.loc[mascara & d.paciente.isin(g[a:b]), "split"] = nombre
        a = b


repartir(k & (d.orig != "test"), [("val", .12), ("train", .89)])
repartir(~k, [("test", .30), ("val", .15), ("train", .56)])
assert (d.groupby("paciente").split.nunique() == 1).all(), "Hay pacientes en más de una partición"
d.to_csv(sal / "split.csv", index=False)
print(d.groupby(["fuente", "split", "y"]).size())
