"""Motor de inferencia: une lectura, red, umbral y control de dominio."""
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import lectura, red as R

CARPETA = Path(__file__).resolve().parent.parent / "modelo"


@dataclass
class Resultado:
    id: str
    indice: float             # 0 a 1; 0,5 es el corte de alerta
    sospechoso: bool
    umbral: float
    poblacion: str            # adulto o pediatrico
    prioridad: str            # Alta, Media, Baja o No evaluable
    fuera_dominio: bool
    distancia: float
    mapa: np.ndarray
    pixeles: np.ndarray
    formato: str
    eliminados: list
    ms_lectura: float
    ms_inferencia: float
    nombre: str = ""          # solo en memoria, para mostrarlo en pantalla
    criterio: str | None = None

    @property
    def etiqueta(self):
        if self.fuera_dominio:
            return "Imagen fuera de rango"
        return "Hallazgo sospechoso" if self.sospechoso else "Sin hallazgo sospechoso"

    @property
    def zona(self):
        return R.zona_principal(self.mapa)


class Motor:
    def __init__(self, carpeta: Path = CARPETA):
        self.info = json.loads((carpeta / "metricas.json").read_text(encoding="utf-8"))
        pesos = torch.load(carpeta / "radia_fp16.pt", map_location="cpu", weights_only=True)
        self.red = R.crear_red()
        self.red.load_state_dict({k: v.float() if v.is_floating_point() else v
                                  for k, v in pesos.items()})
        self.red.eval()
        self.dom = dict(np.load(carpeta / "dominio.npz"))

    def _distancia(self, v: np.ndarray) -> float:
        """Qué tan distinta es la imagen de las radiografías de entrenamiento (1 = límite)."""
        z = v - self.dom["media"]
        p = z @ self.dom["ejes"]
        d = np.sqrt((p ** 2 / self.dom["var"]).mean())
        resto = np.linalg.norm(z - self.dom["ejes"] @ p)
        return float(max(d / self.dom["lim_d"], resto / self.dom["lim_r"]))

    def analizar(self, datos: bytes, poblacion: str = "adulto") -> Resultado:
        """poblacion: "adulto" o "pediatrico". Cada una tiene su calibración y su umbral."""
        pob = self.info["poblaciones"][poblacion]
        t0 = time.perf_counter()
        rx = lectura.leer(datos)
        t1 = time.perf_counter()
        x = R.a_tensor(R.preprocesar(rx.pixeles)[None])
        logit, mapa, v = R.grad_cam_pp(self.red, x)
        a, b = pob["calibracion"]
        p = float(1 / (1 + np.exp(-(a * logit + b))))
        dist = self._distancia(v)
        fuera = dist > 1 or rx.saturacion > 12
        t2 = time.perf_counter()
        return Resultado(
            id="RX-" + uuid.uuid4().hex[:6].upper(),
            indice=p, sospechoso=p >= pob["umbral"], umbral=pob["umbral"], poblacion=poblacion,
            prioridad="No evaluable" if fuera else "Alta" if p >= pob["umbral_alta"] else "Media" if p >= pob["umbral"] else "Baja",
            fuera_dominio=fuera, distancia=dist, mapa=mapa,
            pixeles=rx.pixeles, formato=rx.formato, eliminados=rx.eliminados,
            ms_lectura=(t1 - t0) * 1000, ms_inferencia=(t2 - t1) * 1000)
