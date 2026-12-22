"""Bitácora de uso en SQLite, sin imágenes ni datos del paciente."""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RUTA = Path(__file__).resolve().parent.parent / "registros" / "bitacora.db"
ESQUEMA = """CREATE TABLE IF NOT EXISTS analisis(
  id TEXT PRIMARY KEY, fecha TEXT, origen TEXT, poblacion TEXT, formato TEXT, ancho INT, alto INT,
  indice REAL, umbral REAL, resultado TEXT, prioridad TEXT, fuera_dominio INT,
  ms_lectura REAL, ms_inferencia REAL, campos_eliminados INT, estado TEXT, criterio_medico TEXT)"""


def _con(ruta):
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(ruta, timeout=10)
    c.execute(ESQUEMA)
    return c


def guardar(r, origen, ruta=RUTA):
    h, w = r.pixeles.shape
    fila = (r.id, datetime.now(timezone.utc).isoformat(timespec="seconds"), origen, r.poblacion, r.formato, w, h,
            round(r.indice, 4), r.umbral, r.etiqueta, r.prioridad, int(r.fuera_dominio),
            round(r.ms_lectura, 1), round(r.ms_inferencia, 1), len(r.eliminados), "ok", None)
    with closing(_con(ruta)) as c, c:
        c.execute(f"INSERT INTO analisis VALUES({','.join('?' * len(fila))})", fila)


def guardar_error(id_, origen, ruta=RUTA):
    with closing(_con(ruta)) as c, c:
        c.execute("INSERT INTO analisis(id, fecha, origen, estado) VALUES(?,?,?,'error')",
                  (id_, datetime.now(timezone.utc).isoformat(timespec="seconds"), origen))


def anotar_criterio(id_, criterio, ruta=RUTA):
    with closing(_con(ruta)) as c, c:
        c.execute("UPDATE analisis SET criterio_medico=? WHERE id=?", (criterio, id_))


def leer(ruta=RUTA) -> pd.DataFrame:
    with closing(_con(ruta)) as c:
        return pd.read_sql("SELECT * FROM analisis ORDER BY fecha DESC", c)


def indicadores(df: pd.DataFrame) -> dict:
    """KPI calculados solo con lo registrado. None = todavía no hay datos."""
    ok = df[df.estado == "ok"]
    k = {"n": len(ok), "latencia_s": None, "exactitud": None, "sensibilidad": None,
         "revisados": 0, "exito": None, "fuera_dominio": None}
    if len(df):
        k["exito"] = 100 * len(ok) / len(df)
    if len(ok):
        k["latencia_s"] = float((ok.ms_lectura + ok.ms_inferencia).mean() / 1000)
        k["fuera_dominio"] = 100 * float(ok.fuera_dominio.mean())
    rev = ok[ok.criterio_medico.notna() & (ok.fuera_dominio == 0)]
    if len(rev):
        real, pred = rev.criterio_medico == "sospechoso", rev.resultado == "Hallazgo sospechoso"
        k["revisados"] = len(rev)
        k["exactitud"] = 100 * float((real == pred).mean())
        if real.any():
            k["sensibilidad"] = 100 * float(pred[real].mean())
    return k
