"""Pruebas automáticas. Ejecutar: python -m pytest pruebas -q"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from radia import lectura, registro          # noqa: E402
from radia.informe import generar_pdf        # noqa: E402
from radia.motor import Motor                # noqa: E402

EJEMPLOS = sorted((RAIZ / "ejemplos").glob("*/*.*g"))


@pytest.fixture(scope="session")
def motor():
    return Motor()


def crear_dicom(px, foto="MONOCHROME2"):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.PatientName, ds.PatientID, ds.PatientBirthDate = "PRUEBA^FICTICIA", "11111111-1", "19800101"
    ds.Rows, ds.Columns = px.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, foto
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = (px.astype(np.uint16) * 16).tobytes()
    b = io.BytesIO()
    ds.save_as(b, enforce_file_format=True)
    return b.getvalue()


@pytest.mark.parametrize("ruta", EJEMPLOS, ids=lambda p: p.stem)
def test_ejemplos(motor, ruta):
    r = motor.analizar(ruta.read_bytes(), ruta.parent.name)
    assert 0 <= r.indice <= 1 and r.mapa.shape == (7, 7) and np.isfinite(r.mapa).all()
    assert not r.fuera_dominio
    assert (r.ms_lectura + r.ms_inferencia) < 10_000        # KPI-03


def test_dicom_anonimiza_y_coincide_con_jpg(motor):
    px = np.asarray(Image.open(EJEMPLOS[0]).convert("L"))
    a, b = motor.analizar(crear_dicom(px)), motor.analizar(crear_dicom(255 - px, "MONOCHROME1"))
    ref = motor.analizar(EJEMPLOS[0].read_bytes())
    assert {"Nombre del paciente", "RUT / ID del paciente", "Fecha de nacimiento"} <= set(a.eliminados)
    assert abs(a.indice - ref.indice) < 0.12
    assert abs(a.indice - b.indice) < 0.05
    assert "FICTICIA" not in repr(a) and b"FICTICIA" not in generar_pdf(a, motor.info)


def test_bitacora_sin_datos_personales(motor, tmp_path):
    r = motor.analizar(crear_dicom(np.asarray(Image.open(EJEMPLOS[0]).convert("L"))))
    db = tmp_path / "b.db"
    registro.guardar(r, "prueba", db)
    registro.anotar_criterio(r.id, "sospechoso" if r.sospechoso else "normal", db)
    assert b"FICTICIA" not in db.read_bytes() and b"11111111" not in db.read_bytes()
    k = registro.indicadores(registro.leer(db))
    assert k["exactitud"] == 100 and k["n"] == 1


def test_indicadores_vacios(tmp_path):
    k = registro.indicadores(registro.leer(tmp_path / "v.db"))
    assert k["exactitud"] is None and k["latencia_s"] is None


def test_foto_a_color_fuera_de_dominio(motor):
    rng = np.random.default_rng(0)
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (400, 400, 3), np.uint8)).save(b, "PNG")
    assert motor.analizar(b.getvalue()).fuera_dominio


@pytest.mark.parametrize("datos", [b"", b"hola", b"\0" * 128 + b"DICM" + b"basura"])
def test_archivo_invalido(datos):
    with pytest.raises(lectura.ArchivoInvalido):
        lectura.leer(datos)
