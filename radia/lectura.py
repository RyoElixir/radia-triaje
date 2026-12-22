"""Lectura y anonimización en memoria.

La imagen nunca se escribe en disco. De un DICOM solo se conserva la matriz de
píxeles; de un JPG/PNG se descartan los metadatos EXIF. El nombre del archivo
tampoco se registra, porque suele contener el nombre o RUT del paciente.
"""
import io
from dataclasses import dataclass, field

import numpy as np
import pydicom
from PIL import Image, ImageOps

# Etiquetas DICOM que identifican a la persona o al centro
ETIQUETAS_SENSIBLES = {
    "PatientName": "Nombre del paciente",
    "PatientID": "RUT / ID del paciente",
    "PatientBirthDate": "Fecha de nacimiento",
    "PatientAddress": "Dirección",
    "PatientTelephoneNumbers": "Teléfono",
    "OtherPatientIDs": "Otros identificadores",
    "PatientMotherBirthName": "Apellido materno",
    "AccessionNumber": "Número de atención",
    "InstitutionName": "Institución",
    "InstitutionAddress": "Dirección de la institución",
    "ReferringPhysicianName": "Médico solicitante",
    "PerformingPhysicianName": "Médico ejecutor",
    "OperatorsName": "Operador",
    "StudyInstanceUID": "UID del estudio",
}
MAX_PIXELES = 60_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELES


class ArchivoInvalido(ValueError):
    """El archivo no se puede analizar. El mensaje se muestra al usuario."""


@dataclass
class Radiografia:
    pixeles: np.ndarray              # uint8, escala de grises
    formato: str
    eliminados: list = field(default_factory=list)   # nombres de campos, nunca valores
    saturacion: float = 0.0          # 0 = gris puro; alto = foto a color


def _es_dicom(datos: bytes) -> bool:
    return len(datos) > 132 and datos[128:132] == b"DICM"


def _leer_dicom(datos: bytes) -> Radiografia:
    ds = pydicom.dcmread(io.BytesIO(datos))
    eliminados = [nombre for tag, nombre in ETIQUETAS_SENSIBLES.items()
                  if str(ds.get(tag, "") or "").strip()]
    if ds.get("Rows", 0) * ds.get("Columns", 0) > MAX_PIXELES:
        raise ArchivoInvalido("La imagen es demasiado grande para analizarla.")
    a = ds.pixel_array.astype(np.float32)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        a = a[..., :3].mean(-1)
    elif a.ndim == 3:
        a = a[0]
    a = a * float(ds.get("RescaleSlope", 1) or 1) + float(ds.get("RescaleIntercept", 0) or 0)
    lo, hi = np.percentile(a, (0.5, 99.5))
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    if ds.get("PhotometricInterpretation") == "MONOCHROME1":
        a = 1 - a
    return Radiografia((a * 255).astype(np.uint8), "DICOM", eliminados)


def _leer_imagen(datos: bytes) -> Radiografia:
    im = Image.open(io.BytesIO(datos))
    formato = im.format or "imagen"
    eliminados = ["Metadatos EXIF"] if len(im.getexif()) else []
    if im.mode.startswith("I"):                       # PNG de 16 bits
        a = np.asarray(im).astype(np.float32)
        lo, hi = np.percentile(a, (0.5, 99.5))
        a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
        return Radiografia((a * 255).astype(np.uint8), formato, eliminados)
    im = ImageOps.exif_transpose(im).convert("RGB")
    rgb = np.asarray(im)
    muestra = rgb[::8, ::8].astype(np.int16)
    sat = float((muestra.max(-1) - muestra.min(-1)).mean())
    return Radiografia(np.asarray(im.convert("L")), formato, eliminados, sat)


def leer(datos: bytes) -> Radiografia:
    try:
        r = _leer_dicom(datos) if _es_dicom(datos) else _leer_imagen(datos)
    except ArchivoInvalido:
        raise
    except Exception as e:
        raise ArchivoInvalido(
            "No se pudo leer el archivo. Usa una radiografía en JPG, PNG o DICOM (.dcm).") from e
    if min(r.pixeles.shape) < 128:
        raise ArchivoInvalido("La imagen es muy pequeña: se necesitan al menos 128 × 128 píxeles.")
    return r
