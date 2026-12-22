"""Informe de triaje de una página en PDF."""
import io
from datetime import datetime

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

from .red import superponer

AZUL, GRIS = HexColor("#0B2545"), HexColor("#4A5A6E")


def coma(v):
    return f"{v:.1f}".replace(".", ",")


def _foto(c, img, x, y, w, h, titulo):
    c.setFillColor(HexColor("#05101F"))
    c.rect(x, y, w, h, stroke=0, fill=1)
    esc = min(w / img.width, h / img.height)
    iw, ih = img.width * esc, img.height * esc
    c.drawImage(ImageReader(img), x + (w - iw) / 2, y + (h - ih) / 2, iw, ih)
    c.setFillColor(GRIS)
    c.setFont("Helvetica", 9)
    c.drawString(x, y - 13, titulo)


def generar_pdf(r, info) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setTitle(f"Informe de triaje {r.id}")
    W, H = letter
    c.setFillColor(AZUL)
    c.rect(0, H - 74, W, 74, stroke=0, fill=1)
    c.setFillColor(HexColor("#FFFFFF"))
    c.setFont("Helvetica-Bold", 20)
    c.drawString(48, H - 40, "RadIA")
    c.setFont("Helvetica", 10)
    c.drawString(48, H - 57, "Copiloto visual de triaje. Prototipo académico, no es un dispositivo médico.")
    c.setFillColor(AZUL)
    c.setFont("Helvetica-Bold", 17)
    c.drawString(48, H - 112, r.etiqueta)
    c.setFillColor(GRIS)
    c.setFont("Helvetica", 11)
    c.drawString(48, H - 131, "Sin resultado" if r.fuera_dominio else
                 f"Prioridad {r.prioridad.lower()}  |  Índice de sospecha {r.indice * 100:.0f} de 100 "
                 f"(alerta desde {r.umbral * 100:.0f})")
    c.drawString(48, H - 148, f"Caso {r.id}  |  {datetime.now():%d-%m-%Y %H:%M}  |  Modelo {info['version']}")
    placa = Image.fromarray(r.pixeles)
    placa.thumbnail((900, 900))
    _foto(c, placa, 48, H - 420, 250, 250, "Radiografía")
    _foto(c, Image.fromarray(superponer(r.pixeles, r.mapa)), 314, H - 420, 250, 250, "Mapa Grad-CAM++")
    partes = []
    if r.sospechoso and not r.fuera_dominio:
        partes.append(f"<b>Dónde mirar primero.</b> La activación se concentra en la {r.zona}.")
    if r.fuera_dominio:
        partes.append("<b>Imagen fuera de rango.</b> Se parece poco a las radiografías con que se entrenó "
                      "el modelo. No uses este resultado.")
    t = info["test"][r.poblacion]
    quien = "adultos" if r.poblacion == "adulto" else "niños de 1 a 5 años"
    partes += [
        "<b>Cómo leer este informe.</b> El modelo ordena la revisión; no diagnostica. El mapa muestra qué "
        "zonas pesaron en la respuesta, no delimita una lesión. Un resultado sin hallazgo no descarta enfermedad.",
        f"<b>Desempeño medido en {quien}.</b> Sensibilidad {coma(t['sensibilidad'])}% y especificidad "
        f"{coma(t['especificidad'])}% en {t['n']} placas de prueba.",
        "<b>Privacidad.</b> La imagen se procesó en memoria y no fue almacenada. Este informe no contiene "
        "datos del paciente salvo que estén impresos en la propia placa."]
    y = H - 460
    st = ParagraphStyle("t", fontName="Helvetica", fontSize=10.5, leading=15, textColor=HexColor("#1C2B3D"))
    for t in partes:
        p = Paragraph(t, st)
        _, h = p.wrap(W - 96, 400)
        p.drawOn(c, 48, y - h)
        y -= h + 10
    c.save()
    return buf.getvalue()
