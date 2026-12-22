"""Arquitectura, preprocesamiento y Grad-CAM++."""
import cv2
import numpy as np
import torch
import torch.nn as nn
from efficientnet_lite_pytorch import EfficientNet

LADO = 256       # tamaño al que se normaliza la placa
ENTRADA = 224    # recorte central que ve la red
_M = (LADO - ENTRADA) // 2


def crear_red() -> nn.Module:
    red = EfficientNet.from_name("efficientnet-lite0")
    red._dropout = nn.Dropout(0.3)
    red._fc = nn.Linear(1280, 1)
    return red


def preprocesar(gris: np.ndarray) -> np.ndarray:
    """Escala a 256 × 256 y aplica CLAHE (igual que en el entrenamiento)."""
    g = cv2.resize(gris, (LADO, LADO), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def a_tensor(lote: np.ndarray, por_imagen: bool = True) -> torch.Tensor:
    """(N, 256, 256) uint8 -> (N, 3, 224, 224).

    Cada placa se estandariza con su propia media y desviación. Así el brillo
    global, que depende del equipo de rayos X, no sirve como pista.
    """
    if lote.shape[-1] != ENTRADA:
        lote = lote[:, _M:-_M, _M:-_M]
    t = torch.from_numpy(np.ascontiguousarray(lote)).float()
    if por_imagen:
        t = (t - t.mean((1, 2), keepdim=True)) / t.std((1, 2), keepdim=True).clamp_min(1.0)
    else:
        t = (t / 255 - 0.5) / 0.25
    return t[:, None].repeat(1, 3, 1, 1)


def grad_cam_pp(red: nn.Module, x: torch.Tensor):
    """Devuelve (logit, mapa 7×7 en [0, 1], vector de características).

    Grad-CAM++ (Chattopadhay et al., 2018) sobre la última capa convolucional:
        alfa = g² / (2 g² + suma(A) g³),  peso = suma(alfa · ReLU(g)),
        mapa = ReLU(suma(peso · A))
    donde A son los mapas de activación y g el gradiente del logit.
    """
    red.eval()
    with torch.enable_grad():
        A = red.extract_features(x).detach().requires_grad_(True)
        v = red._avg_pooling(A).flatten(1)
        logit = red._fc(v)[:, 0]
        g, = torch.autograd.grad(logit.sum(), A)
    A = A.detach()
    g2, g3 = g ** 2, g ** 3
    den = 2 * g2 + A.sum((2, 3), keepdim=True) * g3
    alfa = g2 / torch.where(den.abs() > 1e-12, den, torch.ones_like(den))
    peso = (alfa * torch.relu(g)).sum((2, 3), keepdim=True)
    mapa = torch.relu((peso * A).sum(1))[0]
    mapa = mapa / mapa.max().clamp_min(1e-12)
    return float(logit.detach()), mapa.numpy(), v.detach().numpy()[0]


def superponer(gris: np.ndarray, mapa: np.ndarray, opacidad: float = 0.5,
               lado_max: int = 900) -> np.ndarray:
    """Pinta el mapa sobre la placa original. Lo poco activo queda transparente."""
    esc = min(1.0, lado_max / max(gris.shape))
    base = cv2.resize(gris, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
    h, w = base.shape
    # El mapa corresponde solo al recorte central: se ubica en su lugar real
    m = cv2.resize(mapa.astype(np.float32), (ENTRADA, ENTRADA), interpolation=cv2.INTER_CUBIC)
    # y se desvanece hacia el borde, que la red no ve
    lienzo = cv2.copyMakeBorder(np.clip(m, 0, 1), _M, _M, _M, _M, cv2.BORDER_REPLICATE)
    e = np.minimum(1, np.minimum(np.arange(LADO), np.arange(LADO)[::-1]) / (2.0 * _M)).astype(np.float32)
    lienzo *= e[:, None] * e[None]
    lienzo = np.clip(cv2.resize(lienzo, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
    color = cv2.applyColorMap((lienzo * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    a = (np.clip((lienzo - 0.25) / 0.45, 0, 1) * opacidad)[..., None]
    return (base[..., None] * (1 - a) + color * a).astype(np.uint8)


def zona_principal(mapa: np.ndarray) -> str:
    """Describe dónde se concentra la activación, en orientación de la imagen."""
    f, c = np.unravel_index(int(mapa.argmax()), mapa.shape)
    v = "superior" if f < 2.34 else "media" if f < 4.67 else "inferior"
    if c == mapa.shape[1] // 2:
        return f"zona central {v} de la imagen"
    return f"zona {v} {'izquierda' if c < mapa.shape[1] // 2 else 'derecha'} de la imagen"
