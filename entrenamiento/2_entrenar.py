"""Entrena EfficientNet-Lite0 (transfer learning desde ImageNet) en CPU o GPU.

Uso: python entrenamiento/2_entrenar.py v1 4   -> desde ImageNet, solo placas pediátricas
     python entrenamiento/2_entrenar.py v2 9   -> continúa desde v1 y suma adultos (versión final)

En v2 cada época toma la misma cantidad de placas por población, clase y vista
(AP/PA). Los pesos finales son un promedio móvil, no la mejor época.
Requiere datos/adulto_meta.csv con las columnas index, y, split, vista, que se
obtiene cruzando los nombres de archivo con Data_Entry_2017_v2020.csv del NIH.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radia.red import ENTRADA as S, a_tensor, crear_red  # noqa: E402

version, epocas = sys.argv[1], int(sys.argv[2])
D = Path("datos")
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
rng = np.random.RandomState(42)
cv2.setNumThreads(1)
X = np.load(D / "X.npy", mmap_mode="r")
d = pd.read_csv(D / "split.csv")
tr = d[d.split == "train"]
grupos = [(tr.index[(tr.fuente == "pediatrico") & (tr.y == y)].values, .25) for y in (0, 1)]
if version == "v1":
    N = 4608
    grupos = [(g, .5) for g, _ in grupos]
else:
    N = 2432
    ad = pd.read_csv(D / "adulto_meta.csv", index_col=0)
    ad = ad[ad.split == "train"]
    grupos += [(ad.index[(ad.y == y) & (ad.vista == v)].values, .125) for y in (0, 1) for v in ("AP", "PA")]


def epoca_balanceada():
    partes = []
    for g, q in grupos:
        k = round(q * N)
        partes.append(np.concatenate([rng.permutation(g) for _ in range(k // len(g) + 1)])[:k])
    return rng.permutation(np.concatenate(partes))


red = crear_red()
if version == "v1":
    # ImageNet: el .pth viene en el paquete efficientnet_lite0_pytorch_model
    pre = torch.load(D / "lite0.pth", weights_only=True)
    red.load_state_dict({k: v for k, v in pre.items() if not k.startswith("_fc")}, strict=False)
else:
    red.load_state_dict(torch.load(D / "v1.pth", weights_only=True))
red = red.to(dev, memory_format=torch.channels_last)


def aumentar(g):
    """Rotación, escala, desplazamiento, desenfoque, contraste y oclusión.
    Sin espejo horizontal: cambiaría el corazón de lado."""
    ang, esc = rng.uniform(-10, 10), rng.uniform(.88, 1.12) * S / 256 * 1.06
    M = cv2.getRotationMatrix2D((128, 128), ang, esc)
    M[:, 2] += S / 2 - 128 + rng.uniform(-12, 12, 2)
    o = cv2.warpAffine(g, M, (S, S))
    if rng.rand() < .3:
        o = cv2.GaussianBlur(o, (0, 0), rng.uniform(.5, 1.3))
    t = np.arange(256) / 255.
    t = np.clip((t ** rng.uniform(.7, 1.4) - .5) * rng.uniform(.75, 1.3) + .5 + rng.uniform(-.1, .1), 0, 1)
    o = cv2.LUT(o, (t * 255).astype(np.uint8))
    if rng.rand() < .25:
        x, y = rng.randint(0, S - 40, 2)
        o[y:y + 40, x:x + 40] = rng.randint(0, 120)
    return o


def tensor(lote):
    return a_tensor(lote, por_imagen=version != "v1").to(dev, memory_format=torch.channels_last)


@torch.no_grad()
def predecir(ix):
    red.eval()
    return torch.cat([red(tensor(X[ix[i:i + 64]]))[:, 0].cpu() for i in range(0, len(ix), 64)]).numpy()


B = 32
n = N // B
opt = torch.optim.AdamW(red.parameters(), 3e-4, weight_decay=.05)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4 if version == "v1" else 3e-4,
                                          total_steps=n * epocas, pct_start=.2)
media = {k: v.clone() for k, v in red.state_dict().items()}


@torch.no_grad()
def actualizar_media():
    for k, v in red.state_dict().items():
        media[k].lerp_(v, .01) if v.is_floating_point() else media[k].copy_(v)


va = d[d.split == "val"].index.values
log = []
for e in range(epocas):
    t0, perdida = time.time(), 0.
    red.train()
    ix = epoca_balanceada()
    for i in range(n):
        j = ix[i * B:(i + 1) * B]
        y = torch.tensor(d.y.values[j]).float().to(dev) * .94 + .03       # suavizado de etiquetas
        l = F.binary_cross_entropy_with_logits(red(tensor(np.stack([aumentar(X[k]) for k in j])))[:, 0], y)
        opt.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(red.parameters(), 2.)
        opt.step()
        sch.step()
        actualizar_media()
        perdida += l.item()
    actual = {k: v.clone() for k, v in red.state_dict().items()}
    red.load_state_dict(media)
    p, q = predecir(va), d.loc[va]
    log.append({"epoca": e + 1, "loss": perdida / n, "seg": time.time() - t0,
                **{"auc_" + s: roc_auc_score(q.y[q.fuente == s], p[(q.fuente == s).values])
                   for s in ("pediatrico", "adulto")}})
    print(log[-1], flush=True)
    torch.save(red.state_dict(), D / f"{version}.pth")
    if e < epocas - 1:
        red.load_state_dict(actual)
(D / f"{version}_log.json").write_text(json.dumps(log, indent=1))
o = d[d.split.isin(["val", "test"])].copy()
o["logit"] = predecir(o.index.values)
o.to_csv(D / f"{version}_pred.csv", index=False)
