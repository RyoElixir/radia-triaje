"""Calibra, elige el corte de alerta en validación, evalúa en test y exporta el modelo.

Uso: python entrenamiento/3_evaluar.py
El umbral se elige solo con validación. Test se usa únicamente para informar.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radia.red import a_tensor, crear_red, grad_cam_pp  # noqa: E402

D, M = Path("datos"), Path("modelo")
META_SENS = 90.0           # KPI-02 del proyecto
p = pd.read_csv(D / "v2_pred.csv", index_col=None)
p.index = pd.read_csv(D / "split.csv").query("split in ['val', 'test']").index
v, t = p[p.split == "val"], p[p.split == "test"]

POB = {}
for f, q in v.groupby("fuente"):
    pos, neg = np.sort(q.logit[q.y == 1].values), q.logit[q.y == 0].values
    # Corte: el logit más alto que mantiene la meta de sensibilidad en validación
    k = max(k for k in range(len(pos)) if 100 * (pos >= pos[k]).mean() >= META_SENS)
    # Pendiente de Platt, con igual peso para normales y neumonías
    a = float(LogisticRegression(C=1e6, class_weight="balanced").fit(q[["logit"]], q.y).coef_[0, 0])
    # Índice de sospecha: 50 equivale siempre al corte de alerta de esa población
    b = -a * float(pos[k] - 1e-4)
    # Prioridad alta: a lo más 5% de las placas normales de validación
    alta = float(1 / (1 + np.exp(-(a * np.quantile(neg, .95) + b))))
    POB[f] = {"calibracion": [a, b], "umbral": 0.5, "umbral_alta": round(max(.6, alta), 2)}


def prob(q, logit=None):
    a, b = POB[q.fuente.iloc[0]]["calibracion"]
    return 1 / (1 + np.exp(-(a * (q.logit if logit is None else logit) + b)))


def wilson(k, n, z=1.96):
    c, r = k / n, z * np.sqrt(k / n * (1 - k / n) / n + z * z / 4 / n / n)
    return [round(100 * (c + z * z / 2 / n + s * r) / (1 + z * z / n), 1) for s in (-1, 1)]


def medir(q, defecto=False):
    s, y = (q.logit >= 0) if defecto else (prob(q) >= .5), q.y == 1
    vp, fn, fp, vn = (int(x.sum()) for x in (s & y, ~s & y, s & ~y, ~s & ~y))
    n = len(q)
    return {"n": n, "vp": vp, "fn": fn, "fp": fp, "vn": vn, "exactitud": round(100 * (vp + vn) / n, 1),
            "sensibilidad": round(100 * vp / (vp + fn), 1), "ic_sensibilidad": wilson(vp, vp + fn),
            "especificidad": round(100 * vn / (vn + fp), 1), "auc": round(roc_auc_score(q.y, q.logit), 3)}


res = {"version": "v2", "poblaciones": POB,
       "test": {f: medir(q) for f, q in t.groupby("fuente")},
       "test_corte_por_defecto": {f: medir(q, True) for f, q in t.groupby("fuente")},
       "val": {f: medir(q) for f, q in v.groupby("fuente")}}

# Control de atajos en adultos: normales y neumonías del mismo rango de pacientes, y por vista
m = pd.read_csv(D / "adulto_meta.csv", index_col=0)
ad = t[t.fuente == "adulto"].join(m[["pid", "vista", "edad"]])
nor = ad[ad.y == 0].pid
par = ad[ad.pid.between(nor.min(), nor.max())]
res["control_adultos"] = {
    "mismo_periodo": {"n": len(par), "auc": round(roc_auc_score(par.y, par.logit), 3)},
    **{f"vista_{k}": {"n": len(q), "auc": round(roc_auc_score(q.y, q.logit), 3)} for k, q in ad.groupby("vista")}}
v1 = pd.read_csv(D / "v1_pred.csv")
res["v1_auc_test"] = {f: round(roc_auc_score(q.y, q.logit), 3) for f, q in v1[v1.split == "test"].groupby("fuente")}

# Exportación FP16
red = crear_red()
sd = torch.load(D / "v2.pth", weights_only=True)
torch.save({k: x.half() if x.is_floating_point() else x for k, x in sd.items()}, M / "radia_fp16.pt")
f32 = os.path.getsize(D / "v2.pth")
f16 = os.path.getsize(M / "radia_fp16.pt")
red.load_state_dict({k: x.float() if x.is_floating_point() else x
                     for k, x in torch.load(M / "radia_fp16.pt", weights_only=True).items()})
red.eval()
X = np.load(D / "X.npy", mmap_mode="r")


@torch.no_grad()
def rasgos(ix):
    V = [red._avg_pooling(red.extract_features(a_tensor(X[ix[i:i + 64]]))).flatten(1) for i in range(0, len(ix), 64)]
    return torch.cat(V)


Vt = rasgos(t.index.values)
with torch.no_grad():
    l16 = red._fc(Vt)[:, 0].numpy()
res["fp16"] = {"mb_fp32": round(f32 / 1e6, 1), "mb_fp16": round(f16 / 1e6, 1),
               "reduccion_pct": round(100 * (1 - f16 / f32), 1),
               "cambios_de_resultado": int(sum(
                   ((prob(q, l16[(t.fuente == f).values]) >= POB[f]["umbral"]) != (prob(q) >= POB[f]["umbral"])).sum()
                   for f, q in t.groupby("fuente")))}

# Control de dominio: distancia a las placas de entrenamiento en el espacio de la red
s = pd.read_csv(D / "split.csv")
tr = np.concatenate([g.sample(min(500, len(g)), random_state=0).index.values
                     for _, g in s[s.split == "train"].groupby(["fuente", "y"])])
Z = rasgos(tr).numpy()
med = Z.mean(0)
U, S, W = np.linalg.svd(Z - med, full_matrices=False)
E, var = W[:48].T, S[:48] ** 2 / len(Z)


def dist(V):
    z = V - med
    q = z @ E
    return np.sqrt((q ** 2 / var).mean(1)), np.linalg.norm(z - q @ E.T, axis=1)


dv, rv = dist(rasgos(v.index.values).numpy())
ld, lr_ = np.quantile(dv, .995) * 1.1, np.quantile(rv, .995) * 1.1
np.savez(M / "dominio.npz", media=med.astype("f4"), ejes=E.astype("f4"), var=var.astype("f4"), lim_d=ld, lim_r=lr_)
dt, rt = dist(Vt.numpy())
res["dominio"] = {"test_marcado_pct": round(100 * float(((dt > ld) | (rt > lr_)).mean()), 2)}

ts = []
for i in t.index[:60]:
    x = time.perf_counter()
    grad_cam_pp(red, a_tensor(X[i:i + 1]))
    ts.append(time.perf_counter() - x)
res["latencia_ms"] = {"mediana": round(1000 * float(np.median(ts))), "p95": round(1000 * float(np.quantile(ts, .95)))}
viejo = json.loads((M / "metricas.json").read_text(encoding="utf-8")) if (M / "metricas.json").exists() else {}
res.update({k: viejo[k] for k in ("limites", "ficha") if k in viejo})
(M / "metricas.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: x for k, x in res.items() if k not in ("limites", "ficha")}, indent=1))
