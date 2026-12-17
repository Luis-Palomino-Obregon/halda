"""Halda · Fase 4 · Panel: curva PR, umbrales de uso, importancia y ablacion -> panel.html"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.model_selection import train_test_split

BASE = pathlib.Path(__file__).resolve().parent
met = json.loads((BASE / "evidencia" / "fase_03_modelo" / "metricas.json").read_text(encoding="utf-8"))
abl = json.loads((BASE / "evidencia" / "fase_03_modelo" / "ablacion.json").read_text(encoding="utf-8"))

df = pd.read_csv(next((BASE / "datos").glob("*.csv")))
df["Revenue"] = df["Revenue"].astype(str).str.upper().eq("TRUE").astype(int)
df["Weekend"] = df["Weekend"].astype(str).str.upper().eq("TRUE").astype(int)
df = pd.get_dummies(df, columns=["Month", "VisitorType"], drop_first=True)
X = df.drop(columns=["Revenue"]).values
y = df["Revenue"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=42).fit(Xtr, ytr)
p = m.predict_proba(Xte)[:, 1]

prec, rec, thr = precision_recall_curve(yte, p)
idx = np.linspace(0, len(prec) - 1, 140).astype(int)
pts_p = prec[idx]; pts_r = rec[idx]

W, H, PAD = 560, 240, 34


def px(r):
    return PAD + r * (W - 2 * PAD - 78)


def py(v):
    return H - PAD - v * (H - 2 * PAD)


curva = " ".join(f"{px(r):.0f},{py(v):.0f}" for r, v in zip(pts_r, pts_p))
baseline = (f"<line x1='{px(0):.0f}' y1='{py(yte.mean()):.0f}' x2='{px(1):.0f}' y2='{py(yte.mean()):.0f}'"
            f" stroke='#f0883e' stroke-dasharray='5 4' stroke-width='1.5'/>")
svg = (f"<svg viewBox='0 0 {W} {H}' width='100%' height='{H}'>"
       f"<line x1='{PAD}' y1='{H-PAD}' x2='{W-PAD}' y2='{H-PAD}' stroke='#30363d'/>"
       f"<line x1='{PAD}' y1='{PAD}' x2='{PAD}' y2='{H-PAD}' stroke='#30363d'/>"
       f"{baseline}<polyline points='{curva}' fill='none' stroke='#58a6ff' stroke-width='2.2'/>"
       f"<text x='{W-6}' y='{H-PAD+14}' font-size='9' fill='#6e7681' text-anchor='end'>recall</text>"
       f"<text x='{PAD-6}' y='{PAD-8}' font-size='9' fill='#6e7681' text-anchor='start'>precision</text>"
       f"</svg>")

filas_th = ""
for t in (0.30, 0.50, 0.70, 0.80):
    sel = p >= t
    tp = int(((y_te := yte) & sel).sum()); fp = int((~yte.astype(bool) & sel).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / int(yte.sum()) if yte.sum() else 0.0
    filas_th += (f"<tr><td>{t:.2f}</td><td>{pr:.0%}</td><td>{rc:.0%}</td>"
                 f"<td>{int(sel.sum())}</td><td>{tp}</td><td>{fp}</td></tr>")

imp = met["importancia"]
maximp = max(v for _, v in imp) or 1
barras = "".join(
    f"<div class='r'><div class='n'>{n}</div><div class='bw'><div class='b' style='width:"
    f"{max(0, v)/maximp*100:.0f}%'></div></div><div class='v'>{v:+.4f}</div></div>"
    for n, v in imp)

ab = "".join(f"<tr><td>{a['etiqueta']}</td><td>{a['pr_auc']:.4f}</td><td>{a['roc_auc']:.3f}</td></tr>"
             for a in abl)

html = f"""<!doctype html><html lang="es"><meta charset="utf-8"><title>Halda · compra en sesion</title>
<style>
 body{{margin:0;padding:24px 28px;background:#0d1117;color:#e6edf3;font-family:system-ui,Segoe UI,Roboto,sans-serif}}
 h1{{font-size:20px;margin:0 0 3px}} .sub{{color:#8b949e;font-size:12px;margin-bottom:18px}}
 .kpi{{display:flex;gap:9px;margin-bottom:20px}} .k{{flex:1;background:#161b22;border:1px solid #30363d;border-radius:9px;padding:10px 12px}}
 .k .x{{font-size:20px;font-weight:700;color:#58a6ff}} .k .l{{font-size:10px;color:#8b949e}}
 .cols{{display:flex;gap:22px}} .c1{{flex:1.15}} .c2{{flex:1}}
 .sec{{font-size:10.5px;color:#8b949e;text-transform:uppercase;letter-spacing:.6px;margin:0 0 7px}}
 table{{width:100%;border-collapse:collapse;font-size:11.5px;background:#161b22;border:1px solid #30363d;border-radius:8px;overflow:hidden;margin-bottom:16px}}
 th{{text-align:left;padding:5px 8px;background:#1c2128;color:#8b949e;font-size:10px;text-transform:uppercase}}
 td{{padding:5px 8px;border-top:1px solid #21262d}}
 .r{{display:flex;align-items:center;gap:8px;margin-bottom:4px;font-size:11.5px}}
 .n{{width:150px;color:#c9d1d9}} .bw{{flex:1;background:#161b22;border-radius:4px;height:14px}}
 .b{{height:100%;background:#3fb950;border-radius:4px}} .v{{width:58px;text-align:right;color:#8b949e}}
 .foot{{color:#6e7681;font-size:10.5px;margin-top:10px}}
</style>
<h1>Halda · ¿esta sesión terminará en compra?</h1>
<div class="sub">UCI Online Shoppers Intention · 12 330 sesiones · boosting · split estratificado 80/20 · semilla 42</div>
<div class="kpi">
 <div class="k"><div class="x">{met['n']:,}</div><div class="l">sesiones</div></div>
 <div class="k"><div class="x">{met['prevalencia_test']:.1%}</div><div class="l">compran (test)</div></div>
 <div class="k"><div class="x">{met['boosting']['pr_auc']:.3f}</div><div class="l">PR-AUC (suelo 0.40)</div></div>
 <div class="k"><div class="x">{met['boosting']['roc_auc']:.3f}</div><div class="l">ROC-AUC</div></div>
 <div class="k"><div class="x">{met['boosting']['lift_decil_top']:.2f}x</div><div class="l">lift decil top</div></div>
</div>
<div class="cols">
 <div class="c1">
  <div class="sec">Curva precision-recall (azul) vs prevalencia (naranja)</div>
  {svg}
  <table><tr><th>umbral</th><th>precision</th><th>recall</th><th>predice</th><th>TP</th><th>FP</th></tr>{filas_th}</table>
 </div>
 <div class="c2">
  <div class="sec">Importancia por permutacion (PR-AUC)</div>
  {barras}
  <div class="sec" style="margin-top:14px">Ablacion</div>
  <table><tr><th>variante</th><th>PR-AUC</th><th>ROC</th></tr>{ab}</table>
 </div>
</div>
<div class="foot">Fuente: UCI ML Repository · dataset 468 · Halda 16-dic-2026 · pre-registro en PROBLEMA.md</div>
</html>"""

(BASE / "panel.html").write_text(html, encoding="utf-8")
print("panel.html escrito · PR-AUC", met["boosting"]["pr_auc"], "· curva:", len(pts_r), "puntos")
print("umbral 0.5 -> precision/recall:", {t: (round(float(((p>=t)&yte.astype(bool)).sum()/max(1,(p>=t).sum())),2)) for t in (0.3,0.5,0.7,0.8)})
