"""Halda · ablacion: cuanto aporta cada bloque y que pasa SIN PageValues."""
import json, pathlib
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

df = pd.read_csv(next(pathlib.Path("datos").glob("*.csv")))
df["Revenue"] = df["Revenue"].astype(str).str.upper().eq("TRUE").astype(int)
df["Weekend"] = df["Weekend"].astype(str).str.upper().eq("TRUE").astype(int)
df = pd.get_dummies(df, columns=["Month", "VisitorType"], drop_first=True)
y = df["Revenue"].values; X = df.drop(columns=["Revenue"])

def corrida(cols, etiqueta, sin_dup=False):
    d = df if not sin_dup else df.drop_duplicates()
    Xa = d[cols].values; ya = d["Revenue"].values
    Xtr, Xte, ytr, yte = train_test_split(Xa, ya, test_size=0.2, random_state=42, stratify=ya)
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=42).fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    r = {"etiqueta": etiqueta, "n": len(d), "pr_auc": round(average_precision_score(yte, p), 4),
         "roc_auc": round(roc_auc_score(yte, p), 3)}
    print(f"  {etiqueta:34s} PR-AUC {r['pr_auc']:.4f}  ROC {r['roc_auc']:.3f}")
    return r

todas = [c for c in X.columns]
sin_pv = [c for c in todas if c != "PageValues"]
print("ABLACION (test 20%, semilla 42)")
res = [corrida(todas, "todas las columnas"),
       corrida(["PageValues"], "SOLO PageValues"),
       corrida(sin_pv, "SIN PageValues"),
       corrida(todas, "todas, sin duplicados", sin_dup=True)]
pathlib.Path("evidencia/fase_03_modelo/ablacion.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
