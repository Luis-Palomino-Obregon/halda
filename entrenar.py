"""Halda · Fases 2-3 · limpieza, split, linea base y modelo con evaluacion honesta.

Metrica principal pre-registrada: PR-AUC (average precision).
Bandas: sin modelo ~0.155 · suelo 0.40 · logro fuerte 0.55.
"""
from __future__ import annotations

import json
import pathlib
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = pathlib.Path(__file__).resolve().parent
CSV = next((BASE / "datos").glob("*.csv"))
SEED = 42

df = pd.read_csv(CSV)
print(f"crudo: {len(df)} filas · {df.shape[1]} columnas · duplicados: {df.duplicated().sum()}")

df["Revenue"] = df["Revenue"].astype(str).str.upper().eq("TRUE").astype(int)
df["Weekend"] = df["Weekend"].astype(str).str.upper().eq("TRUE").astype(int)

cat_cols = ["Month", "VisitorType"]
num_cols = [c for c in df.columns if c not in cat_cols + ["Revenue"]]

X = df.drop(columns=["Revenue"])
y = df["Revenue"].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

print(f"train: {len(X_tr)} · test: {len(X_te)} · prevalencia train: {y_tr.mean():.3f} test: {y_te.mean():.3f}")


def metricas(y_true, proba, umbral_0_5=0.5):
    ap = average_precision_score(y_true, proba)
    roc = roc_auc_score(y_true, proba)
    prec, rec, thr = precision_recall_curve(y_true, proba)
    ok = prec >= 0.50
    recall_50 = float(rec[ok].max()) if ok.any() else 0.0
    pred = (proba >= umbral_0_5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    orden = np.argsort(-proba)
    decil = orden[: max(1, len(proba) // 10)]
    lift = (y_true[decil].mean()) / y_true.mean()
    return {"pr_auc": round(float(ap), 4), "roc_auc": round(float(roc), 3),
            "recall_a_precision_50": round(recall_50, 3),
            "lift_decil_top": round(float(lift), 2),
            "brier": round(float(brier_score_loss(y_true, proba)), 4),
            "matriz": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "accuracy": round(float(accuracy_score(y_true, pred)), 3)}


# 0 · prevalencia
base_prev = {"pr_auc": round(float(y_te.mean()), 4), "nota": "prediccion constante = prevalencia"}
print("\n0 · prevalencia:", base_prev["pr_auc"])

# 1 · regresion logistica
pre = ColumnTransformer([("num", StandardScaler(), num_cols),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)])
lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
lr.fit(X_tr, y_tr)
m_lr = metricas(y_te, lr.predict_proba(X_te)[:, 1])
print("1 · logistica :", json.dumps(m_lr, ensure_ascii=False))

# 2 · gradient boosting
gb = Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(
    max_iter=400, learning_rate=0.05, random_state=SEED))])
gb.fit(X_tr, y_tr)
proba_gb = gb.predict_proba(X_te)[:, 1]
m_gb = metricas(y_te, proba_gb)
print("2 · boosting  :", json.dumps(m_gb, ensure_ascii=False))

# 3 · importancia por permutacion (sobre el boosting)
pi = permutation_importance(gb, X_te, y_te, n_repeats=5, random_state=SEED,
                            scoring="average_precision")
imp = sorted(zip(X_te.columns, pi.importances_mean), key=lambda t: -t[1])[:8]
print("\nimportancia (permutacion, PR-AUC):")
for n, v in imp:
    print(f"  {n:22s} {v:+.4f}")

res = {"n": int(len(df)), "test": int(len(X_te)), "prevalencia_test": round(float(y_te.mean()), 4),
       "prevalencia": base_prev, "logistica": m_lr, "boosting": m_gb,
       "importancia": [[n, round(float(v), 4)] for n, v in imp],
       "semilla": SEED, "split": "estratificado 80/20"}
(BASE / "evidencia" / "fase_03_modelo").mkdir(parents=True, exist_ok=True)
(BASE / "evidencia" / "fase_03_modelo" / "metricas.json").write_text(
    json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

# prerregistro
cumple = m_gb["pr_auc"] >= 0.40
print(f"\nPRE-REGISTRO: PR-AUC {m_gb['pr_auc']} vs suelo 0.40 -> "
      f"{'CUMPLE' if cumple else 'NO CUMPLE'}")
print("-> evidencia/fase_03_modelo/metricas.json")
