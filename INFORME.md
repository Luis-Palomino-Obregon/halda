# Halda · ¿Esta sesión terminará en compra?
### Informe de resultados · 16 de diciembre de 2026

**Datos:** UCI «Online Shoppers Purchasing Intention» (dataset 468) — **12 330 sesiones**, 18 columnas.
**Objetivo:** `Revenue` (compra) — **15,5 % positivos**.
**Métrica principal pre-registrada:** PR-AUC (el accuracy engaña: predecir siempre «no» da 84,5 %).

---

## 1 · Resultado contra las bandas fijadas antes de entrenar

| Modelo | PR-AUC | ROC-AUC |
|---|---|---|
| Sin modelo (prevalencia) | 0,155 | 0,500 |
| Regresión logística | 0,626 | 0,896 |
| **Gradient boosting** | **0,718** | **0,925** |
| Suelo pre-registrado | **0,40 → cumplido** | |
| Logro fuerte pre-registrado | 0,55 → superado | |

Además: **lift 4,85×** en el decil de mayor probabilidad; **81,9 % de recall** a precisión ≥ 0,50.

## 2 · La ablación: dónde está de verdad la señal

| variante | PR-AUC |
|---|---|
| Todas las columnas | 0,718 |
| **SOLO `PageValues`** | **0,565** |
| **SIN `PageValues`** | **0,349** ← bajo el suelo |
| Todas, sin los 125 duplicados | 0,734 |

**Lectura:** la mayor parte del poder predictivo vive en **una sola variable**. Sin ella el modelo no
alcanza el listón que nos fijamos. Además, quitar los 125 duplicados **mejora** el resultado — y hay
que documentarlo.

## 3 · Umbrales de uso (para decidir, no para presumir)

| umbral | precisión | recall | sesiones marcadas | TP | FP |
|---|---|---|---|---|---|
| 0,30 | 62 % | 70 % | 437 | 269 | 168 |
| **0,50** | **70 %** | **60 %** | 328 | 230 | 98 |
| 0,70 | 80 % | 42 % | 200 | 159 | 41 |
| 0,80 | 83 % | 32 % | 145 | 121 | 24 |

**Consecuencia práctica:** con umbral 0,50 se marcan 328 sesiones y **230 de ellas compran** (70 % de
precisión). Eso es lo que necesita un equipo de retargeting: no «aciertos totales», sino **cuántas
sesiones tocar para que valga la pena**.

## 4 · Recomendaciones

1. **Medir `PageValues` bien antes que añadir modelos.** Es la variable que sostiene el resultado;
   si el negocio no la calcula con precisión, el modelo pierde su principal insumo.
2. **Usar umbral 0,50 con criterio de costo.** Si el margen por venta supera el costo de un contacto
   equivocado, el umbral óptimo baja (más recall); si el contacto es caro, sube (más precisión).
3. **Limpiar duplicados antes de reentrenar.** Quitar 125 filas duplicadas subió el PR-AUC de 0,718
   a 0,734 sin cambiar el modelo.

## 5 · Limitaciones (declaradas en el pre-registro)

- **Predice al cierre de la sesión, no en tiempo real**: `PageValues` y las duraciones son agregados
  de la sesión ya ocurrida.
- **Dataset académico estático** (un año, sin marcas de tiempo por sesión): no hay validación temporal.
- Un solo split 80/20 con semilla fija; no se hizo validación cruzada repetida.
- El modelo no se ha calibrado explícitamente (sí se reporta el Brier: 0,0753).
