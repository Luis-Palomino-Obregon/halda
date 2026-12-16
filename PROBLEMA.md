# Halda · Fase 1 · Definición del problema y la métrica (pre-registro)

**17 de diciembre de 2026 · escrito ANTES de entrenar ningún modelo.**

## 1 · Pregunta

**¿Una sesión de compra en una tienda en línea terminará en compra?** Objetivo binario `Revenue`.

**Uso de negocio:** priorizar qué sesiones tienen alta probabilidad de compra para (a) no gastar
retargeting en quien ya va a comprar y (b) enfocar descuentos o asistencia en quien está por decidir.

## 2 · Datos

**UCI Machine Learning Repository · «Online Shoppers Purchasing Intention»** (dataset 468).

| | |
|---|---|
| Filas | **12 330** sesiones |
| Columnas | 18 |
| Positivos (`Revenue = TRUE`) | **1 908 · 15,5 %** |
| Negativos | 10 422 · 84,5 % |
| Fuente | https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip |

Columnas: 6 de conteo y duración por tipo de página (`Administrative`, `Informational`,
`ProductRelated`), 3 de tasas (`BounceRates`, `ExitRates`, `PageValues`), `SpecialDay`, y
categorías de contexto: `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`,
`Weekend`.

## 3 · La métrica (elegida antes de ver cualquier resultado)

**Clase positiva: 15,5 %.** Eso hace que *accuracy* sea engañosa: predecir siempre «no compra» da
**84,5 % de acierto** sin haber aprendido nada.

**Métrica principal: PR-AUC (average precision).**

| Referencia | Valor |
|---|---|
| Sin modelo (azar · predicción constante = prevalencia) | PR-AUC ≈ **0,155** |
| Suelo a superar para que el modelo sirva | **PR-AUC ≥ 0,40** |
| Umbral de logro fuerte | PR-AUC ≥ 0,55 |

Se reporta también, a **precisión ≥ 0,50**: recall, y el **lift** en el decil de mayor probabilidad.

## 4 · Diseño de evaluación

- **Partición estratificada 80/20** con semilla fija (`random_state=42`) por `Revenue`.
- **Sin fuga de datos**: se excluye del modelo cualquier columna que no exista antes del cierre de la
  sesión. `PageValues` se conserva, porque se calcula con las páginas vistas de la sesión ya
  ocurrida; se declara que **el modelo predice al cierre de la sesión, no en tiempo real**.
- **Línea base obligatoria** a batir: (a) prevalencia, (b) regresión logística.
- Se reporta **matriz de confusión y calibración** (no solo la métrica).

## 5 · Qué se considerará fracaso (también pre-registrado)

- PR-AUC < **0,40** → el modelo no aporta sobre la prevalencia: se reporta y se dice tal cual.
- Si el modelo gana solo por una columna (`PageValues`), se reporta **ese hallazgo** y no se
  disfraza de «modelo complejo».

## 6 · Fases

| Fase | Qué |
|---|---|
| **1 · Esto** | problema, métrica y bandas, antes de entrenar |
| 2 · Artefacto | `dbt` o CSV limpio + features con tipos correctos + split reproducible |
| 3 · Modelo | línea base → árbol/boosting → métricas + calibración + importancia de variables |
| 4 · Panel e informe | panel con métricas, curva PR, umbral de uso y 3 hallazgos |
| 5 · Publicación | repo, README, panel en GitHub Pages |
