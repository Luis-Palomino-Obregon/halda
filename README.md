# Halda

¿Una sesión de compra en una tienda en línea terminará en compra? Modelo de clasificación con
**evaluación honesta**: métrica y umbrales **pre-registrados antes de entrenar**, línea base
obligatoria y ablación para saber dónde está la señal.

**Panel:** https://luis-palomino-obregon.github.io/halda/

## Resultado

| Modelo | PR-AUC | ROC-AUC |
|---|---|---|
| Sin modelo (prevalencia) | 0,155 | 0,500 |
| Regresión logística | 0,626 | 0,896 |
| **Gradient boosting** | **0,718** | **0,925** |

- Lift **4,85×** en el decil de mayor probabilidad.
- **81,9 %** de recall a precisión ≥ 0,50.
- Suelo pre-registrado (0,40): **cumplido**.

### La ablación — dónde está la señal

| variante | PR-AUC |
|---|---|
| Todas las columnas | 0,718 |
| SOLO `PageValues` | 0,565 |
| **SIN `PageValues`** | **0,349** ← bajo el suelo |
| Todas, sin los 125 duplicados | 0,734 |

**Hallazgo:** la mayor parte del poder predictivo está en `PageValues`; sin ella el resto no alcanza
el listón. Se reporta tal cual — no se disfraza de «modelo complejo».

## Estructura

```
datos/online_shoppers_intention.csv     UCI 468 · 12 330 sesiones · 18 columnas
PROBLEMA.md                              pre-registro: pregunta, métrica, bandas, criterio de fracaso
entrenar.py                              limpieza, split estratificado, baselines, boosting, importancia
ablation.py                              ablación: solo / sin PageValues / sin duplicados
panel.py · panel.html                    panel con curva PR, umbrales e importancia
INFORME.md                                resultados, umbrales de uso y 3 recomendaciones
evidencia/fase_03_modelo/                metricas.json · ablacion.json · salidas
```

## Cómo correrlo

```bash
pip install scikit-learn pandas numpy
python entrenar.py
python ablation.py
python panel.py        # escribe panel.html
```

## Pruebas y honestidad

- **Pre-registro**: `PROBLEMA.md` se escribió antes de entrenar. Incluye el criterio de **fracaso**
  (PR-AUC < 0,40) y la advertencia de que `PageValues` podía dominar — y dominó.
- **Sin fuga**: `PageValues` se conserva pero se declara que el modelo predice **al cierre de la
  sesión**, no en tiempo real.
- **Línea base obligatoria**: prevalencia y regresión logística antes del boosting.

## Limitaciones

- Dataset académico estático, sin marcas de tiempo por sesión → no hay validación temporal.
- Un solo split 80/20 (semilla 42); sin validación cruzada repetida.
- No se calibró el modelo explícitamente (Brier reportado: 0,0753).
- 125 duplicados en el crudo: se documentan y su eliminación mejora el resultado (0,734).

## Fuente

UCI Machine Learning Repository, dataset 468 «Online Shoppers Purchasing Intention».
