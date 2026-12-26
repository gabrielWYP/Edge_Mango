# Detección de Daño en Mango con Imágenes Multiespectrales y Knowledge Distillation

**Tesis de pregrado — Ingeniería de Sistemas**

Pipeline end-to-end de detección de daño latente en mango con imágenes RGB+NIR capturadas con una Raspberry Pi. Segmentadores YOLOv8n-seg propios (sin ultralytics) que leen RGB, NIR o RGB+NIR, y destilación de conocimiento con CrossKD hacia un estudiante que solo lee RGB, desplegado en el edge con una app Android (Kotlin + LiteRT) con detector de dos etapas, grabadora de sesiones de campo y benchmark en el dispositivo. La tesis está en corrección (N4) y tiene una versión como artículo IEEE (`docs/ieee/`).

---

## 1. Visión General

El proyecto construye un sistema de detección de daño en frutos de mango usando:

- **Imágenes multiespectrales** (RGB + NIR) capturadas con una Raspberry Pi: RGB con una cámara USB Arducam IMX219 bajo luz blanca y NIR con una Pi Camera NoIR v2 (IMX219) bajo iluminación IR de 850 nm (`docs/findings/2026-10-18/capture/captura_dual.py:93`, `:170`, `:336`).
- **Dataset v4** (`captura_v3`, lotes 1-5): 3966 fotos (500 caras sanas y 3466 con daño), con 7 capturas por cara entre 0 y 12 h después del impacto. El NIR se registra al plano RGB por lote, con una corrección por foto. Los folds dejan un lote fuera (leave-one-lot-out).
- **Anotación manual en Label Studio:** una caja de daño por foto, más si la marca es visible en RGB y en NIR. La reanotación con polígonos está completa y versionada (sección 2.3).
- **Estudiantes YOLOv8-Nano** (`src/models/student/`) con entrada RGB, NIR o RGB+NIR y cabeza de segmentación opcional (`task: segment`), con un training loop YOLOv8 propio (asignador TAL, CIoU + DFL, BCE). Los brazos de la tesis son segmentadores YOLOv8n-seg (~3.4 M de parámetros).
- **Destilación** hacia un estudiante RGB: MSE sobre features intermedias desde el maestro grande (camino legado) y CrossKD sobre la cabeza, que es la destilación de las pruebas de la tesis (sección 1). Detalle de CrossKD: [`docs/tesis/experimentos-crosskd.md`](docs/tesis/experimentos-crosskd.md).
- **Maestro grande de dos streams** (ConvNeXt-Tiny con atención cross-modal, 46.6M parámetros; sección 2.1). Quedó como caso de estudio, fuera de las pruebas de hipótesis.

> **Plan experimental de la tesis (dataset v4, pre-registrado):** [`docs/tesis/plan-experimental.md`](docs/tesis/plan-experimental.md) (registro de cambios en la sección 11).
> Todos los números finales y su lectura: [`reports/thesis-test-analysis/TEST_ANALYSIS.md`](reports/thesis-test-analysis/TEST_ANALYSIS.md). Los resultados anteriores a la reanotación en polígonos: [`docs/tesis/resultados-causas-y-soluciones.md`](docs/tesis/resultados-causas-y-soluciones.md).

### Resultados finales: brazos de la tesis (v4 con polígonos, test, semilla 42)

Con la reanotación en polígonos de las 3466 fotos con daño (sección 2.3), las pruebas se reentrenaron desde cero (2026-11-13/14): seis brazos registrados, una sola semilla (42), entrada de 640×640, cinco folds por lote y 80 épocas, con el checkpoint elegido por validación. H1 = `master_rgbnir_seg` − `master_rgb_seg`; H2 = `crosskd_rgbnir_seg` − `crosskd_rgb_seg`. Análisis pre-registrado y cifras por fold: [`reports/thesis-test-analysis/TEST_ANALYSIS.md`](reports/thesis-test-analysis/TEST_ANALYSIS.md).

| Brazo | Entrada | AP50 latente | AP30 latente | AP50 latente de máscara | AUROC por cara | FP por foto sana |
| :-- | :-- | --: | --: | --: | --: | --: |
| `master_rgb_seg` | RGB | 0.306 | 0.445 | 0.295 | 0.599 | 5.76 |
| `master_rgbnir_seg` | RGB+NIR | 0.388 | 0.535 | 0.391 | 0.627 | 6.60 |
| `master_nir_seg` | NIR | **0.434** | **0.560** | **0.429** | **0.642** | 4.67 |
| `master_rgb_det` | RGB (detección) | 0.307 | 0.473 | — | 0.605 | 6.94 |
| `crosskd_rgb_seg` | RGB, CrossKD desde `master_rgb_seg` | 0.318 | 0.476 | 0.308 | 0.613 | 4.60 |
| `crosskd_rgbnir_seg` | RGB, CrossKD desde `master_rgbnir_seg` | 0.354 | 0.501 | 0.334 | 0.626 | 4.34 |
| `crosskd_nir_seg` (exploratorio) | RGB, CrossKD desde `master_nir_seg` | 0.316 | 0.472 | 0.312 | 0.607 | 6.05 |
| `master_twostem_rgbnir_seg` (exploratorio) | RGB+NIR, dos troncos fusionados en P3/P4/P5 | 0.377 | 0.531 | 0.383 | 0.623 | 5.40 |

Medias sobre los cinco folds de test, semilla 42. "Latente" es la ventana de 0 a 6 h más las caras sanas, la métrica primaria; "desarrollado" son las fotos de 8 a 12 h. Los FP por foto sana se cuentan con confianza ≥ 0.25.

| Comparación | Δ medio | IC 95% corregido | P(right) | P(rope) | Folds a favor | Lectura |
| :-- | --: | :-- | --: | --: | --: | :-- |
| H1: `master_rgbnir_seg` − `master_rgb_seg` | +0.082 | [+0.003, +0.160] | 0.953 | 0.036 | 5/5 | **Prácticamente mejor** (P ≥ 0.95) |
| H2: `crosskd_rgbnir_seg` − `crosskd_rgb_seg` | +0.036 | [−0.049, +0.122] | 0.689 | 0.240 | 4/5 | No concluyente |
| Secundaria: `crosskd_rgbnir_seg` − `master_rgb_seg` | +0.048 | [−0.065, +0.160] | 0.734 | 0.181 | 4/5 | No concluyente |
| Exploratoria: `crosskd_rgb_seg` − `master_rgb_seg` | +0.011 | [−0.057, +0.080] | 0.371 | 0.493 | 2/5 | No concluyente |
| Supervisión por máscara: `master_rgb_seg` − `master_rgb_det` | −0.001 | [−0.089, +0.088] | 0.276 | 0.436 | 2/5 | No concluyente |

Inferencia a nivel de lote con t corregido y ROPE bayesiana de ±0.02, con umbral P ≥ 0.95 (`scripts/aggregate_kfold.py`).

- **H1 se acepta.** Con las etiquetas en polígonos, el NIR agrega señal al RGB: 0.306 → 0.388 de AP50 latente, los cinco lotes a favor y P(right) = 0.953, justo sobre el umbral.
- **H2 no concluye.** El estudiante destilado desde el maestro RGB+NIR (0.354) no supera con claridad al destilado desde el maestro RGB (0.318): con estos datos, la destilación no transfiere la señal del NIR.
- **El mejor brazo es el solo-NIR** (`master_nir_seg`, 0.434), por encima de la fusión temprana RGB+NIR (0.388): apilar los canales en la entrada parece diluir la señal NIR. El brazo exploratorio de dos troncos con fusión intermedia (0.377) no la supera (no concluyente) y `crosskd_twostem_seg` no se corrió (su compuerta de validación no se cumplió).
- **Distinguir una cara dañada de una sana sigue cerca del azar** (AUROC 0.60-0.64), y quedan 4 a 7 cajas falsas por foto sana.
- **Una sola semilla:** la variabilidad entre semillas no se estima y queda como limitación declarada del diseño.
- **El daño cerca del borde de la fruta casi no se detecta.** Las zonas `superior` e `inferior` caen sobre los bordes de arriba y abajo de la imagen, donde la superficie queda más inclinada respecto de la cámara. La detección cae de 0.81 con la superficie de frente a 0.08 a más de 60° de inclinación. Esto motivó la reanotación con polígonos y la cabeza de segmentación (sección 2.3).
- **En el dispositivo** (Xiaomi 14T, [`reports/mobile-benchmark-20261116/`](reports/mobile-benchmark-20261116/)): FP32 en NPU a 17.6 ms por inferencia (236.7 ms end-to-end, 475 MB pico) e INT8 en NPU a 10.5 ms (412 MB). En una prueba en entorno real el sistema marcó daño en todos los frutos; la calibración de campo queda pendiente (sección 8).

> **Historial (v4 con cajas, semilla 42, reemplazado):** con las cajas anteriores, `est_rgb` llegó a 0.174 de AP50 latente en test y `est_rgbnir` a 0.254 (H1 Δ +0.080, P(right) 0.939), y `kd_rgb`/`kd_rgbnir` quedaron en 0.190/0.192. Esas cifras no son comparables con las actuales: la reanotación en polígonos cambió etiquetas, maestros y datos (fila del 2026-11-13 en la sección 11 del [plan](docs/tesis/plan-experimental.md)).

> **Historial (v3, 236 pares, split aleatorio):** el maestro two-stream llegó a 0.398 de AP50 de daño en test, y el estudiante y el destilado quedaron en 0.111 y 0.084 ([`reports/final-run-20261014/`](reports/final-run-20261014/README.md)). Ese split tenía fuga entre fotos casi idénticas, así que se reemplazó por v4.

> **El mAP agregado no mide lo que parece.** La clase mango satura cerca de 1.0, así que el mAP de dos clases
> casi no refleja la clase daño. La métrica que importa en este proyecto es `ap50_class_1` (`damage_ap50`).

---

## 2. Arquitectura

### 2.1 Modelo Maestro (Teacher) — `src/models/master/`

`MasterModel` admite dos arquitecturas de fusión mutuamente excluyentes, seleccionadas por `fusion_mode`
(`src/training/fusion_modes.py:34-39`; descripción completa en `src/models/master/master_model.py:7-63`).
La firma `forward(rgb, nir)` y el diccionario de 7 salidas son idénticos en ambos modos, así que el dataset,
el `Trainer` y el `KDTrainer` no distinguen entre ellos.

> **Nota (desde 2026-11-13):** este maestro quedó fuera de las pruebas de la tesis. Los brazos vigentes son segmentadores YOLOv8n-seg (`master_*_seg`, sección 2.2) y la destilación de las pruebas es CrossKD sobre la cabeza. El `MasterModel` se conserva como caso de estudio y para la destilación por features (legado).

| `fusion_mode` | Arquitectura | Params | `head_strides` | Config |
|---------------|--------------|-------:|----------------|--------|
| `cross_attention` (modo de las corridas del maestro) | DualConvNeXtBackbone + CrossModalFusion + DualFPN + YOLODetectionHead | 46,642,930 | `[8, 16, 32]` (también admite `[4, 8, 16, 32]`) | `configs/experiment/twostream.yaml:48` |
| `early` (default del código) | EarlyFusionBackbone + FPNNeck (SingleFPN) + YOLODetectionHead | 35,276,920 | `[4, 8, 16, 32]` | `configs/experiment/fusion.yaml:38` |

`configs/kd_training_twostream.yaml:5-6` reconstruye el maestro con el modo `cross_attention` para la destilación
por features (legado, ver nota arriba).

#### Modo `cross_attention`

```
RGB (N,3,640,640)                 NIR (N,1,640,640)
       │                                 │
  rgb_stem (3→96)                   nir_stem (1→96)
       └───────────────┬─────────────────┘
        Etapas ConvNeXt-Tiny compartidas (mismos pesos, una pasada por modalidad)
       ┌───────────────┴─────────────────┐
   RGB [S1..S4]                      NIR [S1..S4]
       └───────────────┬─────────────────┘
        CrossModalFusion: atención por etapa (Q = RGB, K/V = NIR)
       ┌───────────────┴─────────────────┐
   [F1..F4] fusionadas               NIR [S1..S4]
       │                                 │
    FPN RGB                           FPN NIR
       └───────────────┬─────────────────┘
        DualFPN: concat + conv 1×1 por nivel ─→ [P3, P4, P5]
                       │
        YOLODetectionHead (3 × DecoupledHead)
                       ├── preds (bboxes + clases)
                       ├── distill_backbone = [F1..F4] → Proyecciones → KD
                       ├── distill_fpn                 → Proyecciones → KD
                       ├── distill_head_cls            → Proyecciones → KD
                       └── distill_head_reg            → Proyecciones → KD
```

- **DualConvNeXtBackbone** (`src/models/master/backbone.py:299`): dos stems separados, `rgb_stem` `Conv2d(3→96, k4, s4)` y `nir_stem` `Conv2d(1→96, k4, s4)` (`backbone.py:340-341`), sobre las 4 etapas de ConvNeXt-**Tiny** compartidas (`torchvision.models.convnext_tiny`, pesos `IMAGENET1K_V1`; `backbone.py:344-347`). Cada modalidad recorre las mismas etapas por separado (`backbone.py:422-426`). Con pesos preentrenados, el stem RGB copia el stem de ImageNet y el stem NIR usa su promedio por canal (`backbone.py:442-478`). Etapas `[96, 192, 384, 768]` a strides `[4, 8, 16, 32]`.
- **CrossModalFusion** (`src/models/master/fusion.py:234`): una `StageAttentionFusion` por etapa (`fusion.py:70`). Las features RGB son la query y las NIR la key/value de un `nn.MultiheadAttention`, con conexión residual sobre RGB. Usa `[4, 8, 8, 8]` cabezas por etapa (`fusion.py:252`). Devuelve las features fusionadas `[F1..F4]` y las NIR sin cambios. La codificación posicional 2D es opcional (`fusion_pos_encoding`, `fusion.py:24-35`).
- **DualFPN** (`src/models/master/neck.py:170`): una `SingleFPN` por modalidad (`neck.py:235-236`) y, por cada nivel emitido, una fusión `concat → Conv 1×1 → norm → ReLU → Dropout2d` (`neck.py:239-248`). Con `head_strides=[8, 16, 32]`, ambas FPN calculan P2, pero ese nivel se descarta antes de la fusión.
- **YOLODetectionHead**: un head desacoplado (cls + reg) por nivel emitido (3 en el maestro actual), bias de `cls_pred` inicializado en −4.595 (p=0.01; `src/models/master/head.py:80-83`).

#### Modo `early`

```
RGB (N,3,640,640) ─┐
                   ├─ cat(dim=1) ─→ (N,4,640,640) ─→ EarlyFusionBackbone ─→ SingleFPN ─→ 4 × DecoupledHead
NIR (N,1,640,640) ─┘
```

- **Fusión temprana**: RGB y NIR se concatenan en un tensor de 4 canales *antes* del backbone (`master_model.py:288-289`). Este modo no tiene atención cross-modal ni segunda FPN.
- **EarlyFusionBackbone** (`backbone.py:128`): ConvNeXt-Tiny de un solo stream con un único stem `Conv2d(4→96, k4, s4)`. El stem preentrenado de 3 canales se adapta a 4: `W[:, :3] = W_imagenet * 0.75` y `W[:, 3] = mean(W_imagenet, dim=1) * 0.75` (`backbone.py:283-286`).
- **FPNNeck** (`neck.py:125`) sobre **SingleFPN** (`neck.py:48`): FPN top-down clásica (laterales 1×1 + upsample nearest + convs 3×3 de salida), 256 canales, **4 niveles** `[P2, P3, P4, P5]`.

#### Común a ambos modos

- **ProjectionLayers**: capas de proyección que adaptan las features del estudiante al espacio de canales del maestro para KD.
- **Checkpoints**: no son intercambiables entre modos. `arch_version` (1 = `cross_attention`, 2 = `early`) impide cargar uno en el otro (`src/training/fusion_modes.py:41-45`).

> **Historial.** El cambio `fusion-redesign` (commit `c9a247f`, 2026-08-30) eliminó `fusion.py` y dejó solo la fusión
> temprana. La medición del 2026-09-06 (una sola semilla) mostró que ese modo no detectaba daño en val ni en test, así que el camino de dos
> streams se restauró como `fusion_mode="cross_attention"` (commit `bc715e4`, 2026-09-06). Detalle en
> [`src/models/master/README.md`](src/models/master/README.md) y `reports/session-2026-09-06/experiments.md`.

### 2.2 Modelo Estudiante (Student) — `src/models/student/`

```
RGB ──→ CSPDarknetNano ──→ PANet ──→ YOLOStudentHead
                             │              │
                             ├── distill_fpn       → compatible con proyecciones del maestro
                             ├── distill_head_cls  → compatible con proyecciones del maestro
                             └── distill_head_reg  → compatible con proyecciones del maestro
```

El estudiante expone un contrato de **7 claves de output** idéntico al del maestro, permitiendo KD a nivel de features intermedias: `distill_backbone`, `distill_fpn`, `distill_head_cls`, `distill_head_reg`.

| Variante (`student_variant`) | Params | Uso |
|--------|--------|-----|
| `nano` | 3.00M (3.35M con `task: segment`) | Brazos de la tesis (`master_*_seg`, `crosskd_*_seg`, `master_rgb_det`) |
| `wide` | 6.87M | Desarrollo en v3 |

La entrada se elige con `student_in_channels`: 3 para RGB y 4 para RGB+NIR; `master_nir_seg` lee el NIR CLAHE. En v4, el recorte al mango (`roi_crop`) se aplica en todos los brazos. La destilación de las pruebas es CrossKD (`kd_mode=crosshead`): los features intermedios de la cabeza del estudiante pasan por la cabeza congelada del maestro del mismo fold y semilla. El brazo exploratorio `master_twostem_rgbnir_seg` reemplaza el stack de 4 canales por dos backbones (RGB y NIR) fusionados en P3/P4/P5 (`student_fusion=mid`).

### 2.3 Segmentación de instancias (`task: segment`) — integrada ([PR #93](https://github.com/gabrielWYP/Edge_Mango/pull/93), 2026-11-11)

Se agregó porque los asesores sospechaban que las cajas de daño, sobre todo en `superior` e `inferior`, quedaron mal anotadas. Las 3466 fotos con daño se reanotaron con polígonos en Label Studio (`configs/label_studio/captura_v3_damage_poly.xml`) directamente sobre las imágenes v4, y las etiquetas finales están versionadas ([PR #117](https://github.com/gabrielWYP/Edge_Mango/pull/117), 2026-11-18). Con ellas se reentrenó el conjunto completo de la tesis (sección 1). El NIR ya está registrado al RGB, así que el polígono cae en los píxeles de entrenamiento sin homografía.

```
RGB(+NIR) ──→ CSPDarknetNano ──→ PANet ──→ P3, P4, P5
                                            │
                    ┌───────────────────────┼─────────────────────────────┐
                    │                       │                             │
           Proto (sobre P3)       Head desacoplado por nivel     Coeficientes de máscara
           32 prototipos a 1/4    cls + caja (DFL)               32 por ancla y nivel
           de la entrada                    │                             │
                    └──────── máscara = σ(coef · prototipos), recortada a la caja ────┘
```

- **Opt-in:** con `task: detect` (el default), el modelo, los checkpoints y los brazos actuales no cambian. Con `task: segment`, el estudiante `nano` pasa de 3.00M a 3.35M parámetros. Las capas nuevas se pueden inicializar con los pesos oficiales de `yolov8n-seg`.
- **Pérdida:** a la de detección se suma una BCE de máscara por instancia sobre las anclas positivas del asignador TAL, recortada a la caja y normalizada por su área (`mask_weight: 7.5`, `mask_ratio: 4`).
- **Datos:** las etiquetas pasan a YOLO-seg (`clase x1 y1 … xn yn`) y las líneas de caja siguen funcionando. Las máscaras atraviesan el recorte al mango, el letterbox y las aumentaciones, y la caja se recalcula desde la máscara aumentada. `build_v4_dataset.py --polygons <export>` escribe los polígonos de daño del export y el contorno del mango desde su máscara.
- **Métricas:** mask AP50 y AP50-95 junto al AP de cajas, que no cambia.
- **Destilación:** CrossKD y el KD de features funcionan con un estudiante de segmentación, con maestro de detección o de segmentación. La destilación sigue sobre clase y caja. Destilar máscaras exigiría comparar máscaras ensambladas, porque los prototipos de dos redes no son comparables, y por ahora no se recomienda.
- **Experimento para los asesores:** primero se reentrena el detector actual, sin cambios, con las cajas ajustadas que salen de los polígonos. Si el AP de `superior` e `inferior` sube, el problema era la anotación. La cabeza de segmentación es un brazo adicional. (Hecho: es el conjunto de brazos de la sección 1.)
- **Validado** con una exportación real de 102 tareas: los puntos coinciden con el export (error < 0.01 px) y el dataset y un paso de entrenamiento en CPU corren.

---

## 3. Pipeline End-to-End

```
Captura Raspberry Pi (RGB + NIR, lotes 1-5)
      │
      ▼
Label Studio (polígonos de daño; cajas derivadas)
      │
      ▼
build_v4_dataset.py  (registro NIR→RGB por lote, folds por lote, labels YOLO-seg)
      │
      ▼
run_small_arms.py --arms-preset thesis  (6 brazos × 5 folds × semilla 42)
      │
      ├──────────► aggregate_kfold.py + make_thesis_figures.py  (análisis pre-registrado)
      │
      ▼
export_student.py  (ONNX / LiteRT FP32 · FP16 · INT8 + sidecar v2)
      │
      ▼
mobile/android  (dos etapas: detector de mango + modelo de daño; sesiones de campo; benchmark)
```

### Componentes del pipeline

| Script / Módulo | Función |
|-----------------|---------|
| `scripts/build_v4_dataset.py` | Construye el dataset v4 (YOLO-seg con polígonos, NIR registrado, folds por lote) desde los exports de Label Studio |
| `scripts/run_small_arms.py` | Lanza los brazos de la tesis (`--arms-preset thesis`), 5 folds por lote × semilla 42 |
| `scripts/aggregate_kfold.py` | Inferencia pareada por lote: t corregido, Bayes con ROPE |
| `scripts/make_thesis_figures.py` | Figuras y tablas de la tesis (F1–F6, `reports/thesis-figures/`) |
| `scripts/export_student.py` | Exporta el estudiante a ONNX/LiteRT (FP32/FP16/INT8) con sidecar v2 |
| `scripts/eval_tflite.py` | Verifica la paridad del export TFLite contra PyTorch |
| `scripts/field_eval.py` | Evalúa sesiones de campo de la app Android (`report`, `export-ls`, `eval`) |
| `scripts/stage1/` | Datos sintéticos y entrenamiento del detector de mango (etapa 1 de Android) |
| `scripts/remote/` | Empaqueta el dataset y publica cada fold terminado en GPUs alquiladas |
| `src/training/` | Training loop YOLOv8 personalizado |
| `src/evaluation/` | Métricas v4, inferencia por fold y análisis de comparaciones |
| `src/export/` | Export ONNX/LiteRT y cuantización |
| Legado (v1): `download_oci.py`, `prepare_yolo_splits.py`, `annotate_mango_florence.py`, `convert_nir_labels.py`, `run_training_pipeline.py`, `run_final_training_pipeline.py` | Adquisición original (65 pares, Florence-2 + homografía) y pipeline maestro/estudiante/destilado por MSE |

### Entrenamiento de los brazos de la tesis

```bash
.venv/bin/python scripts/run_small_arms.py \
    --dataset <dataset-v4> \
    --arms-preset thesis \
    --seeds 42 --image-size 640
```

Cada brazo entrena 5 folds por lote (leave-one-lot-out) con la semilla 42: 80 épocas, checkpoint elegido por validación (`selection_metric=damage_ap50`) y evaluación en el lote de test. Presets: `thesis` (los seis brazos registrados), `thesis_explore` (`crosskd_nir_seg`), `thesis_explore_twostem` (`master_twostem_rgbnir_seg`) y `thesis_explore_twostem_kd` (`crosskd_twostem_seg`). El comando es reanudable: los pasos terminados se saltan y un entrenamiento interrumpido continúa desde su última época.

El pipeline v1 (maestro grande de dos streams + estudiante baseline + destilado por MSE) sigue disponible en `scripts/run_final_training_pipeline.py` con la misma estructura versionada por timestamp (`checkpoints/final_runs/<timestamp>/`).

### Despliegue móvil (Android) — `mobile/android/`

App Kotlin + Jetpack Compose + CameraX + LiteRT (`CompiledModel`, sin código NDK) para el Xiaomi 14T, documentada en [`mobile/android/README.md`](mobile/android/README.md). Pantallas **Live** (cámara con overlay de cajas/máscaras), **Benchmark** (latencia, RAM y tamaño por acelerador) y **Settings** (modelo, acelerador CPU/GPU/NPU, umbrales). El recorte al mango reproduce el ROI del entrenamiento.

- **Detector de dos etapas.** El modelo de daño solo se entrenó sobre recortes de mango, así que no distingue una foto con mango de una sin él. La etapa 1 es un detector de mango sobre el cuadro completo (YOLOv8n stock o un COCO con `keep_classes`) con tracking greedy, histéresis y hold; sin caja de mango y sin track retenido, la etapa 2 no corre. Para la etapa 1 se entrenó un YOLOv8n con datos sintéticos (`scripts/stage1/`): mAP50 0.994 en validación sintética e IoU mediana 0.984 en 30 cuadros reales; en fotos web, el COCO con `keep_classes` resultó más robusto y es el recomendado.
- **Sesiones de campo.** El switch **session** graba `frames/`, `predictions.jsonl` (una línea por frame, con detecciones de ambas etapas, timings y campos de memoria `rssKb`/`hwmKb`/`pssKb`) y `session.json`, y empaqueta todo en un zip. `scripts/field_eval.py report|export-ls|eval` evalúa la sesión contra verdad terreno de Label Studio (AP50/AP30 de caja, AP50 de máscara, AUROC por mango y falsos positivos).
- **Export.** `scripts/export_student.py` genera ONNX y LiteRT FP32/FP16/INT8 (calibración con el recorte ROI) junto con el sidecar que la app lee; `scripts/eval_tflite.py` verifica la paridad con PyTorch. Guía completa: [`docs/deployment/mobile-export.md`](docs/deployment/mobile-export.md).
- **Benchmark en el dispositivo** ([`reports/mobile-benchmark-20261116/`](reports/mobile-benchmark-20261116/), Xiaomi 14T): 17.6 ms por inferencia FP32 en NPU (10.5 ms INT8), 475 MB de RAM pico (412 MB INT8). La primera prueba en entorno real marcó daño en todos los frutos; la calibración de campo queda como trabajo pendiente.

---

## 4. Bugs Resueltos Durante el Entrenamiento

El pipeline de entrenamiento atravesó 7 bugs críticos que fueron diagnosticados y corregidos:

| # | Bug | Solución |
|---|-----|----------|
| 1 | **AMP NaN** — Loss divergía a NaN con Automatic Mixed Precision | `exp clamp` en `bbox_decode()` |
| 2 | **TAL Soft Targets** — Positivos con target≈0, gradiente nulo | Binary targets directos (positivo=1.0) |
| 3 | **OHEM** — Online Hard Example Mining reforzaba falsos positivos | OHEM desactivado, Focal Loss basta |
| 4 | **NIR Padding** — Padding RGB (114) producía valores erróneos en NIR | Padding separado con `nir_mean * 255 ≈ 14` |
| 5 | **Bias Init** — Pérdida inicial muy alta | `cls_pred` bias init = −4.6 |
| 6 | **Focal Loss γ** — γ=1.5 insuficiente para desbalance extremo | γ=2.0 |
| 7 | **TAL Fallback** — Assertion cuando cero matches válidos | Fallback a asignación por IoU máximo |
| 8 | **NIR sin registrar** — El cargador on-the-fly leía el NIR sin alinearlo a RGB (offset ~(-120, +110) px) mientras las etiquetas están en el marco RGB | `nir_homography_path`: `cv2.warpPerspective(nir, inv(H), (w, h))` al cargar, antes de letterbox/augmentation |

> **Aviso — corridas jul–oct 2026.** Desde el commit `1be3fd9` (2026-07-02, retiro del pipeline legacy) hasta este fix, todas las corridas de maestro (`fusion`, `twostream*`, `fusion-redesign`) y de KD entrenaron y evaluaron con NIR **sin registrar** a RGB; sus métricas no son comparables con las de corridas con `nir_homography_path` activo. Los checkpoints nuevos registran `nir_registration` (ruta y SHA-256 de la homografía); los antiguos no tienen esa clave. Las corridas pendientes (RTX A5000) deben usar este fix.

---

## 5. Desarrollo con SDD (Spec-Driven Development)

El proyecto se desarrolló siguiendo la metodología SDD con artefactos versionados:

```
openspec/
├── specs/              ← Especificaciones "source of truth"
│   ├── testing-teacher-arch/
│   ├── data-augmentation/
│   ├── data-extraction/
│   ├── data-preprocessing/
│   ├── kd-training/
│   ├── training-loop/
│   ├── training-metrics/
│   ├── yolo-dataset/
│   ├── yolo-loss/
│   └── yolo-nano-student/
└── changes/
    ├── damage-map-audit/
    ├── fusion-redesign/
    ├── pipeline-orchestration-docs/
    └── archive/        ← Cambios completados
        ├── 2026-05-18-testing-bootstrap/
        ├── 2026-06-01-fix-dualfpn-levels/
        ├── 2026-06-01-data-aug-pipeline/
        ├── 2026-06-02-pipeline-e2e-homography/
        ├── 2026-06-07-kd-training/
        ├── 2026-06-07-mastermodel-training-loop/
        ├── 2026-06-07-student-training-loop/
        └── 2026-06-07-yolo-nano-student/
```

Desde octubre de 2026, el diseño experimental de la tesis está pre-registrado en [`docs/tesis/plan-experimental.md`](docs/tesis/plan-experimental.md) (registro de cambios en la sección 11), que convive con los specs de SDD.

---

## 6. Estructura del Proyecto

```
.
├── mobile/android/         # App Kotlin + Jetpack Compose + CameraX + LiteRT: dos etapas, sesiones de campo, benchmark
├── src/
│   ├── agent/              # LangGraph orchestrator (en pausa)
│   ├── annotation/         # Florence-2, bbox projection, NIR segmentation
│   ├── data_pipeline/      # OCI client, pair discovery y dataset v4 (polígonos, folds por lote)
│   ├── evaluation/         # Métricas v4, inferencia por fold y análisis de comparaciones
│   ├── export/             # Export ONNX/LiteRT (FP32/FP16/INT8) y cuantización
│   ├── models/
│   │   ├── master/         # Teacher: fusion_mode cross_attention (DualConvNeXtBackbone, CrossModalFusion, DualFPN) o early (EarlyFusionBackbone, SingleFPN) + YOLODetectionHead
│   │   └── student/        # Student: CSPDarknetNano, PANet, YOLOStudentHead (detect o segment)
│   ├── training/           # Training loop: dataset, loss (TAL+BCE+CIoU), metrics, augmentations
│   ├── storage_logic/      # Object storage (S3/OCI)
│   ├── utils/              # Logger, object storage helpers
│   └── variables/          # Config variables
├── scripts/                # Dataset v4, brazos de la tesis, export, field_eval, stage1/, remote/
├── docs/                   # tesis/ (plan, resultados, N4), ieee/ (artículo), findings/, deployment/
├── reports/                # thesis-figures/, thesis-test-analysis/, mobile-benchmark-20261116/, final-runs-export/, ...
├── tests/                  # 155 archivos (~2.4k tests)
│   ├── training/           # 45 archivos (letterbox, TAL, mAP, training step, e2e)
│   ├── models/             # 19 archivos (backbone, neck, head, StudentModel integration)
│   ├── evaluation/         # Métricas e inferencia por fold
│   └── export/             # Paridad ONNX/TFLite
├── configs/                # Training configs (v4_*.yaml, experiment/, machines/)
├── hardware/capture_rig/   # Soportes de captura (Blender, STL, corte MDF)
├── config/                 # OCI credentials (gitignored)
├── calibracion/            # Camera calibration data
├── checkpoints/            # Model checkpoints (best_model.pt)
├── data/                   # Datasets (zips: RGB, NIR, YOLO labels)
├── notebooks/              # Homography scripts, Gemini manager, utils
├── openspec/               # SDD specs and archived changes
└── resumen_sesion_*.md     # Session summaries
```

---

## 7. Setup

### Requisitos

- Python 3.12+ (venv incluido: `myLinuxVenv`)
- PyTorch 2.1+ con CUDA (para entrenamiento)
- 10 GB+ VRAM recomendado (RTX 3080 en desarrollo; las corridas definitivas usaron RTX 6000 Ada alquiladas)
- Solo para `mobile/android/`: JDK 17 y Android SDK (ver [`mobile/android/README.md`](mobile/android/README.md))

### Instalación

```bash
# Activar entorno virtual
source myLinuxVenv/bin/activate

# Instalar dependencias
pip install -r requirements.txt

# Variables de entorno (credenciales OCI, API keys)
cp .env.example .env  # Completar con valores reales
```

### Tests

```bash
# Tests de modelos (maestro + estudiante)
python -m pytest tests/models/ -v

# Tests de training loop
python -m pytest tests/training/ -v

# Tests de descarga/pair discovery
python -m pytest tests/data_pipeline/ -v

# Todos los tests
python -m pytest tests/ -v
```

---

## 8. Próximos Pasos

1. **Correcciones de la tesis (N4):** dos versiones (Tincopa y asesora) y la matriz de trazabilidad, según [`docs/tesis/plan-correcciones-n4.md`](docs/tesis/plan-correcciones-n4.md).
2. **Artículo IEEE:** revisar y someter la versión journal en [`docs/ieee/main.tex`](docs/ieee/main.tex) (figuras en `docs/ieee/figures/`).
3. **Pruebas de campo reales:** grabar sesiones con la app en empacadora/mercado y evaluarlas con `scripts/field_eval.py` contra verdad terreno de Label Studio. La primera prueba marcó daño en todos los frutos: calibrar etapa 1, umbrales y NMS con esas sesiones.
4. **Validar la etapa 1 en el teléfono:** el contrato Ultralytics del export TFLite real está documentado como supuesto hasta correrlo en el dispositivo (`mobile/android/README.md`).
5. **Limitación de diseño:** los resultados usan una sola semilla; estimar la variabilidad entre semillas o declararla como limitación en el manuscrito.

---

## 9. Commits Relevantes

| Commit | Descripción |
|--------|-------------|
| `4d9d98f` | Pipeline v1 completo: OCI download, Florence-2, training, mAP 0.30 |
| `e256856` | Training curves plot |
| `6bd270f` | CSPDarknet-Nano backbone + building blocks |
| `be1868d` | PANet neck + DecoupledHead con stems de KD |
| `803abf7` | StudentModel integración final, contrato 7-key KD |
| `3eb2eb1` | Cabeza de segmentación (`task: segment`, PR #93) |
| `4c0e00b` | Etiquetas finales de polígonos (reanotación completa) |
| `ff6fc4a` | Análisis de test pre-registrado de las corridas con polígonos |
| `3cfb28e` | Export LiteRT FP16/INT8 con calibración ROI y sidecar v2 |
| `b75efc0` | Decoder Ultralytics y sidecar para la etapa 1 de Android |
| `c8d4532` | Pipeline DETECTOR de dos etapas con tracking de mangos |
| `e9d1436` | Grabadora de sesiones de campo y formato JSONL (Android) |
| `d7d4ea5` | `field_eval.py`: evaluación de sesiones de campo |
| `684a127` | Datos sintéticos y entrenamiento del detector de mango (etapa 1) |
| `5f4975c` | Versión IEEE journal del artículo de la tesis |

---

*Repositorio de tesis. Desarrollado con SDD (Spec-Driven Development) + Engram persistent memory.*
