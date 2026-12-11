# Clasificación de imágenes turísticas con CNN (Ciudad · Mar · Naturaleza)

**Asignatura:** TLY1102 Técnicas Avanzadas de Machine Learning I · **Evaluación Final Transversal**
**Integrantes:** Angel Pimiento y Ayline Rios
**Notebook:** `notebooks/notebook_final_v3.ipynb` · **Semilla:** `SEED = 42`

---

## 1. Descripción del problema de negocio

Una agencia de viajes y turismo digital recibe miles de fotografías de usuarios y sitios asociados, sin etiquetar. Clasificarlas a mano es inviable en costo y tiempo, y eso impide personalizar la oferta turística en tiempo real.

**Solución propuesta:** un sistema de visión computacional que clasifique cada foto en tres entornos (**ciudad**, **mar**, **naturaleza**) para perfilar preferencias y recomendar panoramas acordes.

## 2. Objetivos del proyecto

**General:** desarrollar un modelo de clasificación multiclase basado en una CNN para categorizar imágenes de destinos turísticos, con un flujo de trabajo reproducible.

**Específicos:**
1. Preprocesar imágenes RGB de 150×150 px para la red.
2. Entrenar y validar la red controlando convergencia y sobreajuste.
3. Evaluar con *accuracy*, *precision*, *recall*, F1 y matriz de confusión, comparando contra una MLP de referencia.
4. Analizar los errores y explicar por qué ocurren (Grad-CAM, LIME y SHAP).

## 3. KPIs

| Tipo | KPI | Meta | Resultado |
|---|---|---|---|
| Técnico | *Accuracy* en test | ≥ 85 % | **94,8 %** ✔ |
| Técnico | F1 macro en test | ≥ 0,85 | **0,94** ✔ |
| Negocio | Cobertura sin intervención humana | ≥ 80 % de las fotos | **92,6 %** con umbral de confianza 0,80 ✔ |
| Negocio | Reducción del tiempo de catalogación | 95 % | No medido (no hay datos del proceso manual) |

## 4. Fuentes de datos

**Intel Image Classification** (Kaggle, Puneet Bansal): <https://www.kaggle.com/datasets/puneet6060/intel-image-classification>. Imágenes RGB de 150×150 px con 6 clases originales, de las que se usan `seg_train` y `seg_test` (`seg_pred` no tiene etiquetas y solo se usa para probar el modelo guardado).

**Variante propia del grupo:** las 6 clases se reagrupan en 3, de acuerdo con los pilares del negocio turístico:

| Clase final | Clases originales |
|---|---|
| `ciudad` | buildings, street |
| `mar` | sea |
| `naturaleza` | forest, mountain, glacier |

**Partición (semilla 42, estratificada):**

| Conjunto | Imágenes | Origen |
|---|---|---|
| Entrenamiento | 11.227 | 80 % de `seg_train` |
| Validación | 2.807 | 20 % de `seg_train` |
| Test | 3.000 | `seg_test` (intacto) |

## 5. Preparación y análisis exploratorio (EDA)

* **Desbalance:** en entrenamiento hay ≈ 5.749 imágenes de `naturaleza` (51 %), ≈ 3.659 de `ciudad` (33 %) y ≈ 1.819 de `mar` (16 %). El test mantiene una proporción parecida (1.552 / 938 / 510).
* **Resolución:** casi todas las imágenes miden 150×150 px, por lo que solo se fija `target_size=(150, 150)`.
* **Heterogeneidad:** `naturaleza` y `ciudad` mezclan subcategorías visualmente distintas, una fuente de errores que se confirma en el análisis de errores.
* **Decisiones derivadas:**
  * Pesos de clase suavizados con raíz cuadrada: `ciudad` 1,011 · `mar` 1,434 · `naturaleza` 0,807.
  * *Data augmentation* solo en entrenamiento (rotación ±10°, desplazamientos 10 %, *shear* 0,1, zoom 0,1 y volteo horizontal).
  * Normalización `rescale = 1/255`; validación y test sin aumento y con `shuffle=False`.
  * Lote de 64 imágenes.

## 6. Metodología (CRISP-DM)

| Fase | Qué se hizo |
|---|---|
| Comprensión del negocio | Problema, objetivos y KPIs (secciones 1 a 3) |
| Comprensión de los datos | Carga, partición sin fuga de información y EDA |
| Preparación de los datos | Reagrupación de clases, normalización, augmentation, pesos de clase |
| Modelado | MLP de referencia y CNN; búsqueda de hiperparámetros; regularización |
| Evaluación | Métricas en test, intervalos bootstrap, ROC-AUC, validación cruzada, análisis de errores, XAI y auditoría de sesgos |
| Despliegue | Modelo guardado (`.keras` + JSON de metadatos), recarga y función de predicción para imágenes nuevas |

## 7. Modelos desarrollados

| | MLP (referencia) | CNN (final) |
|---|---|---|
| Arquitectura | `Flatten` → Dense 256 → 128 → 64 → 3, con Batch Normalization y Dropout | 3 bloques `Conv2D(3×3)` + Batch Normalization + `MaxPooling`, `GlobalAveragePooling2D`, Dense 128, Dropout 0,5, Dense 3 (*softmax*) |
| Filtros | — | 64 · 64 · 128 |
| Parámetros | 17.323.395 (≈ 66 MB) | **130.499** (≈ 510 KB) |
| Optimizador / pérdida | Adam (1e-3) / entropía cruzada | Adam (5e-4) / entropía cruzada |
| Parada | *Early Stopping* (paciencia 5) | *Early Stopping* (paciencia 7) + `ReduceLROnPlateau` |

Ambos modelos usan los mismos generadores, la misma partición y los mismos pesos de clase, hasta 30 épocas.

## 8. Optimización de hiperparámetros y técnicas aplicadas

* **Búsqueda:** Random Search (Keras Tuner) con 5 de 288 combinaciones posibles, 10 épocas por prueba y objetivo `val_accuracy`. Duró 1 h 20 min.
* **Configuración seleccionada:** filtros 64-64-128, 128 unidades densas, Dropout 0,5 y `learning_rate = 5e-4` (`val_accuracy` = 0,900 en la búsqueda). Las dos mejores pruebas difieren en una sola imagen de validación.
* **Regularización:** *data augmentation*, Batch Normalization, *Global Average Pooling*, Dropout, pesos de clase, *Early Stopping* y `ReduceLROnPlateau`.
* **Entrenamiento final de la CNN:** 41,7 min, 30 épocas; se restauró la época 28 (`val_loss` 0,159; `val_accuracy` 0,950). La brecha entre entrenamiento y validación es de ≈ 1 punto en esa época: sobreajuste leve y controlado.
* **MLP:** se detuvo en la época 9 (mejor época: 4), con entrenamiento y validación en ≈ 0,66: subajuste.

## 9. Evaluación de resultados

**Test (3.000 imágenes):**

| Métrica | MLP | CNN |
|---|---|---|
| *Accuracy* (IC 95 %) | 0,68 (0,661 – 0,693) | **0,948** (0,940 – 0,956) |
| F1 macro (IC 95 %) | 0,56 (0,544 – 0,581) | **0,94** (0,927 – 0,947) |
| ROC-AUC macro | 0,815 | **0,993** |
| Recall / F1 de `mar` | 0,16 / 0,25 | **0,94 / 0,89** |
| Errores | 969 | **157** |

**Validación cruzada (k = 3), F1 macro:** CNN 0,887 ± 0,027 frente a MLP 0,615 ± 0,023. La CNN fue superior en los tres folds.

**Matriz de confusión de la CNN** (filas = real, columnas = predicho):

| | ciudad | mar | naturaleza |
|---|---|---|---|
| ciudad | 915 | 11 | 12 |
| mar | 11 | 480 | 19 |
| naturaleza | 22 | 82 | 1.448 |

**Análisis de errores y explicabilidad.** El error más frecuente es `naturaleza → mar` (82 de 157). Los errores se concentran en escenas mixtas (atardeceres, lagos de montaña, estructuras sobre el agua). En los 4 casos analizados, Grad-CAM y LIME señalan que el modelo se apoyó en estructuras, horizonte o vegetación y no en el agua que define a `mar`; SHAP ubica sus mayores aportes aproximadamente en las mismas zonas, aunque con valores muy pequeños. Son solo 7 imágenes, por lo que es una hipótesis y no una prueba general.

**Despliegue.** El modelo se guarda como `models/cnn_intel_3clases.keras` junto con un JSON de metadatos (clases, preprocesamiento, umbral, semilla, métricas). Se recarga desde disco y se usa con `predecir_imagen(ruta)`. Con umbral de confianza 0,80, el 92,6 % de las imágenes de test se clasifica de forma automática con una *accuracy* de 97,2 % en ellas. Aun así, 77 de los 157 errores tienen confianza ≥ 0,80 y pasan sin revisión.

## 10. Conclusiones, limitaciones y recomendaciones

**Conclusiones**
* La CNN cumple los KPIs técnicos y supera a la MLP en todas las métricas, con ≈ 133 veces menos parámetros: lo que importa es que la arquitectura respete la estructura espacial de la imagen.
* `mar`, la clase minoritaria, es la más sensible: la MLP casi no la detecta (recall 0,16) y en la CNN es la de menor F1 (0,89).
* El modelo es suficiente para un uso asistido: clasificación automática con revisión humana de las predicciones inciertas.

**Limitaciones**
* Se evaluaron 5 de 288 combinaciones de hiperparámetros, y la MLP no se optimizó con búsqueda.
* No se hizo estudio de ablación: el aporte individual de cada técnica de regularización no está medido por separado.
* La explicabilidad se hizo con 7 imágenes, y LIME y SHAP son aproximaciones.
* No se probaron fotos externas al dataset ni se midió el KPI de tiempo de catalogación.
* Un error puede tener confianza alta, por lo que el umbral reduce el riesgo pero no lo elimina.

**Recomendaciones para el negocio**
1. Desplegar la CNN con umbral de confianza (0,80 como punto de partida) y revisión humana de lo que quede bajo el umbral.
2. Priorizar más datos de `mar` y de escenas mixtas, además de *augmentation* específico para esos casos.
3. Probar el modelo con fotos reales de la plataforma antes de usarlo en producción y medir el tiempo de catalogación real.
4. Monitorear periódicamente el desempeño por clase, en especial `mar`.

---

## Estructura del proyecto y reproducción

```
proyecto/
├── README.md
├── data/                      # dataset Intel Image Classification (seg_train, seg_test, seg_pred)
├── notebooks/
│   └── notebook_final_v3.ipynb
├── models/
│   ├── cnn_intel_3clases.keras
│   └── cnn_intel_3clases_meta.json
└── images/                    # figuras exportadas del notebook (curvas, matrices, Grad-CAM, LIME, SHAP)
```

**Cómo reproducir (Kaggle):**
1. Crear un notebook en Kaggle, activar Internet y agregar como *input* el dataset *Intel Image Classification*.
2. Subir `notebook_final_v3.ipynb` y ejecutar de arriba hacia abajo. Las rutas del notebook apuntan a `/kaggle/input/datasets/angelpimiento/intel-image-classification/`; si se usa otra copia del dataset, ajustar esa ruta en la celda de carga.
3. La semilla (`SEED = 42`) fija la partición y la inicialización. El pipeline es reanudable: los entrenamientos largos se cargan desde disco si ya existen.
4. Los resultados se guardan en `/kaggle/working/` (el modelo en `models/`), descargables desde la pestaña *Output*.

**Entorno:** Python con TensorFlow 2.21.0 (versión usada en la ejecución), Keras Tuner, scikit-learn, LIME y SHAP.

**Referencia del dataset:** Bansal, P. (2019). *Intel Image Classification*. Kaggle. **Descargar antes de ejecutar, no se pudo subir a gitub por el limite de peso por archivo**
