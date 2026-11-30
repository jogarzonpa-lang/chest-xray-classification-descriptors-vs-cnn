# Clasificación de radiografías de tórax: descriptores clásicos frente a redes neuronales convolucionales

Estudio comparativo para detectar **neumonía** en radiografías de tórax (NORMAL vs. PNEUMONIA). Compara dos enfoques: descriptores de forma y textura diseñados a mano junto con clasificadores tradicionales, y una red neuronal convolucional (CNN) entrenada de extremo a extremo.

---

## Pregunta de investigación

¿Qué tan competitivos son los descriptores clásicos de visión por computador frente al aprendizaje profundo en una tarea de diagnóstico médico por imagen? ¿Qué información aporta cada familia de descriptores?

## Metodología

1. **Análisis exploratorio y preprocesamiento**: normalización de tamaño, ecualización local CLAHE, reducción de ruido y aumentos de datos moderados (solo para la CNN).
2. **Descriptores de forma**: HOG, momentos de Hu, descriptores de Fourier y medidas del contorno (área, perímetro, circularidad y excentricidad).
3. **Descriptores de textura**: LBP, GLCM (contraste, correlación, energía y homogeneidad), filtros de Gabor y estadísticas de primer orden.
4. **Clasificación clásica**: normalización, reducción de dimensión opcional (PCA) y modelos SVM (lineal, RBF y polinomial), Random Forest, k-NN y regresión logística, evaluados con validación cruzada estratificada.
5. **Deep learning**: CNN entrenada con *early stopping*. El mejor modelo se guarda en `resultados/models/best_chest_cnn.pth`.
6. **Evaluación**: Accuracy, Precision, Recall, F1, AUC-ROC y matrices de confusión.

## Resultados (validación cruzada, descriptores clásicos)

| Modelo | Accuracy | F1 | AUC-ROC |
|---|---|---|---|
| **SVM polinomial** | **0.979 ± 0.005** | **0.986** | **0.998** |
| SVM RBF | 0.978 ± 0.004 | 0.985 | 0.998 |
| SVM lineal | 0.971 ± 0.006 | 0.980 | 0.996 |
| Regresión logística | 0.970 ± 0.005 | 0.979 | 0.995 |
| k-NN | 0.961 ± 0.004 | 0.973 | 0.990 |
| Random Forest | 0.754 ± 0.003 | 0.858 | 0.974 |

**Hallazgos:**
- Con buenos descriptores, los SVM (en especial con kernel polinomial y RBF) logran el mejor desempeño entre los clasificadores clásicos, con AUC cercano a 1.
- El mapa de correlación muestra que LBP, GLCM, Gabor y las estadísticas globales **no son redundantes**: cada familia captura propiedades distintas del tejido pulmonar.

El análisis completo, con figuras y comparación con la CNN, está en [`index.html`](index.html).

## Estructura

```
proyecto-imagenes-medicas/
├── main.ipynb                 # notebook reproducible de principio a fin
├── requirements.txt
├── data/                      # raw/ y processed/ (train, val, test)
├── resultados/                # figuras, tablas y modelos
└── src/
    ├── descriptores_forma/    # HOG, Hu, Fourier, contornos
    ├── descriptores_textura/  # LBP, GLCM, Gabor, primer orden
    ├── clasificacion/         # construcción de la matriz de features
    └── parte_1/               # preprocesamiento
```

## Datos

Conjunto público de radiografías de tórax (*Chest X-Ray Images — Pneumonia*). Los archivos originales van en `data/raw/chest_xray/`, respetando la partición `train/ val/ test/`.

## Cómo ejecutarlo

```bash
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\Activate.ps1
pip install -r proyecto-imagenes-medicas/requirements.txt
jupyter notebook proyecto-imagenes-medicas/main.ipynb
```

## Trabajo futuro

- Explicabilidad de la CNN con Grad-CAM.
- Benchmark final que reúna en una tabla todos los enfoques.
- Pruebas unitarias para los extractores de descriptores.

**Tecnologías:** Python · OpenCV · scikit-image · scikit-learn · PyTorch · Pandas · Matplotlib

---

### Autoría

Proyecto desarrollado en equipo en la Universidad Nacional de Colombia, Sede Medellín, por **Jose Sebastián Garzón Parra**, Santiago Betancur Montoya, Reinaldo David López Narváez y Mónica Paola Vargas Tirado.
**Mi aporte principal:** la implementación de los descriptores de forma (HOG, momentos de Hu y medidas del contorno) y la redacción del informe.
