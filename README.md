# Chest X-ray Classification: Handcrafted Descriptors vs. Convolutional Neural Networks

A comparative study for detecting **pneumonia** in chest X-rays (NORMAL vs. PNEUMONIA). It compares two approaches: handcrafted shape and texture descriptors with traditional classifiers, and a convolutional neural network (CNN) trained end to end.

---

## Research question

How competitive are classical computer-vision descriptors against deep learning in a medical-imaging diagnosis task? What information does each family of descriptors capture?

## Methodology

1. **Exploratory analysis and preprocessing**: size normalization, local CLAHE equalization, denoising, and moderate data augmentation (CNN only).
2. **Shape descriptors**: HOG, Hu moments, Fourier descriptors and contour features (area, perimeter, circularity, eccentricity).
3. **Texture descriptors**: LBP, GLCM (contrast, correlation, energy, homogeneity), Gabor filters and first-order statistics.
4. **Classical classification**: feature scaling, optional dimensionality reduction (PCA), and SVM (linear, RBF, polynomial), Random Forest, k-NN and logistic regression models, evaluated with stratified cross-validation.
5. **Deep learning**: a CNN trained with early stopping. The best model is saved to `resultados/models/best_chest_cnn.pth`.
6. **Evaluation**: Accuracy, Precision, Recall, F1, AUC-ROC and confusion matrices.

## Results (cross-validation, handcrafted descriptors)

| Model | Accuracy | F1 | AUC-ROC |
|---|---|---|---|
| **Polynomial SVM** | **0.979 ± 0.005** | **0.986** | **0.998** |
| RBF SVM | 0.978 ± 0.004 | 0.985 | 0.998 |
| Linear SVM | 0.971 ± 0.006 | 0.980 | 0.996 |
| Logistic Regression | 0.970 ± 0.005 | 0.979 | 0.995 |
| k-NN | 0.961 ± 0.004 | 0.973 | 0.990 |
| Random Forest | 0.754 ± 0.003 | 0.858 | 0.974 |

**Findings:**
- With good descriptors, SVMs (especially with polynomial and RBF kernels) perform best among the classical classifiers, with an AUC close to 1.
- The correlation map shows that LBP, GLCM, Gabor and global statistics are **not redundant**: each family captures different properties of lung tissue.

The full analysis, with figures and the CNN comparison, is in the web report (in Spanish) at [`index.html`](https://jogarzonpa-lang.github.io/chest-xray-classification-descriptors-vs-cnn/).

## Project structure

```
proyecto-imagenes-medicas/
├── main.ipynb                 # end-to-end reproducible notebook
├── requirements.txt
├── data/                      # raw/ and processed/ (train, val, test)
├── resultados/                # figures, tables and models
└── src/
    ├── descriptores_forma/    # HOG, Hu, Fourier, contours
    ├── descriptores_textura/  # LBP, GLCM, Gabor, first-order stats
    ├── clasificacion/         # feature-matrix construction
    └── parte_1/               # preprocessing
```

## Data

Public chest X-ray dataset (*Chest X-Ray Images — Pneumonia*). The original files go in `data/raw/chest_xray/`, keeping the `train/ val/ test/` split.

## How to run

```bash
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\Activate.ps1
pip install -r proyecto-imagenes-medicas/requirements.txt
jupyter notebook proyecto-imagenes-medicas/main.ipynb
```

## Future work

- CNN explainability with Grad-CAM.
- A final benchmark that puts every approach side by side in one table.
- Unit tests for the descriptor extractors.

**Tech stack:** Python · OpenCV · scikit-image · scikit-learn · PyTorch · Pandas · Matplotlib

---

### Authorship

Team project developed at Universidad Nacional de Colombia (Medellín) by **José Sebastián Garzón Parra**, Santiago Betancur Montoya, Reinaldo David López Narváez and Mónica Paola Vargas Tirado.
**My main contribution:** implementation of the shape descriptors (HOG, Hu moments and contour features) and writing the technical report.
