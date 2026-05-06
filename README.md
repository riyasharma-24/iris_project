# 🌸 IrisAI — Iris Flower Classification Dashboard
## Task 1: Machine Learning Classification with Scikit-learn

---

## ⚡ SETUP — 3 Steps Only

### Step 1 — Install libraries
```bash
pip install flask scikit-learn pandas numpy matplotlib seaborn
```

### Step 2 — Train the model (run ONCE)
```bash
python train_model.py
```
This will:
- Load the Iris dataset (150 samples, 4 features, 3 species)
- Train 4 models: Random Forest, SVM, KNN, Decision Tree
- Generate 4 beautiful charts (confusion matrix, feature importance, etc.)
- Save the best model to `models/` folder

### Step 3 — Start the dashboard
```bash
python app.py
```
Open browser: **http://localhost:5000**

---

## 📁 Project Files

| File | Purpose |
|------|---------|
| `train_model.py` | ML training script — trains & evaluates all models |
| `app.py` | Flask web server |
| `templates/index.html` | Full dashboard UI |
| `requirements.txt` | Python dependencies |
| `models/model.pkl` | Saved best ML model |
| `models/scaler.pkl` | Feature scaler |
| `models/stats.json` | Dataset & model statistics |
| `static/images/` | Generated charts |

---

## ✅ Task Requirements Covered

| Requirement | Implementation |
|-------------|---------------|
| Iris flowers (setosa, versicolor, virginica) | ✅ All 3 species with info cards |
| Train ML model | ✅ 4 models trained & compared |
| Use Scikit-learn | ✅ RandomForest, SVM, KNN, Decision Tree |
| Evaluate accuracy & performance | ✅ Accuracy, Precision, Recall, F1, CV Score |
| Basic classification concepts | ✅ Confusion matrix, feature importance charts |

---

## 🌐 Dashboard Features

- **Live Prediction** — Adjust sliders, get instant species classification
- **Quick Presets** — One-click typical measurements for each species
- **Model Analytics** — 4 ML charts + model comparison table
- **Species Guide** — Detailed info on all 3 Iris species
- **Dataset Stats** — Distribution, feature statistics

---

## 📊 Models Trained

1. **Random Forest** — Ensemble of decision trees (usually best)
2. **SVM** — Support Vector Machine with RBF kernel
3. **KNN** — K-Nearest Neighbors (k=5)
4. **Decision Tree** — Max depth 4

Dataset: [UCI Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris)
