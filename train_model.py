"""
train_model.py
==============
Trains the Iris Flower Classification model using scikit-learn.
Run this ONCE before starting app.py to generate model files.

Usage:  python train_model.py
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score,
                             recall_score, f1_score)

os.makedirs('static/images', exist_ok=True)
os.makedirs('models', exist_ok=True)

# ── Load Dataset ─────────────────────────────────────────────────────────────
print("\n📂 Loading Iris dataset...")
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)
class_names = list(iris.target_names)   # ['setosa','versicolor','virginica']

print(f"   ✅ {len(X)} samples, {X.shape[1]} features, {len(class_names)} classes")
print(f"   Classes: {class_names}")

# ── Train/Test Split ──────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Train Multiple Models ─────────────────────────────────────────────────────
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM':           SVC(kernel='rbf', probability=True, random_state=42),
    'KNN':           KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(max_depth=4, random_state=42),
}

print("\n🤖 Training models...")
results = {}
best_name, best_score, best_model = '', 0, None

for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    acc    = accuracy_score(y_test, y_pred)
    cv     = cross_val_score(model, scaler.transform(X), y, cv=5).mean()
    prec   = precision_score(y_test, y_pred, average='weighted')
    rec    = recall_score(y_test, y_pred, average='weighted')
    f1     = f1_score(y_test, y_pred, average='weighted')

    results[name] = {
        'accuracy':   round(acc  * 100, 2),
        'cv_score':   round(cv   * 100, 2),
        'precision':  round(prec * 100, 2),
        'recall':     round(rec  * 100, 2),
        'f1':         round(f1   * 100, 2),
    }
    print(f"   {name:20s} → Acc: {acc*100:.1f}%  CV: {cv*100:.1f}%")

    if acc > best_score:
        best_score = acc
        best_name  = name
        best_model = model

print(f"\n🏆 Best model: {best_name} ({best_score*100:.1f}%)")

# ── Confusion Matrix ──────────────────────────────────────────────────────────
print("\n📊 Generating charts...")
y_pred_best = best_model.predict(X_test_s)
cm = confusion_matrix(y_test, y_pred_best)

fig, ax = plt.subplots(figsize=(7, 5.5))
fig.patch.set_facecolor('#0d1b2a')
ax.set_facecolor('#0d1b2a')

sns.heatmap(cm,
    annot=True, fmt='d', cmap='YlOrRd',
    xticklabels=['Setosa','Versicolor','Virginica'],
    yticklabels=['Setosa','Versicolor','Virginica'],
    linewidths=2, linecolor='#0d1b2a',
    annot_kws={'size':16, 'weight':'bold', 'color':'white'},
    ax=ax, cbar_kws={'shrink': 0.8}
)
ax.set_title('Confusion Matrix — Best Model', fontsize=14, color='white',
             fontweight='bold', pad=16)
ax.set_xlabel('Predicted Label', fontsize=11, color='#a0c4ff', labelpad=10)
ax.set_ylabel('True Label', fontsize=11, color='#a0c4ff', labelpad=10)
ax.tick_params(colors='#a0c4ff', labelsize=10)
for spine in ax.spines.values():
    spine.set_edgecolor('#1e3a5f')
plt.tight_layout()
plt.savefig('static/images/confusion_matrix.png', dpi=130,
            bbox_inches='tight', facecolor='#0d1b2a')
plt.close()

# ── Model Comparison Bar Chart ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor('#0d1b2a')
ax.set_facecolor('#0d1b2a')

names  = list(results.keys())
accs   = [results[n]['accuracy'] for n in names]
colors = ['#00d4aa' if n == best_name else '#1e6fa8' for n in names]

bars = ax.bar(names, accs, color=colors, width=0.55,
              edgecolor='#0d1b2a', linewidth=1.5)
for bar, val in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{val}%', ha='center', va='bottom',
            fontsize=12, fontweight='bold', color='white')

ax.set_ylim(80, 102)
ax.set_title('Model Accuracy Comparison', fontsize=14,
             color='white', fontweight='bold', pad=14)
ax.set_ylabel('Accuracy (%)', color='#a0c4ff', fontsize=11)
ax.tick_params(colors='#a0c4ff', labelsize=10)
ax.set_facecolor('#0d1b2a')
for spine in ax.spines.values():
    spine.set_edgecolor('#1e3a5f')
ax.yaxis.grid(True, color='#1e3a5f', linestyle='--', alpha=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig('static/images/model_comparison.png', dpi=130,
            bbox_inches='tight', facecolor='#0d1b2a')
plt.close()

# ── Feature Importance (Random Forest) ───────────────────────────────────────
rf = models['Random Forest']
importances = rf.feature_importances_
feat_names  = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']

fig, ax = plt.subplots(figsize=(8, 4.5))
fig.patch.set_facecolor('#0d1b2a')
ax.set_facecolor('#0d1b2a')

sorted_idx  = np.argsort(importances)[::-1]
sorted_feat = [feat_names[i] for i in sorted_idx]
sorted_imp  = importances[sorted_idx]
bar_colors  = ['#00d4aa','#1e9bff','#f59e42','#e74c6e']

bars = ax.barh(sorted_feat[::-1], sorted_imp[::-1]*100,
               color=bar_colors[::-1], edgecolor='#0d1b2a', height=0.5)
for bar, val in zip(bars, sorted_imp[::-1]*100):
    ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
            f'{val:.1f}%', va='center', fontsize=11,
            fontweight='bold', color='white')

ax.set_title('Feature Importance (Random Forest)', fontsize=14,
             color='white', fontweight='bold', pad=14)
ax.set_xlabel('Importance (%)', color='#a0c4ff', fontsize=11)
ax.tick_params(colors='#a0c4ff', labelsize=11)
for spine in ax.spines.values():
    spine.set_edgecolor('#1e3a5f')
ax.xaxis.grid(True, color='#1e3a5f', linestyle='--', alpha=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig('static/images/feature_importance.png', dpi=130,
            bbox_inches='tight', facecolor='#0d1b2a')
plt.close()

# ── Pairplot-style scatter (Petal L vs Petal W) ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.patch.set_facecolor('#0d1b2a')
colors3 = ['#00d4aa', '#1e9bff', '#f59e42']
labels3 = ['Setosa', 'Versicolor', 'Virginica']

for idx, (ax, (xi, yi, xl, yl)) in enumerate(zip(axes, [
    (0, 1, 'Sepal Length (cm)', 'Sepal Width (cm)'),
    (2, 3, 'Petal Length (cm)', 'Petal Width (cm)')
])):
    ax.set_facecolor('#0d1b2a')
    for cls, c, lbl in zip([0,1,2], colors3, labels3):
        mask = (y == cls)
        ax.scatter(X.iloc[mask, xi], X.iloc[mask, yi],
                   c=c, label=lbl, alpha=0.85, s=60, edgecolors='white', linewidths=0.4)
    ax.set_xlabel(xl, color='#a0c4ff', fontsize=10)
    ax.set_ylabel(yl, color='#a0c4ff', fontsize=10)
    ax.tick_params(colors='#a0c4ff', labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor('#1e3a5f')
    ax.grid(True, color='#1e3a5f', alpha=0.5, linestyle='--')
    ax.legend(fontsize=9, labelcolor='white',
              facecolor='#162032', edgecolor='#1e3a5f')

fig.suptitle('Iris Feature Distribution by Species', fontsize=14,
             color='white', fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('static/images/scatter_plot.png', dpi=130,
            bbox_inches='tight', facecolor='#0d1b2a')
plt.close()

# ── Save model & metadata ─────────────────────────────────────────────────────
with open('models/model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Dataset stats for dashboard
stats = {
    'total_samples':  int(len(X)),
    'train_samples':  int(len(X_train)),
    'test_samples':   int(len(X_test)),
    'num_features':   int(X.shape[1]),
    'num_classes':    3,
    'class_names':    class_names,
    'best_model':     best_name,
    'best_accuracy':  round(best_score * 100, 2),
    'models':         results,
    'feature_names':  feat_names,
    'class_dist':     {lbl: int((y == i).sum()) for i, lbl in enumerate(class_names)},
    'feature_stats':  {
        col.replace(' (cm)','').replace('sepal ','Sepal ').replace('petal ','Petal '): {
            'mean': round(float(X[col].mean()), 2),
            'std':  round(float(X[col].std()),  2),
            'min':  round(float(X[col].min()),  2),
            'max':  round(float(X[col].max()),  2),
        } for col in X.columns
    }
}
with open('models/stats.json', 'w') as f:
    json.dump(stats, f, indent=2)

print("\n✅ All done!")
print("   models/model.pkl     — trained model")
print("   models/scaler.pkl    — feature scaler")
print("   models/stats.json    — dataset stats")
print("   static/images/       — 4 charts generated")
print("\n🚀 Now run:  python app.py")
print("   Open:     http://localhost:5000\n")
