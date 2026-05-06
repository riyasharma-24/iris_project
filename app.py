"""
app.py
======
Flask Web Server — Iris Flower Classification Dashboard
Run:  python app.py
Open: http://localhost:5000
"""

import os, json, pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ── Load model & metadata ─────────────────────────────────────────────────────
def load_assets():
    with open('models/model.pkl', 'rb')  as f: model  = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f: scaler = pickle.load(f)
    with open('models/stats.json')       as f: stats  = json.load(f)
    return model, scaler, stats

try:
    model, scaler, stats = load_assets()
    print("✅ Model loaded successfully")
except FileNotFoundError:
    print("❌ Run train_model.py first!")
    model = scaler = stats = None

CLASS_INFO = {
    'setosa': {
        'emoji': '🌸',
        'color': '#00d4aa',
        'desc': 'Iris Setosa is the smallest of the three species. It has distinctively small petals and is easily separable from the other two species. Found in Arctic and subarctic regions.',
        'features': 'Small petals · Short sepal · Easy to classify'
    },
    'versicolor': {
        'emoji': '💜',
        'color': '#1e9bff',
        'desc': 'Iris Versicolor (Blue Flag) has medium-sized flowers with beautiful blue-violet petals. It grows in wet meadows and along streams across North America.',
        'features': 'Medium petals · Balanced proportions · Native to North America'
    },
    'virginica': {
        'emoji': '🌺',
        'color': '#f59e42',
        'desc': 'Iris Virginica is the largest species with the biggest petals and sepals. It produces beautiful violet-blue flowers and thrives in wet, swampy environments.',
        'features': 'Large petals · Longest sepal · Swamp habitat'
    }
}

@app.route('/')
def index():
    return render_template('index.html', stats=stats, class_info=CLASS_INFO)

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model not loaded. Run train_model.py first.'}), 500
    try:
        data = request.get_json()
        features = [
            float(data['sepal_length']),
            float(data['sepal_width']),
            float(data['petal_length']),
            float(data['petal_width']),
        ]
        # Validate ranges
        ranges = [(4.0,8.0),(1.5,5.0),(1.0,7.5),(0.1,3.5)]
        for val, (lo, hi), name in zip(features, ranges,
            ['Sepal Length','Sepal Width','Petal Length','Petal Width']):
            if not (lo <= val <= hi):
                return jsonify({'error': f'{name} should be between {lo} and {hi} cm'}), 400

        X_input = scaler.transform([features])
        pred    = model.predict(X_input)[0]
        proba   = model.predict_proba(X_input)[0]
        name    = stats['class_names'][pred]

        return jsonify({
            'species':     name,
            'confidence':  round(float(proba[pred]) * 100, 1),
            'probabilities': {
                stats['class_names'][i]: round(float(p)*100, 1)
                for i, p in enumerate(proba)
            },
            'info': CLASS_INFO[name]
        })
    except (KeyError, ValueError) as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/stats')
def api_stats():
    return jsonify(stats)

if __name__ == '__main__':
    if not model:
        print("\n⚠️  Please run train_model.py first!\n")
    else:
        print("\n" + "="*50)
        print("  🌸 Iris Classification Dashboard")
        print("  🌐 Open: http://localhost:5000")
        print("="*50 + "\n")
    app.run(debug=True, port=5000)
