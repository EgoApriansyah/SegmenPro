from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import json
import os

app = Flask(__name__)

# ─── Load Model ───────────────────────────────────────────────
BASE = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE, 'models')

kmeans  = joblib.load(os.path.join(MODEL_DIR, 'kmeans_model.pkl'))
scaler  = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
le      = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))

with open(os.path.join(MODEL_DIR, 'model_info.json')) as f:
    model_info = json.load(f)

# ─── Label & Deskripsi Klaster ────────────────────────────────
CLUSTER_LABELS = {
    0: {'nama': 'Standar', 'emoji': '📊',
        'deskripsi': 'Pelanggan dengan pendapatan dan pengeluaran rata-rata.',
        'rekomendasi': 'Tawarkan program loyalitas dan diskon berkala.'},
    1: {'nama': 'Pendapatan Tinggi, Pengeluaran Tinggi', 'emoji': '💎',
        'deskripsi': 'Segmen premium — pendapatan tinggi dan senang berbelanja.',
        'rekomendasi': 'Layanan VIP, produk eksklusif, dan program reward.'},
    2: {'nama': 'Pendapatan Rendah, Pengeluaran Tinggi', 'emoji': '🛍️',
        'deskripsi': 'Pelanggan impulsif — sering belanja meski pendapatan terbatas.',
        'rekomendasi': 'Tawarkan cicilan dan flash sale.'},
    3: {'nama': 'Pendapatan Tinggi, Pengeluaran Rendah', 'emoji': '💰',
        'deskripsi': 'Pelanggan hemat — punya daya beli tinggi tapi jarang belanja.',
        'rekomendasi': 'Kampanye eksklusif dan penawaran produk berkualitas.'},
    4: {'nama': 'Pendapatan Rendah, Pengeluaran Rendah', 'emoji': '😐',
        'deskripsi': 'Segmen pasif — pendapatan dan pengeluaran rendah.',
        'rekomendasi': 'Promo besar-besaran dan voucher diskon pertama.'},
}

def get_cluster_info(cluster_id):
    """Ambil info klaster; fallback jika index tidak ada."""
    return CLUSTER_LABELS.get(cluster_id, {
        'nama': f'Klaster {cluster_id}',
        'emoji': '🔵',
        'deskripsi': 'Segmen pelanggan.',
        'rekomendasi': 'Analisis lebih lanjut diperlukan.'
    })

# ─── Routes ───────────────────────────────────────────────────
@app.route('/')
def index():
    centers = model_info['cluster_centers']
    centers_original = scaler.inverse_transform(centers)

    cluster_data = []
    for i, c in enumerate(centers_original):
        info = get_cluster_info(i)
        cluster_data.append({
            'id': i,
            'nama': info['nama'],
            'emoji': info['emoji'],
            'avg_income': round(float(c[0]), 1),
            'avg_spending': round(float(c[1]), 1),
            'deskripsi': info['deskripsi'],
            'rekomendasi': info['rekomendasi']
        })

    return render_template('index.html',
                           n_clusters=model_info['n_clusters'],
                           features=model_info['features'],
                           cluster_data=cluster_data,
                           model_info=model_info)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        annual_income  = float(request.form['annual_income'])
        spending_score = float(request.form['spending_score'])
        age            = int(request.form['age'])
        gender         = request.form['gender']

        # Validasi input
        if not (0 <= spending_score <= 100):
            raise ValueError('Spending score harus 0–100')
        if not (15 <= annual_income <= 200):
            raise ValueError('Annual income harus 15–200 k$')
        if not (15 <= age <= 80):
            raise ValueError('Usia harus 15–80 tahun')

        # Prediksi
        X_input  = np.array([[annual_income, spending_score]])
        X_scaled = scaler.transform(X_input)
        cluster  = int(kmeans.predict(X_scaled)[0])

        # Jarak ke semua centroid
        distances = kmeans.transform(X_scaled)[0]
        confidence = float((1 - distances[cluster] / distances.sum()) * 100)

        cluster_info = get_cluster_info(cluster)

        return render_template('result.html',
            cluster=cluster,
            cluster_info=cluster_info,
            annual_income=annual_income,
            spending_score=spending_score,
            age=age,
            gender=gender,
            confidence=round(confidence, 1),
            n_clusters=model_info['n_clusters']
        )
    except Exception as e:
        return render_template('index.html',
                               error=str(e),
                               n_clusters=model_info['n_clusters'],
                               features=model_info['features'])

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint untuk prediksi JSON."""
    try:
        data = request.get_json()
        annual_income  = float(data['annual_income'])
        spending_score = float(data['spending_score'])

        X_input  = np.array([[annual_income, spending_score]])
        X_scaled = scaler.transform(X_input)
        cluster  = int(kmeans.predict(X_scaled)[0])
        distances = kmeans.transform(X_scaled)[0]
        confidence = float((1 - distances[cluster] / distances.sum()) * 100)

        cluster_info = get_cluster_info(cluster)
        return jsonify({
            'cluster': cluster,
            'cluster_name': cluster_info['nama'],
            'emoji': cluster_info['emoji'],
            'deskripsi': cluster_info['deskripsi'],
            'rekomendasi': cluster_info['rekomendasi'],
            'confidence': round(confidence, 1)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5000)
