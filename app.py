import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import re

# ==========================================
# CONFIG & LOAD ASSETS
# ==========================================
st.set_page_config(page_title="Movie Mood Curator", layout="wide")

# Fungsi Load Model (Cached agar cepat)
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('best_sentiment_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return model, vectorizer
    except:
        return None, None

model, vectorizer = load_assets()

# Preprocessing Function (Harus sama dengan saat training)
def clean_text_simple(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    return text

# ==========================================
# UI / UX DESIGN [cite: 47]
# ==========================================
st.title("🎬 Movie Mood Curator")
st.markdown("### ANALISA SENTIMEN ULASAN PENONTON FILM UNTUK KURASI FILM BERBASIS MOOD PENGGUNA")
st.markdown("Project Data Science & Generative AI - Kelompok 9")

# Sidebar
st.sidebar.header("Tentang Project")
st.sidebar.info("""
Aplikasi ini menggunakan Machine Learning untuk mendeteksi sentimen ulasan film.
Model Terbaik yang digunakan: **Linear SVC / Logistic Regression** (Sesuai hasil training).
""")

# ==========================================
# MAIN APP
# ==========================================

# Tab untuk fitur
tab1, tab2 = st.tabs(["🔮 Prediksi Mood", "📊 Info Dataset"])

with tab1:
    st.subheader("Cek Mood Penonton Film berdasarkan Ulasan")
    
    user_input = st.text_area("Masukkan Ulasan Film (Bahasa Inggris):", height=150, 
                              placeholder="Example: The movie was absolutely fantastic! The plot was thrilling...")
    
    if st.button("Analisa Sentimen"):
        if user_input and model and vectorizer:
            # Preprocess & Predict
            clean_input = clean_text_simple(user_input)
            vec_input = vectorizer.transform([clean_input]).toarray()
            prediction = model.predict(vec_input)
            
            # --- BAGIAN PERBAIKAN LOGIC CONFIDENCE ---
            try:
                if hasattr(model, "decision_function"):
                    # Untuk SVM (Outputnya berupa skor, bukan probabilitas 0-1)
                    raw_score = model.decision_function(vec_input)
                    score_val = float(raw_score[0]) 
                    # Normalisasi kasar agar masuk range 0.0 - 1.0 untuk progress bar
                    confidence = (score_val + 2) / 4 
                else:
                    # Untuk model lain yang punya predict_proba
                    probs = model.predict_proba(vec_input)
                    confidence = float(probs[0][1]) # Ambil probabilitas kelas positif
            except Exception as e:
                # Fallback jika terjadi error matematika, set default 0.5
                confidence = 0.5
            
            # Pastikan angka benar-benar di antara 0.0 dan 1.0 (Syarat wajib st.progress)
            confidence = min(max(confidence, 0.0), 1.0)
            # ------------------------------------------

            # Logic Mood Mapping
            if prediction[0] == 1:
                sentiment = "POSITIF"
                mood = "Happy / Excited / Inspired 😄"
                color = "green"
            else:
                sentiment = "NEGATIF"
                mood = "Sad / Disappointed / Tense 😔"
                color = "red"
            
            # Tampilkan Hasil
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"### Sentimen: :{color}[{sentiment}]")
                st.metric("Mood Pengguna", mood)
            
            with col2:
                st.write("Confidence Score:")
                st.progress(confidence)

        elif not model:
            st.error("Model belum dimuat. Pastikan file .pkl ada di folder yang sama.")
        else:
            st.warning("Silakan masukkan teks ulasan terlebih dahulu.")

with tab2:
    st.subheader("📊 Evaluasi & Perbandingan Model")
    st.write("Berikut adalah hasil eksperimen pelatihan menggunakan 20.000 data ulasan.")

    # Contoh Data Dummy (Ganti angka ini sesuai output Colab kamu nanti!)
    data_komparasi = {
        'Model': ['Linear SVC', 'Logistic Regression', 'Multinomial NB', 'Random Forest'],
        'Accuracy': ['90.9%', '90.7%', '88.1%', '86.7%'],
        'Precision': ['0.90', '0.89', '0.87', '0.87'],
        'Recall': ['0.91', '0.92', '0.89', '0.86'],
        'Keterangan': ['Best Model', 'Good', 'Fast but lower acc', 'Slow training']
    }
    
    df_show = pd.DataFrame(data_komparasi)
    st.table(df_show)

    st.info("Kesimpulan: Model Linear SVC dipilih karena memiliki akurasi tertinggi dan performa yang seimbang antara Precision dan Recall.")

# Footer
st.markdown("---")
st.caption("Final Project Celerates Batch 3 - 2025")