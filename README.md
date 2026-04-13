# Prediksi Pendapatan >50K Menggunakan Data Sensus AS

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-green.svg)](https://xgboost.readthedocs.io/)

## 📌 Gambaran Umum

Proyek ini bertujuan membangun model klasifikasi untuk memprediksi apakah pendapatan tahunan seseorang melebihi $50.000 berdasarkan data demografis dan ketenagakerjaan dari sensus AS tahun 1994. Model terbaik yang dihasilkan adalah **XGBoost** dengan ROC AUC **0.92**, yang telah diintegrasikan ke dalam aplikasi web interaktif menggunakan Streamlit dan dideploy di Hugging Face Spaces.

Hasil prediksi ini dapat dimanfaatkan oleh institusi keuangan untuk **profiling finansial awal**, **penilaian kredit**, atau **penawaran produk yang sesuai**, serta memberikan insight tentang faktor-faktor yang berkorelasi dengan pendapatan tinggi seperti tingkat pendidikan, jenis pekerjaan, dan jam kerja.

---

## 📋 Latar Belakang Masalah

Dataset Adult Income (Census Income) dari Kaggle berisi data demografis dan ketenagakerjaan penduduk AS tahun 1994. Memahami faktor-faktor yang memengaruhi tingkat pendapatan individu sangat krusial untuk merancang kebijakan publik yang tepat sasaran (program pelatihan kerja, bantuan sosial, peningkatan akses pendidikan) maupun untuk kepentingan bisnis seperti penilaian kredit dan profiling nasabah.

**Problem Statement (SMART):**  
Memprediksi apakah seorang individu memiliki pendapatan >$50K/tahun atau ≤$50K/tahun dengan akurasi minimal 85% dalam waktu 3 bulan pengembangan model, dengan memanfaatkan fitur-fitur seperti usia, tingkat pendidikan, jam kerja per minggu, status pernikahan, dan pekerjaan.

---

## 🎯 Output Proyek

1. **Model machine learning terbaik** (XGBoost) dengan ROC AUC 0.92 yang mampu memprediksi pendapatan >50K.
2. **Aplikasi web interaktif** berbasis Streamlit yang memungkinkan pengguna memasukkan data diri dan mendapatkan prediksi pendapatan beserta probabilitasnya. ([Hugging Face Spaces](#))
3. **Dokumentasi proyek lengkap**, termasuk analisis data, feature engineering, evaluasi model, dan rekomendasi bisnis.

---

## 📊 Dataset

- **Sumber**: Kaggle – [Adult Income Dataset (Census Income)](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset/data)
- **Jumlah baris**: 48.842 (setelah preprocessing)
- **Jumlah fitur**: 14 kolom (numerik dan kategorikal), ditambah fitur hasil rekayasa (`age_group`)
- **Target**: `income` (binary: >50K atau ≤50K)
- **Missing values**: Terdapat pada kolom `workclass`, `occupation`, dan `native-country` (ditandai '?'), diisi dengan modus.
- **Ketidakseimbangan kelas**: Kelas ≤50K sekitar 76%, kelas >50K sekitar 24%.

---

## 🔬 Metodologi

### Preprocessing & Feature Engineering
- Handling missing values dengan modus.
- Feature creation: binning usia menjadi `age_group` (Young, Middle, Senior, Elder).
- Cardinality reduction: menggabungkan kategori minoritas pada fitur dengan >10 nilai unik menjadi 'Other'.
- Pemisahan data train-test (80:20) dengan stratify.
- Pipeline preprocessing: `StandardScaler` untuk fitur numerik, `OneHotEncoder` untuk fitur kategorikal.

### Modeling
Lima algoritma dibandingkan:
- **KNN** (K-Nearest Neighbors)
- **SVM** (Support Vector Machine, kernel linear)
- **Decision Tree**
- **Random Forest**
- **XGBoost**

Handling imbalance:
- `class_weight='balanced'` untuk SVM, Decision Tree, Random Forest.
- `scale_pos_weight` untuk XGBoost.

Cross validation 5-fold dengan scoring ROC AUC pada setiap model baseline. Hyperparameter tuning dengan GridSearchCV pada model terbaik (XGBoost). Evaluasi menggunakan ROC AUC, accuracy, precision, recall, F1-score, confusion matrix.

### Deployment
- Model terbaik disimpan dalam format pickle.
- Aplikasi Streamlit dibuat dengan dua halaman: **EDA** dan **Prediksi**.
- Validasi input mencegah capital gain dan capital loss positif bersamaan.
- Deployment dilakukan ke Hugging Face Spaces.

---

## 🛠️ Teknologi yang Digunakan

| **Kategori**               | **Teknologi**                                      |
|----------------------------|----------------------------------------------------|
| Bahasa Pemrograman         | Python 3.9+                                        |
| Lingkungan                 | Jupyter Notebook, Visual Studio Code              |
| Data Manipulation          | pandas, numpy                                      |
| Visualisasi                | matplotlib, seaborn, plotly                        |
| Machine Learning           | scikit-learn, xgboost                              |
| Deployment                 | streamlit, Hugging Face Spaces, Git, GitHub        |

**Instalasi library (jika menjalankan lokal):**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost streamlit
```

## 📁 Struktur Repository

- `README.md` - Penjelasan proyek
- `description.md` - Deskripsi lengkap proyek
- `notebook.ipynb` - Notebook analisis data
- `inference.py` - Script inferensi
- `adult_income_model.pkl` - Model XGBoost terbaik
- `url.txt` - Kumpulan URL penting
- `conceptual.txt` - Penjelasan konsep
- `Deployment/` - Folder aplikasi Streamlit
  - `src/app.py` - Aplikasi utama
  - `src/eda.py` - Modul EDA
  - `src/prediction.py` - Modul prediksi
  - `src/adult_income_model.pkl` - Model (copy)
  - `src/requirements.txt` - Dependencies


## 📈 Hasil dan Temuan

Performa Model Terbaik (XGBoost setelah tuning)

Metrik	Nilai

ROC AUC	0.9299

Accuracy	0.8749

Precision (>50K)	0.79

Recall (>50K)	0.65

F1-score (>50K)	0.71

- Model memiliki kemampuan diskriminasi sangat baik (ROC AUC tinggi) namun recall untuk kelas >50K masih rendah (65%) akibat ketidakseimbangan data.
- Fitur paling dominan: marital-status_Married-civ-spouse, diikuti oleh educational-num dan capital-gain.

**Insight Bisnis**
   - Status pernikahan (menikah dengan pasangan sipil) merupakan indikator sosial-ekonomi terkuat untuk pendapatan tinggi.

   - Tingkat pendidikan dan keuntungan modal juga sangat berkorelasi dengan pendapatan >50K.

   - Model dapat digunakan untuk profil awal nasabah potensial di sektor perbankan atau asuransi.

## 🚀 Deployment
Aplikasi Streamlit tersedia di Hugging Face Spaces:
👉 Link Deployment ([Huggingface](https://huggingface.co/spaces/Darkaes/Klasifikasi_Prediksi_Pendapatan_Tinggi_untuk_Profiling_Finansial))

Fitur aplikasi:

- Input data demografi dan pekerjaan.

- Validasi: capital gain dan capital loss tidak boleh keduanya positif.

- Prediksi: menampilkan kelas pendapatan dan probabilitas.

- Halaman EDA untuk eksplorasi dataset interaktif.

## 📚 Referensi

- [Dataset: Adult Income Dataset - Kaggle](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset/data)

- [Scikit-Learn Documentation](https://scikit-learn.org/stable/)

- [XGBoost Documentation](https://xgboost.readthedocs.io/en/release_3.2.0/)

- [Streamlit Documentation](https://docs.streamlit.io)

- [Hugging Face Spaces](https://huggingface.co/spaces)

## 👤 Kontributor

David Andrian – Analisis Data, Feature Engineering, Modeling, Deployment

## 📄 Lisensi
Dataset bersifat publik (sensus AS). Kode dan model dapat digunakan untuk tujuan edukasi dan penelitian non-komersial.