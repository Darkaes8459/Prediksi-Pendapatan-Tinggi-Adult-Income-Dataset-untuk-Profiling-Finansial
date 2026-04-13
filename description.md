# Prediksi Pendapatan Tinggi (Adult Income Dataset) untuk Profiling Finansial

## Repository Outline

Berikut adalah struktur file yang terdapat dalam repository ini:

1. `description.md` - Penjelasan lengkap proyek (file ini).
2. `notebook.ipynb` - Notebook utama yang berisi eksplorasi data, feature engineering, pelatihan model, dan evaluasi.
3. `inference.py` - Script untuk melakukan inferensi (prediksi) pada data baru menggunakan model yang telah disimpan.
4. `adult_income_model.pkl` - File model yang telah dilatih dan disimpan dalam format pickle.
5. Deployment/ - Folder yang berisi file untuk deployment aplikasi Streamlit di Hugging Face Spaces:
   - `src/` - Folder untuk kode sumber aplikasi Streamlit.
      - `app.py` - Aplikasi utama Streamlit.
      - `eda.py` - Modul untuk menampilkan visualisasi eksplorasi data.
      - `prediction.py` - Modul untuk form input dan prediksi.
      - `adult_income_model.pkl` - Model terbaik yang telah dilatih (XGBoost).
      - `requirements.txt` - Daftar pustaka yang diperlukan.
6. `url.txt` - Berisi URL dataset, model, dan deployment.
7. `conceptual.txt` - File yang berisi penjelasan konsep bisnis dan teknis terkait proyek ini.
7. `README.md` - File default dari GitHub Classroom.

## Problem Background

Dataset Adult Income (Census Income) dari Kaggle berisi data demografis dan ketenagakerjaan penduduk AS tahun 1994. Proyek ini bertujuan membangun model klasifikasi untuk memprediksi apakah pendapatan tahunan seseorang melebihi $50.000 atau tidak. Hasil prediksi ini dapat dimanfaatkan oleh institusi keuangan untuk profiling finansial awal, penilaian kredit, atau penawaran produk yang sesuai. Selain itu, model ini dapat memberikan insight tentang faktor-faktor yang berkorelasi dengan pendapatan tinggi, seperti tingkat pendidikan, jenis pekerjaan, dan jam kerja.

## Project Output

- **Model machine learning** terbaik (XGBoost) dengan ROC AUC 0.92 yang mampu memprediksi pendapatan >50K.
- **Aplikasi web interaktif** berbasis Streamlit yang memungkinkan pengguna memasukkan data diri dan mendapatkan prediksi pendapatan beserta probabilitasnya.
- **Dokumentasi proyek** yang lengkap, termasuk analisis data, feature engineering, evaluasi model, dan rekomendasi bisnis.

## Data

- **Sumber**: Kaggle – Adult Income Dataset (Census Income)
- **Link**: <https://www.kaggle.com/datasets/wenruliu/adult-income-dataset/data>
- **Jumlah baris**: 48.842 (setelah preprocessing)
- **Jumlah fitur**: 14 kolom (numerik dan kategorikal), ditambah fitur hasil rekayasa (age_group)
- **Target**: `income` (binary: >50K atau ≤50K)
- **Missing values**: Terdapat pada kolom `workclass`, `occupation`, dan `native-country` (ditandai '?'), diisi dengan modus.
- **Ketidakseimbangan kelas**: Kelas ≤50K sekitar 76%, kelas >50K sekitar 24%.

## Method

1. **Preprocessing**:
   - Handling missing values dengan modus.
   - Feature creation: binning usia menjadi `age_group` (Young, Middle, Senior, Elder).
   - Cardinality reduction: menggabungkan kategori minoritas pada fitur dengan >10 nilai unik menjadi 'Other'.
   - Pemisahan data train-test (80:20) dengan stratify.
   - Pipeline preprocessing: StandardScaler untuk fitur numerik, OneHotEncoder untuk fitur kategorikal.

2. **Modeling**:
   - Lima algoritma dibandingkan: KNN, SVM (linear), Decision Tree, Random Forest, XGBoost.
   - Handling imbalance: `class_weight='balanced'` untuk SVM, Decision Tree, Random Forest; `scale_pos_weight` untuk XGBoost.
   - Cross validation 5-fold dengan scoring ROC AUC pada setiap model baseline.
   - Hyperparameter tuning dengan GridSearchCV pada model terbaik (XGBoost).
   - Evaluasi menggunakan ROC AUC, accuracy, precision, recall, F1-score, confusion matrix.

3. **Deployment**:
   - Model terbaik disimpan dalam format pickle.
   - Aplikasi Streamlit dibuat dengan dua halaman: EDA dan Prediksi.
   - Validasi input mencegah capital gain dan capital loss positif bersamaan.
   - Deployment dilakukan ke Hugging Face Spaces.

## Stacks

- **Bahasa pemrograman**: Python 3.9+
- **Library utama**:
  - Data manipulation: `pandas`, `numpy`
  - Visualisasi: `matplotlib`, `seaborn`, `plotly`
  - Machine learning: `scikit-learn`, `xgboost`
  - Deployment: `streamlit`
- **Tools**:
  - Jupyter Notebook / Visual Studio Code
  - Git & GitHub
  - Hugging Face Spaces (untuk deployment)

## Reference

- [Dataset: Adult Income Dataset - Kaggle](https://www.kaggle.com/datasets/wenruliu/adult-income-dataset/data)

- [Scikit-Learn Documentation](https://scikit-learn.org/stable/)

- [XGBoost Documentation](https://xgboost.readthedocs.io/en/release_3.2.0/)

- [Streamlit Documentation](https://docs.streamlit.io)

- [Hugging Face Spaces](https://huggingface.co/spaces)

