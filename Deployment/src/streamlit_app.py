import streamlit as st
import eda
import prediction

# Konfigurasi halaman
st.set_page_config(
    page_title="Income Predictor",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk tampilan lebih menarik
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sidebar .sidebar-content {
        background-color: #f0f2f6;
    }
    </style>
""", unsafe_allow_html=True)

# Header utama
st.markdown('<div class="main-header">💰 Prediksi Pendapatan >50K</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Berdasarkan Data Sensus AS 1994 | Profiling Finansial</div>', unsafe_allow_html=True)

# Sidebar dengan logo/info
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=80)
    st.markdown("## 📊 Navigasi")
    page = st.radio("Pilih Halaman:", ["📈 EDA", "🔮 Prediksi"])
    st.markdown("---")
    st.markdown("### ℹ️ Tentang Aplikasi")
    st.markdown("Aplikasi ini memprediksi apakah pendapatan tahunan seseorang >50K berdasarkan data demografis dan pekerjaan.")
    st.markdown("Model terbaik: **XGBoost** dengan AUC 0.92")
    st.markdown("---")
    st.markdown("👨‍💻 **Dibuat oleh:** David Andrian")
    st.markdown("📅 **Tahun:** 2026")

# Panggil halaman sesuai pilihan
if page == "📈 EDA":
    eda.run()
else:
    prediction.run()