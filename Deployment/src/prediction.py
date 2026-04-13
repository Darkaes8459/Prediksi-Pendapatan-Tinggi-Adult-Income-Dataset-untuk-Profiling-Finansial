import streamlit as st
import pandas as pd
import pickle

# Fungsi untuk menentukan age_group dari usia
def get_age_group(age):
    if age < 25:
        return 'Young'
    elif age < 40:
        return 'Middle'
    elif age < 60:
        return 'Senior'
    else:
        return 'Elder'

@st.cache_resource
def load_model():
    with open('./src/adult_income_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

def run():
    st.title("💰 Prediksi Pendapatan >50K")
    st.write("Masukkan data diri Anda untuk memprediksi apakah pendapatan tahunan lebih dari $50K.")
    st.info("Catatan: Capital Gain dan Capital Loss tidak boleh diisi keduanya positif. Isi hanya salah satu.")

    model = load_model()

    with st.form('income_form'):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input('Usia', 18, 90, 35)
            workclass = st.selectbox('Workclass', 
                ['Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov', 
                'Local-gov', 'State-gov', 'Without-pay', 'Never-worked'])
            education = st.selectbox('Pendidikan', 
                ['Bachelors', 'HS-grad', '11th', 'Masters', '9th', 'Some-college',
                'Assoc-acdm', 'Assoc-voc', '7th-8th', 'Doctorate', 'Prof-school',
                '5th-6th', '10th', '1st-4th', 'Preschool', '12th'])
            marital_status = st.selectbox('Status Pernikahan',
                ['Married-civ-spouse', 'Divorced', 'Never-married', 'Separated',
                'Widowed', 'Married-spouse-absent', 'Married-AF-spouse'])
            occupation = st.selectbox('Pekerjaan',
                ['Tech-support', 'Craft-repair', 'Other-service', 'Sales', 'Exec-managerial',
                'Prof-specialty', 'Handlers-cleaners', 'Machine-op-inspct', 'Adm-clerical',
                'Farming-fishing', 'Transport-moving', 'Priv-house-serv', 'Protective-serv',
                'Armed-Forces'])
        with col2:
            relationship = st.selectbox('Hubungan Keluarga',
                ['Wife', 'Own-child', 'Husband', 'Not-in-family', 'Other-relative', 'Unmarried'])
            race = st.selectbox('Ras', ['White', 'Black', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo', 'Other'])
            gender = st.selectbox('Jenis Kelamin', ['Male', 'Female'])
            capital_gain = st.number_input('Capital Gain', 0, 100000, 0)
            capital_loss = st.number_input('Capital Loss', 0, 10000, 0)
            hours_per_week = st.number_input('Jam Kerja per Minggu', 1, 99, 40)
            native_country = st.selectbox('Negara Asal', 
                ['United-States', 'Mexico', 'Philippines', 'Germany', 'Canada', 'Puerto-Rico',
                'El-Salvador', 'India', 'Japan', 'Guatemala', 'South', 'China', 'Cuba', 'Iran',
                'Honduras', 'Jamaica', 'Peru', 'Dominican-Republic', 'Ecuador', 'France', 'Greece',
                'Italy', 'Nicaragua', 'Outlying-US(Guam-USVI-etc)', 'Thailand', 'Hong', 'Trinadad&Tobago',
                'Poland', 'Columbia', 'Cambodia', 'Laos', 'Taiwan', 'Portugal', 'Vietnam', 'Hungary',
                'England', 'Ireland', 'Scotland', 'Other'])
        
        submitted = st.form_submit_button('Prediksi')

    if submitted:
        # Validasi capital gain dan loss
        if capital_gain > 0 and capital_loss > 0:
            st.error("Capital Gain dan Capital Loss tidak boleh keduanya positif. Harap isi hanya salah satu.")
            st.stop()

        age_group = get_age_group(age)
        net_capital = capital_gain - capital_loss

        input_data = pd.DataFrame([{
            'age': age,
            'workclass': workclass,
            'fnlwgt': 0,
            'education': education,
            'educational-num': 0,
            'marital-status': marital_status,
            'occupation': occupation,
            'relationship': relationship,
            'race': race,
            'gender': gender,
            'capital-gain': capital_gain,
            'capital-loss': capital_loss,
            'net_capital': net_capital, 
            'hours-per-week': hours_per_week,
            'native-country': native_country,
            'age_group': age_group
        }])

        pred = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0][1]

        st.subheader("Hasil Prediksi")
        if pred == 1:
            st.success(f"✅ Pendapatan >50K (probabilitas: {proba:.2%})")
        else:
            st.warning(f"⚠️ Pendapatan <=50K (probabilitas: {1-proba:.2%})")

if __name__ == '__main__':
    run()