import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Fungsi untuk menambahkan kolom age_group (binning) untuk keperluan EDA
def add_age_group(df):
    bins = [0, 25, 40, 60, 100]
    labels = ['Young', 'Middle', 'Senior', 'Elder']
    df['age_group'] = pd.cut(df['age'], bins=bins, labels=labels, right=False)
    return df

def run():
    st.title("Exploratory Data Analysis (EDA) - Adult Income Dataset")
    
    # Load dataset asli (belum diproses)
    data = pd.read_csv('./src/adult.csv')
    st.subheader("Dataset Adult Income (US Census 1994)")
    st.dataframe(data.head(100))

    # Handling missing value untuk visualisasi (hanya untuk EDA)
    data.replace('?', pd.NA, inplace=True)
    
    # Distribusi target
    st.write("## Distribusi Pendapatan")
    fig, ax = plt.subplots()
    data['income'].value_counts().plot(kind='bar', ax=ax)
    ax.set_xlabel("Income")
    ax.set_ylabel("Jumlah")
    st.pyplot(fig)
    
    # Tambahkan age_group untuk visualisasi
    data = add_age_group(data)
    
    # Distribusi kelompok umur
    st.write("## Distribusi Kelompok Umur")
    fig, ax = plt.subplots()
    sns.countplot(x='age_group', data=data, order=['Young', 'Middle', 'Senior', 'Elder'], ax=ax)
    ax.set_title('Sebaran Usia per Kelompok')
    st.pyplot(fig)
    
    # Hubungan kelompok umur dengan pendapatan
    st.write("## Pendapatan berdasarkan Kelompok Umur")
    fig, ax = plt.subplots(figsize=(10,6))
    sns.countplot(x='age_group', hue='income', data=data, order=['Young', 'Middle', 'Senior', 'Elder'], ax=ax)
    ax.set_title('Distribusi Pendapatan per Kelompok Umur')
    st.pyplot(fig)
    
    # Persentase pendapatan per kelompok umur (stacked bar)
    st.write("## Proporsi Pendapatan per Kelompok Umur (%)")
    cross_tab = pd.crosstab(data['age_group'], data['income'], normalize='index') * 100
    fig, ax = plt.subplots()
    cross_tab.plot(kind='bar', stacked=True, ax=ax)
    ax.set_ylabel('Persentase')
    ax.set_xlabel('Kelompok Umur')
    ax.legend(title='Pendapatan')
    st.pyplot(fig)
    
    # Boxplot jam kerja per minggu vs income
    st.write("## Jam Kerja per Minggu vs Pendapatan")
    fig, ax = plt.subplots()
    sns.boxplot(x='income', y='hours-per-week', data=data, ax=ax)
    st.pyplot(fig)
    
    # Scatter plot interaktif dengan plotly
    st.write("## Plot Interaktif: Capital Gain vs Usia")
    fig = px.scatter(data, x='age', y='capital-gain', color='income', 
                    hover_data=['education', 'occupation'], title='Capital Gain vs Usia')
    st.plotly_chart(fig)
    
    # Heatmap korelasi fitur numerik (tanpa age_group karena kategorikal)
    st.write("## Korelasi Fitur Numerik")
    numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns
    corr = data[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(10,8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

if __name__ == "__main__":
    run()