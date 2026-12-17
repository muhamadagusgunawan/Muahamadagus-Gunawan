import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ==========================
# Konfigurasi Halaman
# ==========================
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# ==========================
# Load Dataset dan Model
# ==========================
df = pd.read_csv("student-por.csv", sep=";")
model = joblib.load("model.pkl")

# ==========================
# Sidebar
# ==========================
menu = st.sidebar.selectbox(
    "Pilih Menu",
    [
        "Home",
        "Dataset",
        "EDA",
        "Prediction",
        "About"
    ]
)

# ==========================
# HOME
# ==========================
if menu == "Home":

    st.title("🎓 Student Performance Prediction")

    st.write("""
    Aplikasi ini dibuat untuk memprediksi nilai akhir siswa (G3)
    menggunakan algoritma Machine Learning Random Forest.
    """)

    st.success("Dataset : Student Performance (student-por.csv)")

# ==========================
# DATASET
# ==========================
elif menu == "Dataset":

    st.title("📋 Dataset")

    st.write("Jumlah Data :", df.shape[0])
    st.write("Jumlah Kolom :", df.shape[1])

    st.dataframe(df)

# ==========================
# EDA
# ==========================
elif menu == "EDA":

    st.title("📊 Exploratory Data Analysis")

    st.subheader("Distribusi Nilai G3")

    fig, ax = plt.subplots()

    ax.hist(df["G3"], bins=10)

    ax.set_xlabel("Nilai G3")
    ax.set_ylabel("Jumlah")

    st.pyplot(fig)

    st.subheader("Statistik Data")

    st.dataframe(df.describe())

# ==========================
# PREDICTION
# ==========================
elif menu == "Prediction":

    st.title("🎯 Prediksi Nilai Akhir")

    age = st.number_input("Age", 15, 22, 17)
    studytime = st.number_input("Study Time", 1, 4, 2)
    failures = st.number_input("Failures", 0, 3, 0)
    absences = st.number_input("Absences", 0, 100, 2)
    G1 = st.number_input("G1", 0, 20, 10)
    G2 = st.number_input("G2", 0, 20, 10)

    if st.button("Predict"):

        # mengambil data pertama sebagai contoh
        sample = df.iloc[0].copy()

        sample["age"] = age
        sample["studytime"] = studytime
        sample["failures"] = failures
        sample["absences"] = absences
        sample["G1"] = G1
        sample["G2"] = G2

        sample = sample.drop("G3")

        hasil = model.predict([sample])

        st.success(f"Prediksi Nilai G3 : {hasil[0]:.2f}")

# ==========================
# ABOUT
# ==========================
elif menu == "About":

    st.title("ℹ️ About")

    st.write("Nama : (Isi Nama Anda)")
    st.write("NIM : (Isi NIM)")
    st.write("Kelas : (Isi Kelas)")
    st.write("Universitas Pamulang")
    st.write("Mata Kuliah : Machine Learning")