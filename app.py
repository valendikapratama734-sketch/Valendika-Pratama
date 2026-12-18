
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, classification_report
)

st.set_page_config(
    page_title="Analisis Data Mahasiswa",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Aplikasi Analisis Data Mahasiswa")
st.write("Dashboard EDA, Visualisasi Data, dan Evaluasi Model Machine Learning")

@st.cache_data
def buat_data():
    np.random.seed(42)
    jumlah = 200

    data = pd.DataFrame({
        "Nama": [f"Mahasiswa {i+1}" for i in range(jumlah)],
        "Prodi": np.random.choice(
            ["Teknik Informatika", "Sistem Informasi", "Manajemen"],
            jumlah
        ),
        "Semester": np.random.randint(1, 9, jumlah),
        "Kehadiran": np.random.randint(50, 101, jumlah),
        "Tugas": np.random.randint(50, 101, jumlah),
        "UTS": np.random.randint(40, 101, jumlah),
        "UAS": np.random.randint(40, 101, jumlah)
    })

    nilai = (
        data["Kehadiran"] * 0.10 +
        data["Tugas"] * 0.20 +
        data["UTS"] * 0.30 +
        data["UAS"] * 0.40
    )

    data["Nilai Akhir"] = nilai.round(2)
    data["Status"] = np.where(nilai >= 70, "Lulus", "Tidak Lulus")
    return data

st.sidebar.title("Menu Analisis")
menu = st.sidebar.radio(
    "Pilih halaman",
    ["Dashboard", "Data Mahasiswa", "EDA", "Visualisasi", "Evaluasi Model"]
)

file = st.sidebar.file_uploader("Upload data CSV", type=["csv"])

if file is not None:
    df = pd.read_csv(file)
    st.sidebar.success("Data berhasil diunggah!")
else:
    df = buat_data()

if menu == "Dashboard":
    st.subheader("Dashboard Data Mahasiswa")

    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Mahasiswa", len(df))

    if "Status" in df.columns:
        col2.metric("Mahasiswa Lulus", (df["Status"] == "Lulus").sum())
        col3.metric("Tidak Lulus", (df["Status"] == "Tidak Lulus").sum())

    st.write("### Ringkasan Data")
    st.dataframe(df, use_container_width=True)

elif menu == "Data Mahasiswa":
    st.subheader("Data Mahasiswa")
    st.dataframe(df, use_container_width=True)

    st.write("### Statistik Deskriptif")
    st.write(df.describe(include="all"))

elif menu == "EDA":
    st.subheader("Exploratory Data Analysis (EDA)")

    st.write("### Informasi Dataset")
    col1, col2 = st.columns(2)
    col1.write(f"Jumlah baris: {df.shape[0]}")
    col2.write(f"Jumlah kolom: {df.shape[1]}")

    st.write("### Missing Values")
    st.write(df.isnull().sum())

    st.write("### Statistik Deskriptif")
    st.write(df.describe(include="all"))

    st.write("### Korelasi Antar Nilai")
    angka = df.select_dtypes(include=np.number)
    fig, ax = plt.subplots()
    sns.heatmap(angka.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

elif menu == "Visualisasi":
    st.subheader("Visualisasi Data Mahasiswa")

    if "Prodi" in df.columns:
        st.write("### Jumlah Mahasiswa per Program Studi")
        st.bar_chart(df["Prodi"].value_counts())

    if "Nilai Akhir" in df.columns:
        st.write("### Distribusi Nilai Akhir")
        fig, ax = plt.subplots()
        ax.hist(df["Nilai Akhir"], bins=10, edgecolor="black")
        ax.set_xlabel("Nilai Akhir")
        ax.set_ylabel("Jumlah Mahasiswa")
        st.pyplot(fig)

    if "Status" in df.columns:
        st.write("### Status Kelulusan")
        st.bar_chart(df["Status"].value_counts())

elif menu == "Evaluasi Model":
    st.subheader("Evaluasi Model Machine Learning")

    fitur = ["Kehadiran", "Tugas", "UTS", "UAS"]

    if all(kolom in df.columns for kolom in fitur) and "Status" in df.columns:
        X = df[fitur]
        y = df["Status"]

        if y.nunique() < 2 or y.value_counts().min() < 2:
            st.warning("Data harus memiliki minimal dua kelas dengan masing-masing dua data.")
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            model = RandomForestClassifier(
                n_estimators=100, random_state=42
            )
            model.fit(X_train, y_train)
            prediksi = model.predict(X_test)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{accuracy_score(y_test, prediksi):.2%}")
            col2.metric("Precision", f"{precision_score(y_test, prediksi, pos_label='Lulus', zero_division=0):.2%}")
            col3.metric("Recall", f"{recall_score(y_test, prediksi, pos_label='Lulus', zero_division=0):.2%}")
            col4.metric("F1 Score", f"{f1_score(y_test, prediksi, pos_label='Lulus', zero_division=0):.2%}")

            st.write("### Classification Report")
            st.text(classification_report(y_test, prediksi, zero_division=0))
    else:
        st.error("Kolom fitur atau Status tidak tersedia. Gunakan dataset yang sesuai.")

st.sidebar.info("Proyek UAS - Analisis Data Mahasiswa")
