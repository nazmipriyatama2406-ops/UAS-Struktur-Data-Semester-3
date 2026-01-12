import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import os

st.title("Sistem Deteksi Gejala COVID-19")
st.write("Aplikasi Diagnosis Menggunakan Decision Tree")

# Nama file dataset
file_path = "dataset_covid_100data.csv"

# Cek apakah file ada
if not os.path.exists(file_path):
    st.error(f"File {file_path} tidak ditemukan! Pastikan file ada di folder yang sama dengan app.py")
    st.info("Pastikan nama file benar dan ekstensi .csv")
    st.stop()  # hentikan app dengan aman

# Baca dataset
df = pd.read_csv(file_path)

# Validasi kolom
required_columns = ["Demam", "Batuk", "Sesak", "Anosmia", "Diagnosis"]
if not all(col in df.columns for col in required_columns):
    st.error("Format dataset salah! Kolom harus: Demam, Batuk, Sesak, Anosmia, Diagnosis")
    st.stop()

X = df.drop("Diagnosis", axis=1)
y = df["Diagnosis"]

model = DecisionTreeClassifier()
model.fit(X, y)

st.subheader("Masukkan Gejala Pasien")

demam = st.selectbox("Apakah mengalami demam?", ["Tidak", "Ya"])
batuk = st.selectbox("Apakah mengalami batuk?", ["Tidak", "Ya"])
sesak = st.selectbox("Apakah mengalami sesak nafas?", ["Tidak", "Ya"])
anosmia = st.selectbox("Apakah kehilangan penciuman?", ["Tidak", "Ya"])

input_data = [[
    1 if demam == "Ya" else 0,
    1 if batuk == "Ya" else 0,
    1 if sesak == "Ya" else 0,
    1 if anosmia == "Ya" else 0
]]

if st.button("Diagnosa"):
    hasil = model.predict(input_data)
    st.success(f"Hasil Diagnosis: {hasil[0]}")
