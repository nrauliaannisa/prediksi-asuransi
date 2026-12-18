import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Biaya Pengobatan", page_icon="🏥")

MODEL_PATH = "model_asuransi.pkl"

@st.cache_resource
def muat_model(path):
    return joblib.load(path)

try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File model '{MODEL_PATH}' tidak ditemukan.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

st.title("🏥 Prediksi Biaya Pengobatan")
st.write("Isi data berikut untuk memperkirakan biaya yang ditagihkan asuransi.")

usia = st.number_input("Usia (tahun)", 1, 100, 30)
kelamin = st.radio("Jenis kelamin", ["Perempuan", "Laki-laki"])
bmi = st.number_input("BMI (indeks massa tubuh)", 10.0, 70.0, 25.0, step=0.1)
anak = st.number_input("Jumlah anak yang ditanggung", 0, 10, 0)
perokok = st.radio("Perokok?", ["Tidak", "Ya"])
wilayah = st.selectbox(
    "Wilayah (Amerika Serikat)",
    ["northeast", "northwest", "southeast", "southwest"],
)

if st.button("Prediksi Biaya"):
    if usia < 15 and anak > 0:
        st.error("Data tidak valid: usia di bawah 15 tahun tidak bisa memiliki tanggungan anak.")
    else:
        if not (18 <= usia <= 64 and 15.96 <= bmi <= 53.13 and anak <= 5):
            st.warning(
                "Input di luar rentang data latih (usia 18-64, BMI 15,96-53,13, "
                "anak 0-5). Hasil prediksi kurang dapat diandalkan."
            )

        data = pd.DataFrame([{
            "age": usia,
            "bmi": bmi,
            "children": anak,
            "sex": "male" if kelamin == "Laki-laki" else "female",
            "smoker": "yes" if perokok == "Ya" else "no",
            "region": wilayah,
        }])

        try:
            hasil = max(float(model.predict(data)[0]), 0.0)
            banding = pd.concat([data, data], ignore_index=True)
            banding["smoker"] = ["no", "yes"]
            nilai = model.predict(banding).clip(min=0)
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            st.metric("Perkiraan biaya", f"USD {hasil:,.2f}")
            st.subheader("Perbandingan perokok dan bukan perokok")
            st.bar_chart(
                pd.DataFrame({"Biaya (USD)": nilai}, index=["Bukan perokok", "Perokok"])
            )

st.subheader("Informasi Model")
st.write(
    "Algoritma: Regresi Linear Berganda\n\n"
    "Dataset: Medical Cost (insurance.csv)\n\n"
    "Evaluasi data uji: MAE 4.177,05 | RMSE 5.956,34 | R² 0,8069"
)
