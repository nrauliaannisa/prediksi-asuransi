# Prediksi Biaya Pengobatan

Aplikasi web berbasis Streamlit untuk memperkirakan biaya pengobatan yang ditagihkan asuransi berdasarkan data pribadi pengguna. Proyek ini dibuat untuk Tugas Praktikum Modul 10 (Model Deployment) mata kuliah Data Mining.

## Dataset

Medical Cost (`insurance.csv`), berisi 1.338 baris (1.337 baris setelah menghapus 1 data duplikat) dengan atribut berikut.

| Atribut | Keterangan |
|---|---|
| age | Usia |
| sex | Jenis kelamin |
| bmi | Indeks massa tubuh |
| children | Jumlah anak yang ditanggung |
| smoker | Status perokok |
| region | Wilayah tempat tinggal di Amerika Serikat |
| charges | Biaya pengobatan dalam USD (target prediksi) |

## Model

- Algoritma: Regresi Linear Berganda
- Praproses: StandardScaler untuk fitur numerik dan OneHotEncoder untuk fitur kategorikal, digabung dengan model dalam satu pipeline
- Pembagian data: 80% latih dan 20% uji (random_state = 42)
- Hasil evaluasi pada data uji: MAE 4.177,05; RMSE 5.956,34; R² 0,8069
- File model: `model_asuransi.pkl` (disimpan dengan joblib)

## Fitur Aplikasi

- Input: usia, jenis kelamin, BMI, jumlah anak, status perokok, dan wilayah
- Validasi input, peringatan untuk nilai di luar rentang data latih, dan penanganan error
- Model dimuat dengan caching
- Visualisasi perbandingan biaya perokok dan bukan perokok

## Cara Menjalankan

1. Pasang library: `pip install -r requirements.txt`
2. Jalankan aplikasi: `streamlit run app.py`
3. Buka `http://localhost:8501` di browser

## Library

Python 3.13, scikit-learn 1.6.1, pandas 2.2.3, joblib 1.6.0, dan Streamlit.

## Catatan

Hasil prediksi merupakan estimasi berdasarkan data asuransi di Amerika Serikat, bukan perkiraan biaya pengobatan di Indonesia.