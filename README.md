# 🏦 BankWise / Deposit Insight

Dashboard **Gradio** untuk memprediksi apakah seorang nasabah akan berlangganan **deposito berjangka** setelah kampanye telemarketing bank. Proyek ini disusun untuk UAS **Lab Teknologi Keuangan**, Departemen Manajemen, FEB Universitas Diponegoro, 2026.

- **Notebook Colab:** https://colab.research.google.com/drive/1u4M9Yp1xfwsI16ybaK6E0UMh_nAKwe33?usp=sharing
- **Dataset:** [UCI Bank Marketing (ID 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing), 45.211 baris
- **Algoritma:** Logistic Regression, K-Nearest Neighbors, Random Forest

![Tampilan utama dashboard](screenshots/01_header_kpi.png)

## Fitur Dashboard

| Tab | Fungsi |
| --- | --- |
| Prediksi Satu Nasabah | Isi 15 data nasabah, pilih algoritma, lalu lihat prediksi dan probabilitasnya |
| Prediksi Banyak Nasabah (CSV) | Unggah CSV dan unduh hasil prediksi semua baris |
| Perbandingan Model | Tabel metrik, grafik akurasi, dan distribusi target |
| Evaluasi Model | Confusion matrix dan classification report per algoritma |
| Feature Importance | 15 fitur paling berpengaruh menurut Random Forest |
| Informasi Dataset | Deskripsi dataset dan preview 15 baris |

## Hasil Model (data uji, n = 9.043)

| Metode | Akurasi | Precision (yes) | Recall (yes) | F1-Score (yes) | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| **Logistic Regression** | 75,48% | 26,62% | **62,38%** | **37,32%** | 0,772 |
| Random Forest | **89,33%** | **63,03%** | 21,27% | 31,80% | **0,793** |
| KNN | 89,07% | 60,06% | 19,75% | 29,73% | 0,710 |

Data sangat tidak seimbang (hanya 11,7% nasabah yang berlangganan). Model yang selalu menebak "tidak" pun sudah mencapai akurasi 88,30%. Karena itu, model terbaik dipilih berdasarkan **F1-Score kelas yes**, dan hasilnya adalah **Logistic Regression**.

Fitur `duration` (durasi panggilan) sengaja dikeluarkan karena nilainya baru diketahui setelah panggilan selesai.

## Cara Menjalankan

### Opsi 1: Google Colab
1. Buka tautan Colab di atas.
2. Pilih **Runtime → Run all**.
3. Klik tautan `*.gradio.live` yang muncul di cell terakhir.

### Opsi 2: Lokal
```bash
git clone https://github.com/<fitriindah28>/bank-deposit-dashboard.git
cd bank-deposit-dashboard
pip install -r requirements.txt
python app.py
```
Lalu buka `http://127.0.0.1:7860`. Dataset diunduh otomatis dari UCI, jadi perlu koneksi internet.

## Struktur Repositori

```
bank-deposit-dashboard/
├── Bank_Deposit_Subscription_Gradio_Dashboard.ipynb   # notebook utama (Colab)
├── app.py                                             # versi skrip untuk dijalankan lokal / Hugging Face Spaces
├── requirements.txt                                   # daftar library
├── README.md
└── screenshots/                                       # tangkapan layar dashboard
```

## Galeri

| Prediksi satu nasabah | Hasil prediksi |
| --- | --- |
| ![](screenshots/02_form_input.png) | ![](screenshots/04_hasil_prediksi.png) |
| **Perbandingan model** | **Evaluasi model** |
| ![](screenshots/06_perbandingan_model.png) | ![](screenshots/08_evaluasi_lr.png) |
| **Feature importance** | **Prediksi CSV** |
| ![](screenshots/11_feature_importance.png) | ![](screenshots/05_prediksi_csv.png) |

## Referensi

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems, 62*, 22–31. Dataset: https://doi.org/10.24432/C5K306

## Catatan

Prediksi hanya untuk tujuan pembelajaran, bukan keputusan resmi bank atau rekomendasi keuangan.

**Penulis:** Fitri Indah Wahyuni — 12010223140065
