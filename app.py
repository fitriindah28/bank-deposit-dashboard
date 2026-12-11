"""BankWise / Deposit Insight
Dashboard Gradio untuk memprediksi minat nasabah terhadap deposito berjangka
(UCI Bank Marketing, dataset ID 222).

Jalankan: python app.py  ->  buka http://127.0.0.1:7860
"""

import io
import zipfile
import requests
import gradio as gr
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)

# Mengunduh arsip resmi UCI Bank Marketing (dataset ID 222)
URL_DATASET = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"

response = requests.get(URL_DATASET, timeout=90)
response.raise_for_status()

# Arsip utama UCI berisi arsip bank.zip; di dalamnya terdapat bank-full.csv
with zipfile.ZipFile(io.BytesIO(response.content)) as arsip_utama:
    nama_bank_zip = next(
        nama for nama in arsip_utama.namelist()
        if nama.lower().endswith("bank.zip")
    )
    isi_bank_zip = arsip_utama.read(nama_bank_zip)

with zipfile.ZipFile(io.BytesIO(isi_bank_zip)) as arsip_bank:
    nama_csv = next(
        nama for nama in arsip_bank.namelist()
        if nama.lower().endswith("bank-full.csv")
    )
    with arsip_bank.open(nama_csv) as file_csv:
        data = pd.read_csv(file_csv, sep=";")

print("Dataset berhasil dimuat.")
print("Ukuran dataset:", data.shape)
print(data.head())

print("\nDistribusi target:")
print(data["y"].value_counts().rename(index={"yes": "Berlangganan", "no": "Tidak berlangganan"}))

# Target dan fitur
TARGET = "y"

# duration sengaja tidak digunakan agar prediksi dapat dilakukan sebelum panggilan berlangsung.
FITUR_DIHAPUS = ["duration"]
FITUR = [kol for kol in data.columns if kol not in [TARGET] + FITUR_DIHAPUS]

X = data[FITUR].copy()
y = data[TARGET].copy()

NUMERIK = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
KATEGORIK = X.select_dtypes(include=["object", "category"]).columns.tolist()

print("Jumlah seluruh data:", len(data))
print("Jumlah fitur yang digunakan:", len(FITUR))
print("Fitur numerik:", NUMERIK)
print("Fitur kategorik:", KATEGORIK)
print("Target:", TARGET)
print("\nJumlah data per kelas:")
print(y.value_counts())
print("\nProporsi target:")
print((y.value_counts(normalize=True) * 100).round(2).astype(str) + "%")

preprocessor = ColumnTransformer(
    transformers=[
        ("numerik", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), NUMERIK),
        ("kategori", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), KATEGORIK)
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Data training:", X_train.shape)
print("Data testing:", X_test.shape)

models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ))
    ]),
    "KNN": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", KNeighborsClassifier(n_neighbors=7))
    ]),
    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=42, n_jobs=-1
        ))
    ])
}

hasil_evaluasi = []
prediksi_test = {}
probabilitas_test = {}

for nama, model in models.items():
    print("Melatih:", nama)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    idx_yes = list(model.classes_).index("yes")

    prediksi_test[nama] = pred
    probabilitas_test[nama] = proba[:, idx_yes]

    hasil_evaluasi.append({
        "Metode": nama,
        "Akurasi": accuracy_score(y_test, pred),
        "Precision (yes)": precision_score(y_test, pred, pos_label="yes", zero_division=0),
        "Recall (yes)": recall_score(y_test, pred, pos_label="yes", zero_division=0),
        "F1-Score (yes)": f1_score(y_test, pred, pos_label="yes", zero_division=0),
        "ROC-AUC": roc_auc_score((y_test == "yes").astype(int), proba[:, idx_yes])
    })

df_evaluasi = pd.DataFrame(hasil_evaluasi).sort_values(
    "F1-Score (yes)", ascending=False
).reset_index(drop=True)

MODEL_TERBAIK = df_evaluasi.loc[0, "Metode"]

print("\nPerbandingan hasil model:")
print(df_evaluasi.round(4))
print("Model dengan F1-Score kelas yes tertinggi:", MODEL_TERBAIK)

JOB_CHOICES = sorted(data["job"].dropna().unique().tolist())
MARITAL_CHOICES = sorted(data["marital"].dropna().unique().tolist())
EDUCATION_CHOICES = sorted(data["education"].dropna().unique().tolist())
YES_NO_CHOICES = ["no", "yes"]
CONTACT_CHOICES = sorted(data["contact"].dropna().unique().tolist())
MONTH_CHOICES = ["jan", "feb", "mar", "apr", "may", "jun",
                 "jul", "aug", "sep", "oct", "nov", "dec"]
POUTCOME_CHOICES = sorted(data["poutcome"].dropna().unique().tolist())

# Template CSV disiapkan dari fitur yang diperlukan model.
template_path = "template_input_bank_deposit.csv"
X_test.head(5).to_csv(template_path, index=False)

print("Kategori pekerjaan:", JOB_CHOICES)
print("Kategori status pernikahan:", MARITAL_CHOICES)
print("Kategori pendidikan:", EDUCATION_CHOICES)
print("Template CSV:", template_path)

def prediksi_satu(
    age, job, marital, education, default, balance, housing, loan,
    contact, day, month, campaign, pdays, previous, poutcome, model_pilihan
):
    baris = pd.DataFrame([{
        "age": int(age),
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": float(balance),
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": int(day),
        "month": month,
        "campaign": int(campaign),
        "pdays": int(pdays),
        "previous": int(previous),
        "poutcome": poutcome
    }])[FITUR]

    model = models[model_pilihan]
    pred = model.predict(baris)[0]
    proba = model.predict_proba(baris)[0]
    idx_yes = list(model.classes_).index("yes")
    prob_yes = float(proba[idx_yes])

    if pred == "yes":
        teks = (
            "## ✅ Prediksi: BERMINAT BERLANGGANAN DEPOSITO\n"
            f"Probabilitas kelas **Yes**: **{prob_yes:.1%}**\n\n"
            "Nasabah diprediksi akan berlangganan deposito berjangka."
        )
    else:
        teks = (
            "## ◉ Prediksi: TIDAK BERMINAT BERLANGGANAN DEPOSITO\n"
            f"Probabilitas kelas **Yes**: **{prob_yes:.1%}**\n\n"
            "Nasabah diprediksi tidak berlangganan deposito berjangka."
        )

    return teks, {"Berlangganan (Yes)": prob_yes, "Tidak berlangganan (No)": 1 - prob_yes}


def prediksi_banyak(file):
    if file is None:
        raise gr.Error("Silakan upload file CSV terlebih dahulu.")

    path = file if isinstance(file, str) else file.name
    df = pd.read_csv(path)

    # Jika CSV berasal dari dataset asli, target dan duration boleh ikut disertakan.
    df_input = df.drop(columns=[kol for kol in ["y", "duration"] if kol in df.columns], errors="ignore")
    kurang = [kol for kol in FITUR if kol not in df_input.columns]

    if kurang:
        raise gr.Error(
            "Kolom berikut belum tersedia: " + ", ".join(kurang) +
            ". Gunakan template CSV yang disediakan."
        )

    model = models[MODEL_TERBAIK]
    hasil = df.copy()
    hasil["prediksi"] = model.predict(df_input[FITUR])

    proba = model.predict_proba(df_input[FITUR])
    idx_yes = list(model.classes_).index("yes")
    hasil["probabilitas_yes"] = proba[:, idx_yes].round(4)

    out_path = "hasil_prediksi_bank_deposit.csv"
    hasil.to_csv(out_path, index=False)

    ringkasan = (
        f"Jumlah nasabah diproses: {len(hasil)} | "
        f"Prediksi Yes: {(hasil['prediksi'] == 'yes').sum()} | "
        f"Prediksi No: {(hasil['prediksi'] == 'no').sum()}"
    )
    return ringkasan, hasil.head(100), out_path

def gambar_perbandingan_akurasi():
    fig, ax = plt.subplots(figsize=(8, 4))
    urut = df_evaluasi.sort_values("Akurasi", ascending=True)
    ax.barh(urut["Metode"], urut["Akurasi"], color=["#77A6A6", "#4E8098", "#173F5F"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Akurasi")
    ax.set_title("Perbandingan Akurasi Tiga Model")
    for i, nilai in enumerate(urut["Akurasi"]):
        ax.text(max(0.01, nilai - 0.10), i, f"{nilai:.1%}", va="center", color="white", fontweight="bold")
    fig.tight_layout()
    return fig


def gambar_confusion_matrix(model_pilihan):
    cm = confusion_matrix(y_test, prediksi_test[model_pilihan], labels=["no", "yes"])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Tidak berlangganan", "Berlangganan"],
        yticklabels=["Tidak berlangganan", "Berlangganan"], ax=ax
    )
    ax.set_xlabel("Prediksi model")
    ax.set_ylabel("Kondisi aktual")
    ax.set_title("Confusion Matrix — " + model_pilihan)
    fig.tight_layout()
    return fig


def tabel_classification_report(model_pilihan):
    report = classification_report(
        y_test, prediksi_test[model_pilihan],
        labels=["no", "yes"],
        target_names=["Tidak berlangganan", "Berlangganan"],
        output_dict=True,
        zero_division=0
    )
    return pd.DataFrame(report).transpose().round(3).reset_index(names="Kelas/Metrik")


def gambar_feature_importance():
    model_rf = models["Random Forest"]
    nama_fitur = model_rf.named_steps["preprocessor"].get_feature_names_out()
    nilai_importance = model_rf.named_steps["classifier"].feature_importances_

    imp = pd.Series(nilai_importance, index=nama_fitur).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.plot.barh(ax=ax, color="#238B8E")
    ax.set_title("15 Fitur Paling Berpengaruh — Random Forest")
    ax.set_xlabel("Feature importance")
    fig.tight_layout()
    return fig


def gambar_distribusi_target():
    jumlah = y.value_counts().reindex(["no", "yes"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["Tidak berlangganan", "Berlangganan"], jumlah.values,
           color=["#8CA3B8", "#238B8E"])
    ax.set_title("Distribusi Target pada Dataset")
    ax.set_ylabel("Jumlah nasabah")
    fig.tight_layout()
    return fig

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');
.gradio-container {font-family:'DM Sans',sans-serif!important; background:#f3f6fb!important;}
#app-shell {max-width:1450px; margin:auto;}
#hero {background:linear-gradient(120deg,#10213d 0%,#17465b 58%,#07827e 100%);
border-radius:22px; padding:28px 32px; color:white; margin:8px 0 18px;
box-shadow:0 12px 30px rgba(16,33,61,.15);}
#hero h1 {font-family:'Plus Jakarta Sans',sans-serif; font-size:29px; color:#fff; margin:7px 0;}
#hero p {color:#dceaf1; font-size:13px; margin:0; line-height:1.6;}
.pill {display:inline-block; background:#ffffff20; border:1px solid #ffffff35;
padding:5px 10px; border-radius:30px; font-size:10px; letter-spacing:1px; font-weight:800;}
.kpi {background:#fff; border:1px solid #e4eaf2; border-radius:15px;
padding:16px 18px; box-shadow:0 4px 14px #1428460a; min-height:85px;}
.kpi-label {font-size:10px; color:#78869a; text-transform:uppercase; letter-spacing:.8px; font-weight:800;}
.kpi-value {font-family:'Plus Jakarta Sans',sans-serif; font-size:24px; color:#172b49; font-weight:800; margin-top:7px;}
.kpi-note {font-size:10px; color:#8995a6; margin-top:3px;}
.gradio-container button.primary {background:linear-gradient(100deg,#087e82,#0c9b91)!important;
border:0!important; border-radius:10px!important; font-weight:800!important;}
.gradio-container input,.gradio-container textarea,.gradio-container select {border-radius:9px!important;}
.gradio-container button[role="tab"] {font-weight:700!important;}
"""

with gr.Blocks(
    title="BankWise | Deposit Insight",
    theme=gr.themes.Soft(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate
    ),
    css=custom_css
) as demo:
    with gr.Column(elem_id="app-shell"):
        gr.HTML("""
        <div id="hero">
          <div class="pill">BANKING ANALYTICS • MACHINE LEARNING</div>
          <h1>BankWise <span style="color:#75e0d0">/</span> Deposit Insight</h1>
          <p>Dashboard prediksi minat nasabah terhadap deposito berjangka.
          Analisis profil nasabah, bandingkan tiga algoritma, dan bantu tim pemasaran
          memahami potensi respons kampanye secara lebih terukur.</p>
        </div>
        """)

        with gr.Row():
            gr.HTML(f"""<div class="kpi"><div class="kpi-label">Total data nasabah</div>
            <div class="kpi-value">{len(data):,}</div><div class="kpi-note">Dataset UCI Bank Marketing</div></div>""")
            gr.HTML(f"""<div class="kpi"><div class="kpi-label">Fitur model</div>
            <div class="kpi-value">{len(FITUR)}</div><div class="kpi-note">Duration dikecualikan</div></div>""")
            gr.HTML(f"""<div class="kpi"><div class="kpi-label">Algoritma</div>
            <div class="kpi-value">03</div><div class="kpi-note">LR • KNN • Random Forest</div></div>""")
            gr.HTML(f"""<div class="kpi"><div class="kpi-label">Model F1 terbaik</div>
            <div class="kpi-value" style="font-size:17px">{MODEL_TERBAIK}</div><div class="kpi-note">Kelas berlangganan (yes)</div></div>""")

        gr.Markdown("### Workspace analitik")
        gr.Markdown("<span style='color:#7b8798'>Pilih menu untuk memprediksi nasabah, menguji banyak data, atau melihat performa algoritma.</span>")

        with gr.Tabs():
            with gr.Tab("✦ Prediksi Satu Nasabah"):
                gr.Markdown("### Simulasi profil calon nasabah")
                gr.Markdown("<span style='color:#7b8798'>Masukkan informasi nasabah dan riwayat kampanye. Pilih algoritma untuk menghasilkan prediksi.</span>")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### 01 / Profil nasabah")
                        age = gr.Slider(18, 95, value=35, step=1, label="Usia (tahun)")
                        job = gr.Dropdown(JOB_CHOICES, value="management", label="Jenis pekerjaan")
                        marital = gr.Dropdown(MARITAL_CHOICES, value="married", label="Status pernikahan")
                        education = gr.Dropdown(EDUCATION_CHOICES, value="secondary", label="Pendidikan")
                        balance = gr.Number(value=1500, label="Rata-rata saldo tahunan (euro)")
                    with gr.Column():
                        gr.Markdown("#### 02 / Kondisi keuangan")
                        default = gr.Radio(YES_NO_CHOICES, value="no", label="Memiliki kredit bermasalah/default?")
                        housing = gr.Radio(YES_NO_CHOICES, value="yes", label="Memiliki pinjaman perumahan/KPR?")
                        loan = gr.Radio(YES_NO_CHOICES, value="no", label="Memiliki pinjaman pribadi?")
                        contact = gr.Dropdown(CONTACT_CHOICES, value="cellular", label="Jenis komunikasi")
                        poutcome = gr.Dropdown(POUTCOME_CHOICES, value="unknown", label="Hasil kampanye sebelumnya")
                    with gr.Column():
                        gr.Markdown("#### 03 / Riwayat kampanye")
                        day = gr.Slider(1, 31, value=15, step=1, label="Tanggal kontak terakhir")
                        month = gr.Dropdown(MONTH_CHOICES, value="may", label="Bulan kontak")
                        campaign = gr.Number(value=2, precision=0, label="Kontak pada kampanye saat ini")
                        pdays = gr.Number(value=-1, precision=0, label="Hari sejak kontak sebelumnya (-1 = belum pernah)")
                        previous = gr.Number(value=0, precision=0, label="Jumlah kontak pada kampanye sebelumnya")
                model_input = gr.Dropdown(list(models.keys()), value=MODEL_TERBAIK, label="Pilih algoritma")
                tombol = gr.Button("✦ ANALISIS MINAT DEPOSITO", variant="primary", size="lg")
                with gr.Row():
                    hasil_teks = gr.Markdown()
                    hasil_prob = gr.Label(label="Probabilitas prediksi")
                tombol.click(
                    prediksi_satu,
                    inputs=[age, job, marital, education, default, balance, housing, loan,
                            contact, day, month, campaign, pdays, previous, poutcome, model_input],
                    outputs=[hasil_teks, hasil_prob]
                )
                gr.Markdown(
                    "**Catatan:** prediksi merupakan estimasi berbasis pola data historis, bukan keputusan resmi bank. "
                    "Fitur durasi panggilan tidak digunakan karena belum tersedia sebelum nasabah dihubungi."
                )

            with gr.Tab("⇧ Prediksi Banyak Nasabah (CSV)"):
                gr.Markdown("### Batch prediction")
                gr.Markdown(
                    "Unggah CSV yang berisi 15 kolom fitur model. Kamu dapat mengunduh template di bawah. "
                    "Jika memakai CSV asli UCI, kolom `y` dan `duration` boleh ikut disertakan; keduanya akan diabaikan saat prediksi."
                )
                gr.File(value=template_path, label="Unduh template CSV", interactive=False)
                file_in = gr.File(label="Upload file CSV nasabah", file_types=[".csv"])
                tombol_batch = gr.Button("PROSES & PREDIKSI SEMUA NASABAH", variant="primary")
                ringkasan_batch = gr.Markdown()
                tabel_out = gr.Dataframe(label="Preview hasil prediksi (maksimal 100 baris)")
                file_out = gr.File(label="Unduh seluruh hasil prediksi")
                tombol_batch.click(
                    prediksi_banyak,
                    inputs=file_in,
                    outputs=[ringkasan_batch, tabel_out, file_out]
                )

            with gr.Tab("▥ Perbandingan Model"):
                gr.Markdown("### Model performance overview")
                gr.Markdown(
                    "Metrik dihitung pada data testing. Karena kelas `yes` lebih sedikit, "
                    "perhatikan Precision, Recall, dan F1-Score kelas `yes`, tidak hanya akurasi."
                )
                gr.Dataframe(value=df_evaluasi, label="Perbandingan metrik ketiga algoritma", interactive=False)
                with gr.Row():
                    gr.Plot(value=gambar_perbandingan_akurasi(), label="Perbandingan akurasi")
                    gr.Plot(value=gambar_distribusi_target(), label="Distribusi target")
                gr.Markdown(f"**Model dengan F1-Score kelas yes tertinggi pada pengujian ini:** {MODEL_TERBAIK}")

            with gr.Tab("▤ Evaluasi Model"):
                gr.Markdown("### Classification diagnostics")
                pilih_model = gr.Dropdown(list(models.keys()), value=MODEL_TERBAIK, label="Pilih algoritma")
                with gr.Row():
                    plot_cm = gr.Plot(value=gambar_confusion_matrix(MODEL_TERBAIK), label="Confusion matrix")
                    tabel_report = gr.Dataframe(
                        value=tabel_classification_report(MODEL_TERBAIK),
                        label="Classification report",
                        interactive=False
                    )
                pilih_model.change(gambar_confusion_matrix, inputs=pilih_model, outputs=plot_cm)
                pilih_model.change(tabel_classification_report, inputs=pilih_model, outputs=tabel_report)

            with gr.Tab("★ Feature Importance"):
                gr.Markdown("### Faktor yang paling berpengaruh menurut Random Forest")
                gr.Markdown(
                    "Feature importance menunjukkan kontribusi relatif fitur dalam model Random Forest. "
                    "Nilai ini bukan hubungan sebab-akibat."
                )
                gr.Plot(value=gambar_feature_importance(), label="15 fitur teratas")

            with gr.Tab("ⓘ Informasi Dataset"):
                gr.Markdown("""
                ### UCI Bank Marketing Dataset

                Dataset berisi hasil kampanye pemasaran langsung melalui telepon dari sebuah bank di Portugal.
                Tujuan klasifikasi adalah memprediksi apakah nasabah berlangganan deposito berjangka.

                **Target `y`:**
                - `yes`: nasabah berlangganan deposito berjangka.
                - `no`: nasabah tidak berlangganan deposito berjangka.

                **Sumber:** UCI Machine Learning Repository, dataset ID 222.
                **Jumlah data:** 45.211 baris.
                **Jumlah fitur asli:** 16 fitur input.
                **Fitur yang dipakai model:** 15 fitur; `duration` dikeluarkan untuk menghindari penggunaan informasi yang baru tersedia setelah panggilan.

                Kategori `unknown` dipertahankan sebagai nilai kategori sesuai dataset sumber. Nilai `pdays = -1` berarti nasabah belum pernah dihubungi pada kampanye sebelumnya.
                """)
                gr.Dataframe(value=data.head(15), label="Preview 15 baris dataset asli", interactive=False)

        gr.HTML("<div style='text-align:center;color:#8995a6;font-size:11px;padding:18px'>BANKWISE • DEPOSIT SUBSCRIPTION ANALYTICS • MACHINE LEARNING PROJECT</div>")

if __name__ == "__main__":
    demo.launch()
