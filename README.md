<div align="center">

# 🩺 Model Doctor

**Akurasi 99% tapi ragu? Bawa modelmu ke dokter.**

Skill Claude Code untuk mencari tahu kenapa model machine learning bermasalah,<br>
membuktikan penyebabnya, lalu memperbaiki kodenya.

![Claude Code](https://img.shields.io/badge/Claude_Code-plugin-D97757)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Bahasa Indonesia** · [English](README.en.md)

</div>

---

## 💬 Cukup ceritakan keluhannya

> "Akurasi modelku 99%, ini beneran?"<br>
> "Di notebook bagus, kok di production jelek?"<br>
> "Skor test jauh di bawah train, kenapa ya?"<br>
> "Modelku nebak kelas 0 terus."

## 🔍 Contoh kasus: model yang "sempurna"

Model prediksi pelanggan kabur ini melaporkan **akurasi 1.000**. Model Doctor menemukan penyebabnya:

```text
[CRITICAL] 'closing_bill' predicts the target almost by itself
[WARNING]  5.7% of training rows are repeats of another row
[INFO]     Class 'yes' is only 13.9% of the data
```

`closing_bill` baru terisi **setelah** pelanggan pergi. Model tidak memprediksi, ia menyontek jawabannya.

| | Sebelum | Sesudah |
|---|---|---|
| Skor yang dilaporkan | Akurasi 1.000 (semu) | ROC AUC 0.758 (jujur) |
| Kolom `closing_bill` | Dipakai | Dibuang |
| 180 baris ganda | Tersebar di train dan test | Dihapus sebelum split |
| Pelanggan kabur yang tertangkap | 100% (semu) | 49%, dengan threshold 0.21 |

Skornya turun karena skor lama tidak nyata. Kedua skor memakai metrik dan data berbeda, jadi jangan dibandingkan langsung.

Datanya buatan dan masalahnya sengaja ditanam. Coba sendiri di [`examples/churn`](examples/churn), atau baca [hasil pemeriksaan lengkapnya](examples/churn/checkup.md).

## 🚀 Pasang

Di Claude Code:

```text
/plugin marketplace add Sifaaurahman18/model-doctor
/plugin install model-doctor@model-doctor
```

Skrip pemeriksaan butuh Python 3.10+ dengan scikit-learn dan pandas:

```bash
pip install "scikit-learn>=1.4" "pandas>=2.0"
```

Lalu buka folder proyekmu dan ceritakan masalahnya, atau panggil langsung:

```text
/model-doctor:model-doctor
```

## 🧭 Cara kerjanya

```mermaid
flowchart LR
    A[📋 Anamnesis] --> B[🔬 Periksa]
    B --> C[🧪 Diagnosis]
    C --> D[📝 Resep]
    D --> E[💊 Obati]
    E --> F[📊 Laporan]
```

| Langkah | Yang terjadi |
|---|---|
| **Anamnesis** | Claude membaca kode dan data, lalu bertanya hanya soal yang tidak ada di file |
| **Periksa** | Dua skrip mencari gejala di kode, data, dan prediksi |
| **Diagnosis** | Kecurigaan dibuktikan dengan eksperimen, bukan ditebak |
| **Resep** | Rencana perbaikan dijelaskan dulu, termasuk kalau skornya bakal turun |
| **Obati** | Perbaikan dilakukan satu per satu dan diukur ulang |
| **Laporan** | Vonis, bukti, sebelum-sesudah, dan hal yang belum diketahui |

## ✅ Yang diperiksa

| Bagian | Pemeriksaan |
|---|---|
| **Kebocoran data** | Kolom yang membocorkan jawaban, baris test yang ada di train, preprocessing atau resampling sebelum split, fitur dari masa depan |
| **Split** | Split acak dibandingkan dengan split per grup dan per waktu |
| **Metrik** | Jebakan akurasi, threshold, kalibrasi probabilitas, rentang ketidakpastian skor |
| **Model** | Overfitting, tidak lebih baik dari menebak, kalah dari model standar, kelompok data yang sering salah |
| **Data** | Baris ganda, label bertentangan, kelas timpang, drift, kategori baru |

## 🛠️ Pakai skripnya tanpa Claude

Cari kesalahan umum di kode (file `.py` dan notebook):

```bash
python skills/model-doctor/scripts/scan_code.py proyekku/
```

Periksa data dan hasil model:

```bash
python skills/model-doctor/scripts/checkup.py --train train.csv --test test.csv --target churned
```

Tambahkan `--score-col` atau `--pred-col` untuk memeriksa prediksi dari framework apa pun, termasuk PyTorch, XGBoost, dan R. Semua opsi ada di `--help`.

## ⚠️ Batasan

- Untuk **data tabel** (klasifikasi dan regresi). Belum untuk gambar, audio, atau LLM.
- Temuan skrip adalah **kecurigaan**, bukan vonis. Di data bunga iris, panjang kelopak ikut ditandai padahal sah. Karena itu ada langkah pembuktian.
- "Tidak ada temuan" bukan jaminan model sehat. Artinya pemeriksaan yang dijalankan tidak menemukan apa-apa.

## 🔒 Keamanan dan privasi

- File model (`.joblib`, `.pkl`) bisa menjalankan kode saat dibuka. Skrip menolaknya kecuali kamu menambahkan `--trust-model`.
- Skrip berjalan di komputermu dan tidak mengirim data ke mana pun. Namun, isi file dan hasil yang dibaca Claude tetap diproses oleh Claude, jadi ikuti aturan data di tempatmu.

## 📁 Struktur

```text
model-doctor/
├── .claude-plugin/        # manifest plugin dan marketplace
├── skills/model-doctor/
│   ├── SKILL.md           # alur kerja Claude
│   ├── references/        # panduan kebocoran, evaluasi, generalisasi, laporan
│   └── scripts/           # scan_code.py dan checkup.py
├── examples/churn/        # kasus contoh
└── tests/                 # 54 tes
```

## 🤝 Kontribusi

Ide, laporan bug, dan pull request dipersilakan.

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest
```

## 📄 Lisensi

[MIT](LICENSE) © Sifaaurahman18
