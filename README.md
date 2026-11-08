# Klasifikasi Risiko Gagal Bayar Nasabah Kartu Kredit

**Project ID:** A07 – UTS Milestone 1
**Nama Kelompok:** A07
**Mata Kuliah / Institusi:** Program Studi Teknik Informatika, Fakultas Informatika, Universitas Mikroskil (2026)

## Anggota
| Nama | NIM |
|---|---|
| Saskia Anggi Pratiwi | 231110909 |
| Mirawati Hutasoit | 231110639 |
| Ade Kurnia Setialu | 231110333 |

## Deskripsi Masalah
Gagal bayar kartu kredit adalah sumber risiko kredit utama bagi bank. Proyek ini memprediksi apakah seorang nasabah akan **gagal bayar pada bulan berikutnya** (klasifikasi biner, kelas positif = gagal bayar) berdasarkan profil nasabah, riwayat status pembayaran, jumlah tagihan, dan jumlah pembayaran selama enam bulan terakhir. Pendekatan: supervised learning dengan classical machine learning.

Dataset: *Default of Credit Card Clients* (UCI), 30.000 nasabah → 29.965 setelah penghapusan duplikat; 22,13% gagal bayar. Detail di [`dataset/README.md`](dataset/README.md).

## Ringkasan Hasil Awal (Milestone 1)
- Evaluasi: split 80:20 stratified (`random_state=42`), 5-fold stratified CV pada data latih, satu kali evaluasi pada data uji. Metrik utama: Recall, F1, PR-AUC.
- Model: Dummy, Logistic Regression (baseline), LogReg + class_weight, Decision Tree, KNN, Random Forest, HistGradientBoosting.
- Riwayat pembayaran (PAY_*) adalah sinyal paling kuat; Accuracy menyesatkan (Dummy sudah 0,779).
- Random Forest dan HistGradientBoosting memberi PR-AUC tertinggi pada CV (0,560 dan 0,564 vs baseline 0,510), lebih baik dari baseline di 5/5 fold, tetapi belum dapat dibedakan satu sama lain.
- `class_weight` menaikkan Recall (0,319 → 0,625 pada LogReg) tanpa memperbaiki PR-AUC.
- Pemilihan model final, tuning, dan penyetelan ambang dijadwalkan pada tahap menuju UAS.

## Struktur Repository
```
.
├── README.md
├── requirements.txt
├── notebook/
│   └── A07_UTS_Klasifikasi_Risiko_Kredit.ipynb   # kode eksperimen
├── dataset/
│   └── README.md                                  # dokumentasi sumber dataset
├── results/                                       # keluaran CSV/JSON dari notebook
│   ├── cv_results.csv, cv_table.csv, test_results.csv
│   ├── selisih_per_fold_vs_baseline.csv, ablasi_feature_engineering.csv
│   ├── tabel_hasil_eksperimen_awal.csv, daftar_model.csv
│   ├── kamus_data.csv, tipe_data_fitur.csv, outlier_summary.csv
│   ├── contoh_data_setelah_preprocessing.csv
│   └── summary.json
├── figures/                                       # gambar keluaran notebook
└── laporan/
    └── A07_UTS_Klasifikasi_Risiko_Kredit.pdf      # laporan UTS Milestone 1
```

## Petunjuk Penggunaan
1. **Google Colab (disarankan):** unggah/buka `notebook/A07_UTS_Klasifikasi_Risiko_Kredit.ipynb`, lalu **Runtime → Run all**.
2. **Lokal:**
   ```bash
   git clone <URL-REPOSITORY>
   cd A07-klasifikasi-risiko-kredit
   pip install -r requirements.txt
   jupyter notebook notebook/A07_UTS_Klasifikasi_Risiko_Kredit.ipynb
   ```
3. Butuh koneksi internet karena dataset diunduh otomatis dari UCI; tidak perlu file lokal tambahan.
4. Notebook menghasilkan folder `results/` dan `figures/`. Semua angka di laporan dapat ditelusuri ke berkas tersebut (pemetaan ada di Bagian 10.2 laporan).

**Reproduksibilitas:** `random_state=42`; scikit-learn 1.6.1, pandas 2.2.3 (versi lengkap di `results/summary.json`). Angka dapat bergeser tipis bila versi pustaka berbeda.

**Notebook Colab:** https://colab.research.google.com/drive/1WqNptniJY639rkLpN_SuLmmqoiN_triW?usp=sharing

## Referensi
1. I.-C. Yeh and C. Lien, *Expert Syst. Appl.*, vol. 36, no. 2, pp. 2473–2480, 2009.
2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR, 2011.
3. T. Saito and M. Rehmsmeier, *PLoS ONE*, vol. 10, no. 3, 2015.
