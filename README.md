# Klasifikasi Risiko Gagal Bayar Nasabah Kartu Kredit

**Project ID:** A07 – UAS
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

Dataset: *Default of Credit Card Clients* (UCI), 30.000 nasabah → 29.965 setelah penghapusan duplikat; 22,13% gagal bayar. Detail di [`data/README.md`](data/README.md).

## Status
Selesai: struktur repository, `src/`, notebook 01-05.
Belum: notebook 06-09 (eksperimen lanjutan, tuning, pemilihan model, evaluasi final) dan laporan akhir.
Model final belum dipilih.

## Cara menjalankan
Colab: buka notebook di `notebooks/` secara berurutan, lalu Runtime > Run all.
Lokal: `pip install -r requirements.txt`, lalu `jupyter notebook` dari folder repository.
Data dibaca dari `data/raw/` bila ada; bila tidak, diunduh dari UCI (perlu internet).
