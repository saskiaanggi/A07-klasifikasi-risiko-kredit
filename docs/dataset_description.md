# Dokumentasi Sumber Dataset

**Nama dataset:** Default of Credit Card Clients
**Sumber:** UCI Machine Learning Repository
**Halaman dataset:** https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
**Unduhan langsung:** https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip
**Donor / pembuat:** I-Cheng Yeh
**Referensi:** I.-C. Yeh and C. Lien, "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients," *Expert Systems with Applications*, vol. 36, no. 2, pp. 2473–2480, 2009. doi: 10.1016/j.eswa.2007.12.020

## Ringkasan
- 30.000 observasi (nasabah kartu kredit satu bank di Taiwan, April–September 2005), 23 fitur + 1 target (`default`).
- Target: gagal bayar bulan berikutnya (1 = ya, 0 = tidak).
- Tidak ada missing value; 35 baris duplikat (dihapus, tersisa 29.965 baris).
- Kode tidak terdokumentasi: EDUCATION 0/5/6 (digabung ke 4) dan MARRIAGE 0 (digabung ke 3); PAY_* bernilai −2 dan 0 dipertahankan sebagai skala ordinal.

## Cara akses
Dataset **diunduh otomatis oleh notebook** (tanpa file CSV lokal), sehingga tidak disimpan di repository ini. Kamus data lengkap ada di `results/kamus_data.csv`.

## Catatan etika
Atribut demografis (SEX, AGE, MARRIAGE, EDUCATION) dipakai hanya untuk keperluan akademik.
