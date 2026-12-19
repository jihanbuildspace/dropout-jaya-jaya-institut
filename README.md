<div align="center">

# Prediksi dan Monitoring Dropout Mahasiswa

### Studi Kasus Jaya Jaya Institut

Analisis data, dashboard monitoring, dan sistem prediksi risiko dropout
untuk membantu institusi pendidikan menemukan mahasiswa yang perlu didampingi sejak dini.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-2f5d50?style=for-the-badge&logo=streamlit&logoColor=white)](https://jihan-dropout-jaya-jaya-institut.streamlit.app/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Jihan%20Kusumawardhani-0a66c2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/jihankusumaw/)
[![Email](https://img.shields.io/badge/Email-Hubungi%20Saya-b8472a?style=for-the-badge&logo=gmail&logoColor=white)](mailto:jihankusumawwardhani@gmail.com)

![Python](https://img.shields.io/badge/Python-3.13-3776ab?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-f7931e?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-ff4b4b?logo=streamlit&logoColor=white)
![Metabase](https://img.shields.io/badge/Metabase-0.50-509ee3)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.975-2f5d50)

<br>

<img src="jihankusumawwardhani_dicoding-dashboard.png" alt="Dashboard Metabase" width="760">

</div>

---

## Daftar Isi

1. [Ringkasan Proyek](#ringkasan-proyek)
2. [Hasil Utama](#hasil-utama)
3. [Struktur Repositori](#struktur-repositori)
4. [Business Understanding](#business-understanding)
5. [Data dan Persiapan](#data-dan-persiapan)
6. [Business Dashboard](#business-dashboard)
7. [Model Machine Learning dan Prototype](#model-machine-learning-dan-prototype)
8. [Kesimpulan](#kesimpulan)
9. [Rekomendasi Action Items](#rekomendasi-action-items)
10. [Kontak dan Kolaborasi](#kontak-dan-kolaborasi)

---

## Ringkasan Proyek

Jaya Jaya Institut adalah institusi pendidikan tinggi yang berdiri sejak tahun 2000. Banyak mahasiswanya tidak menyelesaikan pendidikan (dropout), dan pihak institusi ingin mengenali mahasiswa berisiko sedini mungkin agar bisa diberi bimbingan khusus.

Proyek ini menjawab kebutuhan tersebut dengan tiga keluaran:

- **Analisis data** untuk memahami faktor yang berkaitan dengan dropout (`notebook.ipynb`).
- **Dashboard Metabase** untuk memantau dropout per kelompok mahasiswa (folder `dashboard/`).
- **Prototype prediksi** berbasis Streamlit yang menghitung skor risiko dropout satu per satu maupun massal.

Proyek ini dikerjakan sebagai proyek akhir kelas *Belajar Penerapan Data Science* di Dicoding.

<div align="center">

<img src="images/prototype_streamlit.png" alt="Prototype Streamlit" width="340">

**[Coba prototype secara langsung](https://jihan-dropout-jaya-jaya-institut.streamlit.app/)**

</div>

## Hasil Utama

- **Dropout rate 39,1%** dari 3.630 mahasiswa yang sudah memiliki hasil akhir (1.421 dropout).
- **Sinyal terkuat:** tunggakan biaya kuliah (94% dropout), tidak lulus satu pun mata kuliah di semester awal (88% sampai 91%), dan memiliki utang (76%).
- **Faktor pelindung:** penerima beasiswa hanya 14% yang dropout, dibanding 48% pada bukan penerima.
- **Model:** Logistic Regression dengan 19 fitur. Pada data uji (726 mahasiswa): ROC-AUC 0,975, recall 0,94, precision 0,86, F1 0,90, akurasi 0,92.
- **Daftar prioritas:** dari 794 mahasiswa aktif, 449 mendapat skor risiko tinggi untuk dihubungi dosen wali lebih dulu.

## Struktur Repositori

```
dropout-jaya-jaya-institut/
├── README.md
├── notebook.ipynb                  Pembersihan data, EDA, pemodelan, evaluasi
├── app.py                          Prototype Streamlit (3 halaman)
├── dropout_model.joblib            Model terlatih yang dipakai aplikasi
├── contoh_input_batch.csv          Contoh berkas untuk prediksi massal
├── requirements.txt                Dependensi Python
├── logo.svg                        Logo di sidebar aplikasi
├── jihankusumawwardhani_dicoding-dashboard.png
├── .streamlit/
│   └── config.toml                 Tema aplikasi
├── data/
│   ├── data.csv                    Data mahasiswa (sumber Dicoding)
│   ├── data_dashboard.csv          Data yang dimuat ke dashboard
│   ├── enrolled_risiko.csv         Skor risiko mahasiswa aktif
│   └── contoh_input_batch.csv      Contoh input prediksi massal
├── images/                         Grafik EDA, evaluasi model, tangkapan layar
└── dashboard/
    ├── README_dashboard.md         Petunjuk menjalankan dashboard
    ├── load_to_sqlite.py           Memuat data ke SQLite
    ├── setup_metabase_sqlite.py    Membuat 17 kartu dashboard lewat API Metabase
    ├── run_windows.ps1             Skrip menjalankan Metabase di Windows
    ├── institut.sqlite             Sumber data dashboard
    └── metabase.db.mv.db.zip       Database Metabase (ekstrak sebelum dipakai)
```

## Business Understanding

### Permasalahan Bisnis

1. Berapa tingkat dropout dan faktor apa saja yang berkaitan dengan dropout?
2. Kelompok mahasiswa mana yang paling rentan dropout?
3. Bagaimana institusi dapat memantau performa dan risiko mahasiswa secara berkelanjutan?
4. Dapatkah mahasiswa yang berisiko dropout dikenali lebih awal?

### Cakupan Proyek

- Pembersihan, eksplorasi, dan analisis data mahasiswa.
- Business dashboard Metabase untuk monitoring.
- Model klasifikasi dropout dan prototype Streamlit.
- Rekomendasi action items.

## Data dan Persiapan

**Sumber data:** [dicodingacademy/dicoding_dataset, students_performance](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance). Salinannya ada di `data/data.csv` (pemisah kolom `;`).

**Kualitas data.** Data berisi 4.424 mahasiswa dan 37 kolom, tanpa nilai kosong dan tanpa duplikat. Kolom target `Status` berisi Graduate (2.209), Dropout (1.421), dan Enrolled (794).

**Keputusan penting: mahasiswa Enrolled tidak dipakai untuk analisis faktor dan pelatihan model.** Mereka belum punya hasil akhir. Menganggap mereka non-dropout akan menurunkan angka dropout secara semu. Analisis memakai 3.630 mahasiswa dengan hasil akhir, sedangkan mahasiswa Enrolled diberi skor risiko oleh model sebagai daftar prioritas bimbingan.

**Menjalankan notebook** (Python 3.13):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install notebook
jupyter notebook notebook.ipynb
```

## Business Dashboard

Dashboard dibuat dengan **Metabase** (versi 0.50.26, butuh Java 21) dan bernama "Dropout Monitoring - Jaya Jaya Institut". Isinya 17 kartu: 4 kartu angka (KPI), 12 grafik, dan 1 tabel.

- Email login: `root@mail.com`
- Password login: `root123`

### KPI utama

- **Total mahasiswa: 4.424.** Seluruh mahasiswa, termasuk 794 yang masih aktif.
- **Mahasiswa dropout: 1.421.** Dari 3.630 mahasiswa yang sudah punya hasil akhir.
- **Dropout rate: 39,1%.** Dropout dibagi mahasiswa dengan hasil akhir (lulus atau dropout).
- **Mahasiswa aktif berisiko tinggi: 449.** Dari 794 mahasiswa Enrolled: 449 risiko tinggi, 121 sedang, 224 rendah. Ini daftar prioritas bimbingan, bukan perkiraan jumlah dropout.

### Grafik dropout rate per kelompok

- **Biaya kuliah:** menunggak 94%, lunas 31%.
- **Memiliki utang:** berutang 76%, tidak berutang 34%.
- **Beasiswa:** bukan penerima 48%, penerima 14%.
- **Program studi (n minimal 100):** Informatics Engineering 87%, Equinculture 65%, Management malam 64%, Basic Education 60%, hingga Nursing 18%.
- **Mata kuliah lulus semester 1 dan 2:** tidak lulus satu pun 88% dan 91%, sedangkan lulus 7 atau lebih hanya 12% dan 9%.
- **Usia saat mendaftar:** 17 sampai 19 tahun 25%, 26 sampai 30 tahun 70%.
- **Nilai masuk:** di bawah 110 sebesar 59%, di atas 140 sebesar 31%.
- **Jenis kelamin:** laki-laki 56%, perempuan 30%.
- **Waktu kuliah:** malam 51%, pagi 38%.

Selain itu ada grafik sebaran tingkat risiko mahasiswa aktif, grafik mahasiswa aktif berisiko tinggi per program studi, dan tabel 10 mahasiswa aktif dengan risiko tertinggi.

### Cara membuka dashboard

1. Unduh `metabase.jar` versi 0.50.26 dari situs resmi Metabase.
2. Ekstrak `dashboard/metabase.db.mv.db.zip`, lalu letakkan `metabase.db.mv.db` dan `institut.sqlite` di folder yang sama dengan `metabase.jar`.
3. Jalankan `java -jar metabase.jar`, buka alamat yang tampil di konsol (biasanya http://localhost:3000), dan login dengan akun di atas.

Skrip pembuat dashboard dan petunjuk lengkap ada di `dashboard/README_dashboard.md`.

### Insight utama

1. **Masalah keuangan adalah sinyal terkuat.** Tunggakan biaya kuliah dan utang hampir selalu berujung dropout.
2. **Kegagalan akademik semester awal menandai dropout.** Sekitar 9 dari 10 mahasiswa yang tidak lulus satu pun mata kuliah di semester 1 akhirnya dropout.
3. **Beasiswa melindungi.** Dropout hanya 14% pada penerima beasiswa.
4. **Usia dewasa dan kuliah malam lebih rentan.** Pola ini mengarah pada mahasiswa yang bekerja sambil kuliah.
5. **Beberapa program studi jauh di atas rata-rata**, misalnya Informatics Engineering (87%).

Temuan ini adalah asosiasi, bukan bukti sebab-akibat. Tunggakan biaya, misalnya, bisa menjadi penyebab sekaligus akibat dari keputusan berhenti kuliah.

## Model Machine Learning dan Prototype

### Model

- **Algoritma:** Logistic Regression dengan `class_weight="balanced"`, C = 0,3, threshold 0,46.
- **Praproses:** OneHotEncoder untuk Course, Application_mode, dan Marital_status, serta StandardScaler untuk fitur numerik. Total 19 fitur.
- **Alasan dipilih:** ROC-AUC cross-validation 0,946 setara dengan Random Forest dan Gradient Boosting, tetapi paling mudah dijelaskan kepada staf akademik.
- **Tingkat risiko:** Rendah (skor di bawah 0,30), Sedang (0,30 sampai di bawah 0,46), Tinggi (0,46 ke atas).

Hasil pada data uji (726 mahasiswa):

- ROC-AUC: 0,975
- Recall dropout: 0,937 (model menangkap sekitar 94 dari 100 mahasiswa yang akhirnya dropout)
- Precision: 0,858
- F1: 0,896
- Akurasi: 0,915

Model yang hanya memakai data sampai akhir semester 1 tetap baik (ROC-AUC 0,950, recall 0,89, precision 0,84), sehingga penandaan dapat dimulai lebih awal.

### Prototype Streamlit

**Link: https://jihan-dropout-jaya-jaya-institut.streamlit.app/**

Tiga halaman di sidebar:

- **Prediksi individu:** isi data satu mahasiswa untuk mendapat skor risiko, tingkat risiko, saran tindak lanjut, dan faktor yang menaikkan atau menurunkan risiko. Tombol "Isi contoh risiko tinggi" dan "Isi contoh risiko rendah" tersedia untuk mencoba.
- **Prediksi massal:** unggah berkas CSV berisi 19 kolom fitur (lihat `contoh_input_batch.csv`) dan unduh hasilnya.
- **Tentang model:** penjelasan cara skor dihitung dan metrik evaluasi.

Menjalankan di komputer sendiri:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di http://localhost:8501.

## Kesimpulan

Jawaban untuk setiap permasalahan bisnis, berdasarkan 3.630 mahasiswa dengan hasil akhir.

**1. Berapa tingkat dropout dan faktor apa yang berkaitan?**
Dropout rate 39,1% (32,1% jika seluruh 4.424 mahasiswa dihitung, karena 794 masih aktif). Faktor dengan hubungan terkuat adalah tunggakan biaya kuliah, jumlah mata kuliah yang lulus di semester 1 dan 2, memiliki utang, status beasiswa, usia saat mendaftar, jenis kelamin, dan nilai masuk.

**2. Kelompok mana yang paling rentan?**
Mahasiswa yang menunggak biaya, berutang, tidak menerima beasiswa, tidak meluluskan mata kuliah di semester awal, mendaftar di usia di atas 25 tahun, dan laki-laki. Berdasarkan program studi: Informatics Engineering (87%), Equinculture (65%), Management malam (64%), dan Basic Education (60%). Nursing (18%) dan Social Service (21%) paling rendah.

**3. Bagaimana memantau secara berkelanjutan?**
Melalui dashboard Metabase: 4 KPI, grafik dropout rate per faktor, sebaran risiko mahasiswa aktif, dan tabel 10 mahasiswa dengan risiko tertinggi. Institusi cukup memperbarui data dan menjalankan ulang notebook untuk menyegarkan angka dan skor.

**4. Dapatkah mahasiswa berisiko dikenali lebih awal?**
Ya. Model menangkap sekitar 94 dari 100 mahasiswa yang akhirnya dropout, dan tetap akurat dengan data sampai akhir semester 1. Model dipakai sebagai alat prioritas bimbingan lewat prototype Streamlit, bukan penentu keputusan.

**Keterbatasan.** Semua temuan adalah asosiasi, bukan bukti sebab-akibat. Mahasiswa aktif belum punya hasil akhir sehingga angka risikonya tidak boleh dibaca sebagai perkiraan jumlah dropout. Data berasal dari satu institusi, jadi model perlu dievaluasi ulang sebelum dipakai di tempat lain.

## Rekomendasi Action Items

- Pantau tunggakan biaya kuliah sejak awal semester dan tawarkan cicilan atau keringanan, karena tunggakan adalah sinyal dropout terkuat (94%).
- Gunakan prototype Streamlit setiap akhir semester 1 untuk menandai mahasiswa berisiko, lalu perbarui skor setelah semester 2. Prioritaskan yang berisiko tinggi untuk dihubungi dosen wali.
- Sediakan remedial dan bimbingan akademik khusus bagi mahasiswa yang lulus kurang dari 3 mata kuliah di semester 1.
- Perluas beasiswa untuk mahasiswa dengan risiko finansial, karena penerima beasiswa hanya 14% yang dropout.
- Buat program pendampingan dan jadwal fleksibel untuk mahasiswa berusia di atas 25 tahun dan kelas malam.
- Tinjau beban kurikulum dan dukungan di program studi dengan dropout tinggi (Informatics Engineering, Equinculture, Management malam, Basic Education).
- Lengkapi data dengan alasan berhenti kuliah dan hasil akhir mahasiswa aktif, lalu latih ulang model setiap tahun ajaran.

---

## Kontak dan Kolaborasi

Terbuka untuk kolaborasi proyek data science, analitik, dan pengembangan aplikasi web. Silakan hubungi saya:

<div align="center">

**Jihan Kusumawardhani**

[LinkedIn](https://www.linkedin.com/in/jihankusumaw/) &nbsp;&nbsp;·&nbsp;&nbsp; [Email](mailto:jihankusumawwardhani@gmail.com) &nbsp;&nbsp;·&nbsp;&nbsp; [GitHub](https://github.com/jihanbuildspace)

jihankusumawwardhani@gmail.com

</div>
