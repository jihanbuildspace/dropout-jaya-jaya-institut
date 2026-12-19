<div align="center">

# Jaya Jaya Institut: Prediksi dan Monitoring Dropout Mahasiswa

Proyek akhir kelas **Belajar Penerapan Data Science** (Dicoding).
Analisis data, dashboard Metabase, dan prototype prediksi risiko dropout.

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-2f5d50?logo=streamlit&logoColor=white)](https://jihan-dropout-jaya-jaya-institut.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.13-3776ab?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic%20Regression-f7931e?logo=scikitlearn&logoColor=white)
![Metabase](https://img.shields.io/badge/Dashboard-Metabase-509ee3)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.975-b8472a)

**[Coba prototype langsung](https://jihan-dropout-jaya-jaya-institut.streamlit.app/)**

<img src="images/prototype_streamlit.png" alt="Prototype Streamlit" width="320">
<img src="jihankusumawwardhani_dicoding-dashboard.png" alt="Dashboard Metabase" width="520">

</div>

## Ringkasan

- **Dropout rate 39,1%** dari 3.630 mahasiswa yang sudah punya hasil akhir. Mahasiswa Enrolled (794) dijadikan daftar prioritas, bukan data latih.
- **Sinyal terkuat:** tunggakan biaya kuliah (94% dropout), tidak lulus mata kuliah di semester awal, dan memiliki utang.
- **Model:** Logistic Regression dengan 19 fitur. Pada data uji: ROC-AUC 0,975, recall 0,94, precision 0,86.
- **Dashboard:** 17 kartu di Metabase untuk memantau dropout per kelompok dan 10 mahasiswa aktif dengan risiko tertinggi.

## Isi repositori

- `notebook.ipynb`: pembersihan data, EDA, pemodelan, dan evaluasi.
- `app.py`: prototype Streamlit (prediksi individu, prediksi massal, tentang model).
- `model/dropout_model.joblib`: model terlatih.
- `dashboard/`: skrip pembuat dashboard Metabase, `institut.sqlite`, dan database Metabase (zip).
- `data/`: data mahasiswa dan contoh input prediksi massal.
- `images/`: grafik hasil analisis.
- `requirements.txt` dan `.streamlit/config.toml`: dependensi dan tema aplikasi.

---

## Business Understanding

Jaya Jaya Institut adalah institusi pendidikan tinggi yang berdiri sejak tahun 2000 dan telah mencetak banyak lulusan dengan reputasi baik. Namun, cukup banyak mahasiswa yang tidak menyelesaikan pendidikannya (dropout). Dropout yang tinggi merugikan mahasiswa dan institusi. Jaya Jaya Institut ingin mengenali mahasiswa yang berpotensi dropout sedini mungkin agar dapat diberi bimbingan khusus, dan ingin dashboard untuk memahami data serta memonitor performa mahasiswa.

### Permasalahan Bisnis

1. Berapa tingkat dropout dan faktor apa saja yang berkaitan dengan dropout?
2. Kelompok mahasiswa mana yang paling rentan dropout?
3. Bagaimana institusi dapat memantau performa dan risiko mahasiswa secara berkelanjutan?
4. Dapatkah mahasiswa yang berisiko dropout dikenali lebih awal?

### Cakupan Proyek

- Pembersihan, eksplorasi, dan analisis data mahasiswa (`notebook.ipynb`).
- Business dashboard Metabase untuk monitoring (`metabase.db.mv.db`, folder `dashboard/`).
- Model machine learning klasifikasi dropout (`model/dropout_model.joblib`) dan prototype Streamlit (`app.py`).
- Rekomendasi action items.

### Persiapan

Sumber data: https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance (salinan di `data/data.csv`, pemisah kolom `;`).

Catatan kualitas data: data berisi 4.424 mahasiswa dan 37 kolom tanpa nilai kosong dan tanpa duplikat. Kolom target `Status` berisi Graduate (2.209), Dropout (1.421), dan Enrolled (794). Mahasiswa Enrolled belum memiliki hasil akhir, sehingga mereka **tidak dipakai untuk analisis faktor dan pelatihan model** (menganggap mereka non-dropout akan menurunkan angka dropout secara semu). Analisis memakai 3.630 mahasiswa dengan hasil akhir (**dropout rate 39,1%**). Mahasiswa Enrolled diberi skor risiko oleh model sebagai daftar prioritas bimbingan.

Setup environment (Python 3.13, versi yang dipakai menjalankan notebook ini):

```
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install notebook             # hanya jika ingin membuka notebook
jupyter notebook notebook.ipynb
```

## Business Dashboard

Dashboard dibuat dengan **Metabase** dan diekspor sebagai `metabase.db.mv.db` (lihat `dashboard/metabase.db.mv.db.zip`). Dashboard bernama "Dropout Monitoring - Jaya Jaya Institut" dengan 17 kartu: 4 kartu angka (KPI), 12 grafik, dan 1 tabel.

- Email: `root@mail.com`
- Password: `root123`

![Dashboard Metabase](jihankusumawwardhani_dicoding-dashboard.png)

### Cara membuka dashboard

Berkas `metabase.jar` tidak disertakan karena ukurannya besar. Di repositori ini database dashboard dikemas sebagai `dashboard/metabase.db.mv.db.zip` (ekstrak dulu, lalu letakkan `metabase.db.mv.db` dan `institut.sqlite` di folder yang sama dengan `metabase.jar`). Unduh dari situs resmi Metabase (versi 0.50.26, butuh Java 21), lalu jalankan dari folder ini supaya `metabase.db.mv.db` dan `institut.sqlite` terbaca:

```
java -jar metabase.jar
```

Buka alamat yang tampil di konsol (biasanya http://localhost:3000) dan login dengan akun di atas. Skrip pembuat dashboard dan petunjuk lengkap ada di `dashboard/README_dashboard.md`.

### KPI utama

- **Total mahasiswa: 4.424.** Seluruh mahasiswa, termasuk 794 yang masih aktif (Enrolled).
- **Mahasiswa dropout: 1.421.** Dari 3.630 mahasiswa yang sudah punya hasil akhir.
- **Dropout rate: 39,1%.** Dropout dibagi mahasiswa dengan hasil akhir (lulus atau dropout).
- **Mahasiswa aktif berisiko tinggi: 449.** Dari 794 mahasiswa Enrolled, 449 mendapat skor risiko tinggi dari model (121 sedang, 224 rendah). Ini daftar prioritas bimbingan, bukan perkiraan jumlah dropout, karena mahasiswa aktif rata-rata baru meluluskan lebih sedikit mata kuliah dibanding yang sudah lulus.

### Fungsi setiap grafik

Semua grafik dropout rate menunjukkan persen mahasiswa dropout per kelompok, sehingga staf bisa membandingkan kelompok mana yang paling rentan.

- **Biaya kuliah**: menunggak 94% dropout, lunas 31%.
- **Memiliki utang**: berutang 76%, tidak berutang 34%.
- **Beasiswa**: bukan penerima 48%, penerima 14%.
- **Program studi (n minimal 100)**: Informatics Engineering 87%, Equinculture 65%, Management malam 64%, Basic Education 60%, hingga Nursing 18%.
- **Mata kuliah lulus semester 1 dan 2**: tidak lulus satu pun 88% (semester 1) dan 91% (semester 2), sedangkan lulus 7 atau lebih hanya 12% dan 9%.
- **Usia saat mendaftar**: 17-19 tahun 25%, 26-30 tahun 70%.
- **Nilai masuk**: di bawah 110 sebesar 59%, di atas 140 sebesar 31%.
- **Jenis kelamin**: laki-laki 56%, perempuan 30%.
- **Waktu kuliah**: malam 51%, pagi 38%.
- **Sebaran tingkat risiko mahasiswa aktif**: jumlah mahasiswa Enrolled per tingkat risiko.
- **Mahasiswa aktif berisiko tinggi per program studi**: Management 69, Informatics Engineering 58, Veterinary Nursing 45, Basic Education 39, Animation and Multimedia Design 30.
- **Tabel 10 mahasiswa aktif dengan risiko tertinggi**: daftar siapa yang perlu dihubungi lebih dulu.

### Insight utama dan kaitannya dengan tindakan

1. **Masalah keuangan adalah sinyal terkuat.** Tunggakan biaya kuliah (94%) dan utang (76%) hampir selalu berujung dropout. Tindakan: deteksi tunggakan sejak bulan pertama dan tawarkan cicilan atau beasiswa.
2. **Kegagalan akademik semester awal menandai dropout.** Sekitar 9 dari 10 mahasiswa yang tidak lulus satu pun mata kuliah di semester 1 akhirnya dropout. Tindakan: remedial dan bimbingan akademik tepat setelah ujian semester 1.
3. **Beasiswa melindungi.** Dropout hanya 14% pada penerima beasiswa. Tindakan: prioritaskan beasiswa untuk mahasiswa berisiko secara finansial.
4. **Usia dewasa dan kuliah malam lebih rentan** (usia 26-30 tahun 70%, kuliah malam 51%). Tindakan: jadwal fleksibel dan pendampingan khusus mahasiswa pekerja.
5. **Beberapa program studi jauh di atas rata-rata** (Informatics Engineering 87%). Tindakan: tinjau beban kurikulum dan dukungan di program tersebut.

Temuan ini adalah asosiasi, bukan bukti sebab-akibat. Tunggakan biaya, misalnya, bisa menjadi penyebab sekaligus akibat dari keputusan berhenti kuliah.

## Menjalankan Sistem Machine Learning

Prototype dibuat dengan Streamlit: staf akademik mengisi data satu mahasiswa (profil, pendaftaran, keuangan, dan performa semester 1 dan 2) dan mendapat skor risiko dropout, tingkat risiko (Rendah, Sedang, Tinggi), serta faktor yang paling menaikkan atau menurunkan risiko. Halaman Prediksi massal menerima berkas CSV untuk memprediksi banyak mahasiswa sekaligus, dan halaman Tentang model menjelaskan cara skor dihitung.

**Link prototype (Streamlit Community Cloud): https://jihan-dropout-jaya-jaya-institut.streamlit.app/**

![Prototype Streamlit](images/prototype_streamlit.png)

Menjalankan di komputer sendiri:

```
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di http://localhost:8501. Buka halaman "Prediksi individu" di sidebar, klik "Isi contoh risiko tinggi" atau "Isi contoh risiko rendah" untuk mencoba, lalu tekan "Hitung risiko dropout". Untuk prediksi banyak mahasiswa, buka halaman "Prediksi massal" lalu unggah berkas dengan 19 kolom fitur seperti `data/contoh_input_batch.csv`.

Deploy ke Streamlit Community Cloud: unggah folder ini (termasuk `.streamlit/config.toml` dan `logo.svg`) ke repositori GitHub publik, lalu pilih repositori di https://share.streamlit.io, atur main file path ke `app.py` dan Python 3.13 pada Advanced settings.

## Conclusion

Jawaban untuk setiap permasalahan bisnis, berdasarkan 3.630 mahasiswa dengan hasil akhir (1.421 dropout, dropout rate 39,1%).

**1. Berapa tingkat dropout dan faktor apa yang berkaitan?**
Dropout rate 39,1% dari mahasiswa yang sudah lulus atau dropout (32,1% jika seluruh 4.424 mahasiswa dihitung, karena 794 masih aktif). Faktor dengan hubungan terkuat:
- Biaya kuliah menunggak: 94% dropout, dibanding 31% pada yang lunas.
- Mata kuliah lulus: 88% dropout pada yang tidak lulus satu pun di semester 1 dan 91% di semester 2, dibanding 12% dan 9% pada yang lulus 7 atau lebih.
- Memiliki utang: 76% dibanding 34%.
- Beasiswa: 14% pada penerima dibanding 48% pada bukan penerima.
- Usia: 25% pada usia 17-19 tahun, naik menjadi 70% pada usia 26-30 tahun.
- Jenis kelamin laki-laki 56% dibanding perempuan 30%, dan nilai masuk di bawah 110 sebesar 59% dibanding 31% pada nilai di atas 140.

**2. Kelompok mana yang paling rentan?**
Mahasiswa yang menunggak biaya, berutang, tidak menerima beasiswa, tidak meluluskan mata kuliah di semester awal, mendaftar di usia di atas 25 tahun, dan laki-laki. Berdasarkan program studi: Informatics Engineering (87%), Equinculture (65%), Management malam (64%), dan Basic Education (60%), sedangkan Nursing (18%) dan Social Service (21%) paling rendah. Pada mahasiswa aktif yang diberi skor risiko tinggi, rata-rata mata kuliah lulus hanya 3,5 di semester 1 dan 3,0 di semester 2, dibanding 5,7 dan 5,9 pada kelompok risiko rendah.

**3. Bagaimana memantau secara berkelanjutan?**
Melalui dashboard Metabase: 4 KPI (total mahasiswa 4.424, dropout 1.421, dropout rate 39,1%, mahasiswa aktif berisiko tinggi 449), grafik dropout rate per faktor, sebaran risiko mahasiswa aktif, serta tabel 10 mahasiswa dengan risiko tertinggi. Institusi cukup memperbarui data dan menjalankan ulang notebook untuk menyegarkan angka dan skor.

**4. Dapatkah mahasiswa berisiko dikenali lebih awal?**
Ya. Model Logistic Regression (19 fitur) dipilih karena ROC-AUC cross-validation 0,946 setara dengan Random Forest dan Gradient Boosting, tetapi paling mudah dijelaskan. Pada data uji (726 mahasiswa) dengan threshold 0,46: ROC-AUC 0,975, recall dropout 0,94, precision 0,86, F1 0,90, akurasi 0,92. Artinya model menangkap sekitar 94 dari 100 mahasiswa yang akhirnya dropout. Model yang hanya memakai data sampai akhir semester 1 tetap baik (ROC-AUC 0,950, recall 0,89, precision 0,84), sehingga penandaan dapat dimulai lebih awal. Model dipakai sebagai alat prioritas bimbingan lewat prototype Streamlit, bukan penentu keputusan. Model memberi 449 dari 794 mahasiswa aktif skor risiko tinggi sebagai daftar prioritas.

Keterbatasan: semua temuan adalah asosiasi, bukan bukti sebab-akibat. Mahasiswa aktif belum punya hasil akhir sehingga angka risikonya tidak boleh dibaca sebagai perkiraan jumlah dropout. Data berasal dari satu institusi sehingga model perlu dievaluasi ulang sebelum dipakai di tempat lain.

### Rekomendasi Action Items

- Pantau tunggakan biaya kuliah sejak awal semester dan tawarkan cicilan atau keringanan, karena tunggakan adalah sinyal dropout terkuat (94%).
- Gunakan prototype Streamlit setiap akhir semester 1 untuk menandai mahasiswa berisiko, lalu perbarui skor setelah semester 2. Prioritaskan yang berisiko tinggi untuk dihubungi dosen wali.
- Sediakan remedial dan bimbingan akademik khusus bagi mahasiswa yang lulus kurang dari 3 mata kuliah di semester 1.
- Perluas beasiswa untuk mahasiswa dengan risiko finansial, karena penerima beasiswa hanya 14% yang dropout.
- Buat program pendampingan dan jadwal fleksibel untuk mahasiswa berusia di atas 25 tahun dan kelas malam.
- Tinjau beban kurikulum dan dukungan di program studi dengan dropout tinggi (Informatics Engineering, Equinculture, Management malam, Basic Education).
- Lengkapi data dengan alasan berhenti kuliah dan hasil akhir mahasiswa aktif, lalu latih ulang model setiap tahun ajaran.
