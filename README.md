# 🏦 Replikasi & Peningkatan Prediksi Persetujuan Pinjaman (Loan Approval Classification)

Proyek ini merupakan tugas mata kuliah **Kecerdasan Buatan** yang mereplikasi dan meningkatkan performa serta keadilan (*fairness*) dari penelitian mengenai prediksi kelayakan persetujuan pinjaman (*loan approval*) nasabah menggunakan berbagai metode *Machine Learning*.

---

## 📄 Artikel Ilmiah Utama
* **Judul:** *A Comparative Study of Loan Approval Prediction Using Machine Learning Methods*
* **Penulis:** Sinap, V. (2024)
* **Jurnal:** *Gazi University Journal of Science Part C: Design and Technology*, 12(2), 644–663.
* **DOI:** [https://doi.org/10.29109/gujsc.1455978](https://doi.org/10.29109/gujsc.1455978)
* **Reputasi:** Scopus Q2 (Tahun 2024)

---

## 💡 Latar Belakang & Peningkatan (Improvement)
* **Keterbatasan Paper Utama:** Pada penelitian acuan oleh Sinap (2024), model dilatih menggunakan dataset yang mengalami ketidakseimbangan kelas (*class imbalance*). Proporsi pengaju yang disetujui mencapai **68,7% (422 sampel)** sedangkan yang ditolak hanya **31,3% (192 sampel)**. Hal ini menyebabkan model cenderung bias terhadap kelas mayoritas (Approved) dan memiliki performa sensitivitas (*recall*) yang buruk untuk kelas minoritas (Rejected), meskipun akurasi nominalnya terlihat sangat tinggi (97.71%).
* **Metodologi Peningkatan (Improvement):** Proyek ini mengimplementasikan langkah penanganan ketidakseimbangan kelas berupa **Oversampling (Resampling)** pada kelas minoritas menggunakan pustaka `scikit-learn` sebelum pemodelan dilakukan. Dengan teknik ini, ukuran kelas minoritas ditingkatkan hingga setara dengan kelas mayoritas (masing-masing kelas berisi **422 sampel**, dengan total dataset seimbang sebesar **844 sampel**). Hasilnya adalah model klasifikasi yang lebih adil (*fair*), objektif, dan andal dalam mendeteksi risiko kredit macet (Rejected).

---

## 📁 Struktur Folder Proyek Aktual
Struktur direktori di bawah ini merupakan kondisi aktual dari berkas-berkas tugas yang telah selesai:

```
Tugas/
├── Paper_Utama/             # PDF dari Paper Utama yang direplikasi
│   └── Sinap_2024_Loan_Approval.pdf
├── Dataset/                 # Dataset asli yang digunakan (Loan Prediction Dataset)
│   └── train_u6lujuX_CVtuZ9i (1).csv
├── SourceCode/              # Script Python utama untuk pemodelan, evaluasi, dan visualisasi
│   └── loan_approval_improved.py
├── Notebook/                # Jupyter Notebook berisi alur eksperimen interaktif lengkap
│   └── loan_approval_improved.ipynb
├── Hasil_Eksperimen/        # Metrik evaluasi model (CSV) dan ringkasan hasil
│   ├── cv_results.csv        # Hasil evaluasi 10-Fold Cross-Validation
│   ├── results_kbest.csv     # Evaluasi skenario seleksi fitur K-Best
│   ├── results_no_fs.csv     # Evaluasi skenario tanpa seleksi fitur (Baseline)
│   ├── results_rfe.csv       # Evaluasi skenario seleksi fitur RFE
│   ├── summary_comparison.csv# Perbandingan akhir dengan paper acuan Sinap (2024)
│   └── Analisis Hasil.docx   # Laporan evaluasi hasil pengujian
├── Gambar_Grafik/           # 15 grafik visualisasi hasil eksperimen (.png)
│   ├── 01_distribusi_fitur.png
│   ├── 02_distribusi_numerik.png
│   ├── 03_loan_approval_by_feature.png
│   ├── 04_income_credit_analysis.png
│   ├── 05_resampling.png
│   ├── 06_heatmap_korelasi.png
│   ├── 07_train_test_split.png
│   ├── 08_kbest_selection.png
│   ├── 09_rfe_selection.png
│   ├── 10_accuracy_comparison_3scenarios.png
│   ├── 11_roc_curves_all_models.png
│   ├── 12_confusion_roc_best.png
│   ├── 13_feature_importance.png
│   ├── 14_kfold_detail.png
│   └── 15_final_comparison.png
├── Draft_Jurnal/            # Draft artikel ilmiah menggunakan template jurnal tujuan (Tahap 5)
│   ├── Optimasi Prediksi Persetujuan Pinjaman Menggunakan Random Forest Berbasis Resampling dan Recursive Feature Elimination.docx
│   └── Optimasi Prediksi Persetujuan Pinjaman Menggunakan Random Forest Berbasis Resampling dan Recursive Feature Elimination.pdf
├── Video_Demo/              # Folder rekaman presentasi dan demo kode program (maksimal 10 menit)
├── reference/               # Koleksi artikel ilmiah pendukung (Scopus Q1/Q2) beserta daftarnya
│   └── ... (20 berkas PDF artikel pendukung)
├── PROPOSAL SINGKAT TUGAS REPLIKASI KECERDASAN BUATAN.docx # Proposal awal tugas (Tahap 1)
├── Laporan Analisis Paper.docx                             # Analisis mendalam paper utama (Tahap 2)
└── README.md                                               # Berkas dokumentasi ini
```

---

## 📊 Ringkasan Hasil Eksperimen

Eksperimen membandingkan 5 algoritma klasifikasi utama:
1. **Logistic Regression (LR)**
2. **K-Nearest Neighbors (KNN)**
3. **Support Vector Machine (SVM)**
4. **Decision Tree (DT)**
5. **Random Forest (RF)**

### 1. Perbandingan Akurasi (Replikasi vs Artikel Asli Sinap 2024)

Berikut adalah ringkasan performa akurasi model pada versi replikasi (dengan teknik *Resampling* untuk dataset seimbang) dibandingkan dengan hasil asli yang dilaporkan pada artikel Sinap (2024):

| Algoritma Model | Tanpa FS | K-Best (k=8) | RFE (n=9) | RFE + K-Fold (k=10) | Best Replikasi (Balanced) | Artikel Asli (CV - Imbalanced) | Artikel Asli (Test - Imbalanced) | Selisih (Replikasi vs Artikel CV) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 72.99% | 72.99% | 72.99% | 73.82% | 73.82% | 76.72% | 79.50% | -2.90% |
| **K-Nearest Neighbors** | 89.10% | 87.68% | 88.15% | 88.75% | **89.10%** | 75.57% | 78.41% | **+13.53%** |
| **Support Vector Machine** | 90.52% | 84.36% | 90.05% | 88.98% | **90.52%** | 94.41% | 93.78% | -3.89% |
| **Decision Tree** | 88.63% | 87.20% | 89.10% | 87.08% | **89.10%** | 87.82% | 87.02% | **+1,28%** |
| **Random Forest** | 91.94% | 89.10% | 91.47% | 91.35% | **91.94%** | 97.71% | 97.68% | -5.77% |

### 2. Hasil Evaluasi Kestabilan & AUC (RFE Features)

Metrik performa model di bawah K-Fold Cross Validation (k=10) menggunakan fitur hasil seleksi RFE:

* **Logistic Regression:** CV Accuracy = 73.82% | Train-Test Accuracy = 72.99% | AUC = 0.81 | SD = 0.0382
* **K-Nearest Neighbors (KNN):** CV Accuracy = 88.75% | Train-Test Accuracy = 88.15% | AUC = 0.94 | SD = 0.0259
* **Support Vector Machine (SVM):** CV Accuracy = 88.98% | Train-Test Accuracy = 90.05% | AUC = 0.95 | SD = 0.0326
* **Decision Tree:** CV Accuracy = 87.08% | Train-Test Accuracy = 89.10% | AUC = 0.89 | SD = 0.0405
* **Random Forest (Best Model):** CV Accuracy = **91.35%** | Train-Test Accuracy = **91.47%** | AUC = **0.95** | SD = 0.0377

### 3. Temuan & Analisis Kritis:
1. **Peningkatan Drastis pada KNN (+13,53%) dan Decision Tree (+1,28%):** Penggunaan oversampling kelas minoritas berhasil meningkatkan performa klasifikasi algoritma KNN dan Decision Tree secara signifikan. Model berbasis jarak seperti KNN mampu menentukan batas keputusan (*decision boundary*) secara lebih adil tanpa terdistorsi oleh dominasi kelas mayoritas.
2. **Objektivitas Random Forest dan SVM:** Meskipun akurasi nominal model Random Forest (91,94%) dan SVM (90,52%) pada replikasi ini sedikit lebih rendah dibanding paper asli (RF: 97,71%, SVM: 94,41%), model versi replikasi kami jauh lebih stabil dan tidak bias (*fair classifier*) karena dilatih pada dataset seimbang. Pada paper asli, tingginya akurasi disumbang oleh bias terhadap kelas mayoritas (Approved: 68,7%) sementara tingkat kesalahan prediksi pada pengaju yang berisiko ditolak sangat tinggi.
3. **Efektivitas RFE:** Metode seleksi fitur rekursif (RFE, n=9) terbukti lebih unggul dibanding *K-Best* (k=8) dalam mempertahankan performa klasifikasi model dengan jumlah fitur yang lebih ringkas.
4. **Fitur Paling Berpengaruh:** Berdasarkan skor *feature importance* model Random Forest, fitur **Credit_History** dan **ApplicantIncome** terbukti menjadi dua fitur paling berpengaruh dalam klasifikasi kelayakan kredit nasabah.

---

## 🚀 Panduan Menjalankan Eksperimen

### 1. Prasyarat (Prerequisites)
Pastikan Python (versi >= 3.8) telah terinstal di sistem Anda. Pasang library dependensi yang diperlukan dengan menjalankan perintah berikut di terminal:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 2. Menjalankan Kode Program (.py)
Anda dapat mengeksekusi script Python utama untuk melakukan training model, hyperparameter tuning dengan GridSearchCV, memplot 15 grafik visualisasi ke folder `Gambar_Grafik/`, dan menyimpan metrik evaluasi hasil pengujian ke folder `Hasil_Eksperimen/`:
```bash
cd SourceCode
python loan_approval_improved.py
```

### 3. Menjalankan Jupyter Notebook (.ipynb)
Untuk melakukan eksperimen secara interaktif baris demi baris, gunakan notebook:
1. Masuk ke direktori `Notebook/`:
   ```bash
   cd Notebook
   ```
2. Jalankan server jupyter:
   ```bash
   jupyter notebook
   ```
3. Buka dan jalankan berkas **`loan_approval_improved.ipynb`**.

*Catatan: Semua path relatif di dalam notebook dan script telah dikonfigurasi secara otomatis untuk membaca dataset dari folder `../Dataset/`, menyimpan visualisasi ke folder `../Gambar_Grafik/`, dan menyimpan CSV hasil pengujian ke `../Hasil_Eksperimen/`.*

---

## 🏆 Kriteria Bonus Nilai yang Dicapai
Proyek ini memenuhi berbagai kriteria bonus nilai:
* **Metode Pembanding:** Membandingkan 5 model klasifikasi *Machine Learning* yang berbeda.
* **Hyperparameter Tuning:** Melakukan optimasi hyperparameter model menggunakan teknik pencarian grid (`GridSearchCV`).
* **Visualisasi Lengkap:** Menghasilkan 15 grafik analisis eksplorasi data (EDA), kurva ROC, matriks kebingungan (*confusion matrix*), korelasi heatmap, kestabilan K-Fold, peringkat kepentingan fitur (*feature importance*), dan grafik perbandingan performa.
* **Perbandingan Kritis dengan Artikel Asli:** Memaparkan analisis perbandingan performa secara komparatif dengan hasil asli dari jurnal acuan utama.
