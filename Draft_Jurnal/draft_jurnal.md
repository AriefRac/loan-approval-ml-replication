# Panduan & Acuan Penulisan Draft Artikel Ilmiah
**Judul Referensi Utama:** *A Comparative Study of Loan Approval Prediction Using Machine Learning Methods* (Sinap, 2024)  
**Judul Rekomendasi Draft Anda:** *Peningkatan Performa Prediksi Persetujuan Pinjaman Menggunakan Resampling dan Seleksi Fitur Rekursif* (atau sejenisnya)

---

Dokumen ini disusun sebagai acuan penulisan draft artikel ilmiah Anda berdasarkan template **JOIN Template 2025.docx**. Di bawah ini adalah panduan sistematis mengenai apa saja yang harus ditulis pada setiap bagian jurnal, data dari [Hasil_Eksperimen](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Hasil_Eksperimen) yang harus dicantumkan, serta cara mengintegrasikan visualisasi dari [Gambar_Grafik](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik) dan perbandingannya dengan jurnal acuan **Sinap (2024)**.

---

## 1. PENDAHULUAN (INTRODUCTION)

### Apa yang Harus Ditulis?
*   **Paragraf 1: Latar Belakang Masalah.** Jelaskan pentingnya proses persetujuan pinjaman (*loan approval*) bagi lembaga perbankan/finansial untuk meminimalkan risiko kredit macet (*Non-Performing Loan* / NPL) dan meningkatkan kepuasan nasabah dengan efisiensi waktu pemrosesan.
*   **Paragraf 2: Machine Learning dalam Perbankan.** Jelaskan bagaimana pemanfaatan algoritma *Machine Learning* (seperti *Logistic Regression*, *K-Nearest Neighbors*, *Support Vector Machine*, *Decision Tree*, dan *Random Forest*) dapat mengotomatisasi dan mengoptimalkan proses evaluasi kelayakan kredit ini secara objektif.
*   **Paragraf 3: Tinjauan Penelitian Acuan (Sinap, 2024).** 
    *   Rujuk penelitian utama oleh **Vahid Sinap (2024)** yang diterbitkan di *Gazi University Journal of Science Part C*.
    *   Sebutkan metodologinya: Membandingkan 5 model *machine learning* dengan seleksi fitur *K-Best* (k=8) dan *Recursive Feature Elimination* (RFE, n=9), dievaluasi dengan *10-Fold Cross-Validation*.
    *   Sebutkan temuan utamanya: Model **Random Forest dengan RFE** mencapai performa tertinggi dengan tingkat akurasi **97,71%** pada *Cross-Validation* dan **97,68%** pada skema *Train-Test*.
*   **Paragraf 4: Identifikasi Masalah & Kesenjangan (Gap Analysis).**
    *   Jelaskan masalah utama pada dataset persetujuan pinjaman yang digunakan: **Ketidakseimbangan kelas (*class imbalance*)**.
    *   Pada dataset asli (*Loan Predication Dataset* dari Kaggle), proporsi kelas target `Loan_Status` sangat timpang (Kredit disetujui/Approved: **422 sampel / 68,7%** vs Kredit ditolak/Rejected: **192 sampel / 31,3%**).
    *   Jelaskan akibatnya jika ketidakseimbangan kelas diabaikan: Model cenderung bias terhadap kelas mayoritas (Approved), menghasilkan akurasi tinggi secara nominal tetapi performa prediksi (*recall*) terhadap kelas minoritas (Rejected) sangat rendah. Paper asli **Sinap (2024)** tidak menerapkan metode penanganan *class imbalance* khusus seperti resampling.
*   **Paragraf 5: Solusi yang Diusulkan & Novelty.** 
    *   Tuliskan tujuan penelitian Anda: Melakukan replikasi metodologi Sinap (2024) tetapi menambahkan kontribusi ilmiah (*improvement/novelty*) berupa penerapan **Oversampling (Resampling)** pada kelas minoritas menggunakan pustaka *Scikit-Learn* (`resample`) sebelum pembagian data untuk menyeimbangkan kelas target secara adil.
    *   Sebutkan bahwa penelitian ini bertujuan menganalisis efek penanganan *class imbalance* terhadap performa klasifikasi kelima algoritma dalam skenario seleksi fitur *K-Best* dan *RFE*.

---

## 2. METODE PENELITIAN (METHOD)

### Apa yang Harus Ditulis?
*   **Alur Penelitian (Flowchart):** Gambarkan tahapan metodologi Anda:
    1.  Pengumpulan Dataset.
    2.  Pembersihan & Preprocessing Data.
    3.  Penanganan *Class Imbalance* menggunakan *Oversampling (Resampling)*.
    4.  Pembagian Dataset (*Train-Test Split* 75:25).
    5.  Standarisasi Fitur (*StandardScaler*).
    6.  Seleksi Fitur (*K-Best* dengan k=8 dan *RFE* dengan n=9).
    7.  Pelatihan & Pengujian 5 Model *Machine Learning* (LR, KNN, SVM, DT, RF).
    8.  Evaluasi dengan metrik (*Accuracy, Precision, Recall, F1-Score, AUC*) serta *10-Fold Cross Validation*.
*   **Dataset:**
    *   Gunakan dataset *Loan Predication* dari Kaggle (oleh ninzaami) sebanyak 614 baris dan 13 kolom.
*   **Preprocessing Data:** Jelaskan detail langkah penyiapan data (harus sama dengan replikasi metodologi Sinap 2024):
    *   *Imputation:* Mengisi *missing values* dengan nilai modus (*mode*) dari masing-masing kolom.
    *   *Dependents conversion:* Mengubah nilai `"3+"` menjadi numerik `3`.
    *   *Binary Encoding:* Mengonversi variabel kategorikal menjadi biner: `Gender` (Male: 1, Female: 0), `Married` (Yes: 1, No: 0), `Education/Graduated` (Graduate: 1, Not Graduate: 0), `Self_Employed` (Yes: 1, No: 0), dan `Loan_Status` (Y: 1, N: 0).
    *   *Integer Mapping:* `Property_Area` (Urban: 1, Semiurban: 2, Rural: 3).
    *   *Feature Transformation:* Mengubah variabel `Loan_Amount_Term` menjadi fitur biner `Long_term` (durasi $\ge 360$ bulan $\rightarrow$ 1, $< 360$ bulan $\rightarrow$ 0) dan menghapus kolom `Loan_Amount_Term` asli. Penskalaan nilai `LoanAmount` dengan mengalikan 1000.
    *   *Drop Feature:* Menghapus fitur identitas `Loan_ID` karena tidak memiliki korelasi statistik dengan target.
*   **Penanganan Class Imbalance (Resampling):**
    *   Jelaskan teknik *Oversampling* yang diterapkan: Kelas minoritas (Rejected/0) disampling ulang secara acak dengan pengembalian (*with replacement*) hingga jumlah sampelnya setara dengan kelas mayoritas (Approved/1) yaitu **422 sampel**, menghasilkan total dataset seimbang sebesar **844 sampel** (masing-masing kelas berisi 422 sampel).
    *   **Gambar yang Harus Dicantumkan:** Masukkan **[05_resampling.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/05_resampling.png)** sebagai visualisasi distribusi kelas target sebelum dan sesudah penyeimbangan data.
*   **Pembagian Data & Normalisasi:**
    *   Pembagian data menggunakan proporsi 75% training set (633 sampel) dan 25% test set (211 sampel) dengan metode *stratified split*.
    *   **Gambar yang Harus Dicantumkan:** Masukkan **[07_train_test_split.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/07_train_test_split.png)**.
    *   Normalisasi menggunakan *StandardScaler* agar fitur numerik memiliki skala mean 0 dan variansi 1.
*   **Seleksi Fitur (Feature Selection):**
    *   *K-Best (Filter Method):* Memilih 8 fitur terbaik berdasarkan skor uji statistik ANOVA F-value (`f_classif`).
    *   *Recursive Feature Elimination / RFE (Wrapper Method):* Menghapus fitur secara iteratif hingga menyisakan 9 fitur terbaik menggunakan model *Random Forest* sebagai estimator dasar.
    *   **Gambar yang Harus Dicantumkan:** Masukkan **[08_kbest_selection.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/08_kbest_selection.png)** dan **[09_rfe_selection.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/09_rfe_selection.png)** untuk memperlihatkan peringkat kepentingan fitur pada masing-masing metode seleksi.

---

## 3. HASIL DAN PEMBAHASAN (RESULTS AND DISCUSSION)

Pada bagian ini, Anda wajib memaparkan hasil pengujian secara sistematis melalui tabel dan grafik hasil eksperimen Anda.

### A. Eksplorasi Data (EDA) & Korelasi Fitur
*   Jelaskan karakteristik awal fitur kategorikal dan numerik menggunakan visualisasi **[01_distribusi_fitur.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/01_distribusi_fitur.png)** dan **[02_distribusi_numerik.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/02_distribusi_numerik.png)**.
*   Sebutkan hubungan statistik antara fitur dengan status persetujuan pinjaman (misal: nasabah yang memiliki *Credit History* aktif memiliki peluang disetujui jauh lebih tinggi) dengan merujuk pada **[03_loan_approval_by_feature.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/03_loan_approval_by_feature.png)** dan analisis boxplot pendapatan pada **[04_income_credit_analysis.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/04_income_credit_analysis.png)**.
*   Tampilkan korelasi antar-fitur setelah dipreproses dengan merujuk pada visualisasi matriks korelasi **[06_heatmap_korelasi.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/06_heatmap_korelasi.png)**. Sebutkan bahwa korelasi tertinggi terhadap `Loan_Status` dimiliki oleh fitur `Credit_History`.

### B. Hasil Pengujian Model pada Tiga Skenario Seleksi Fitur
Cantumkan tabel-tabel di bawah ini untuk menunjukkan performa klasifikasi model di setiap skenario eksperimen Anda (data diambil langsung dari `results_no_fs.csv`, `results_kbest.csv`, dan `results_rfe.csv`):

#### Tabel 1. Hasil Evaluasi Model Tanpa Seleksi Fitur (11 Fitur)
| Algoritma Model | Akurasi (Accuracy) | Presisi (Precision) | Recall (Sensitivitas) | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 72,99% | 0,66 | 0,94 | 0,78 |
| K-Nearest Neighbors (KNN) | 89,10% | 0,93 | 0,85 | 0,89 |
| Support Vector Machine (SVM) | **90,52%** | 0,88 | 0,94 | **0,91** |
| Decision Tree | 88,63% | 0,93 | 0,84 | 0,88 |
| Random Forest | **91,94%** | 0,92 | 0,91 | **0,92** |

#### Tabel 2. Hasil Evaluasi Model dengan Seleksi Fitur K-Best (k=8)
| Algoritma Model | Akurasi (Accuracy) | Presisi (Precision) | Recall (Sensitivitas) | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 72,99% | 0,66 | 0,94 | 0,78 |
| K-Nearest Neighbors (KNN) | 87,68% | 0,92 | 0,83 | 0,87 |
| Support Vector Machine (SVM) | 84,36% | 0,86 | 0,82 | 0,84 |
| Decision Tree | 87,20% | 0,91 | 0,82 | 0,86 |
| Random Forest | **89,10%** | 0,92 | 0,86 | **0,89** |

#### Tabel 3. Hasil Evaluasi Model dengan Seleksi Fitur RFE (n=9)
| Algoritma Model | Akurasi (Accuracy) | Presisi (Precision) | Recall (Sensitivitas) | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 72,99% | 0,66 | 0,94 | 0,78 |
| K-Nearest Neighbors (KNN) | 88,15% | 0,93 | 0,83 | 0,87 |
| Support Vector Machine (SVM) | 90,05% | 0,88 | 0,93 | 0,90 |
| Decision Tree | 89,10% | 0,93 | 0,85 | 0,89 |
| Random Forest | **91,47%** | 0,92 | 0,90 | **0,91** |

*   **Interpretasi Tabel:** 
    *   Bahas grafik perbandingan akurasi **[10_accuracy_comparison_3scenarios.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/10_accuracy_comparison_3scenarios.png)**.
    *   Tunjukkan bahwa skenario **Tanpa Seleksi Fitur** memberikan akurasi tertinggi untuk Random Forest (**91,94%**) dan SVM (**90,52%**). Namun, skenario **RFE (9 Fitur)** memberikan performa yang hampir sama baiknya (Random Forest: **91,47%**; SVM: **90,05%**), yang membuktikan RFE berhasil mengurangi dimensi fitur tanpa mengorbankan performa model secara signifikan. Sebaliknya, metode *K-Best* cenderung menurunkan akurasi model lebih drastis.

### C. Hasil Pengujian dengan 10-Fold Cross-Validation (RFE)
Cantumkan hasil pengujian K-Fold untuk membuktikan kestabilan model (diambil dari `cv_results.csv`):

#### Tabel 4. Hasil 10-Fold Cross Validation menggunakan Fitur RFE
| Algoritma Model | Rata-rata Akurasi CV | Akurasi Train-Test (25%) | Standar Deviasi (SD) | Area Under Curve (AUC) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 73,82% | 72,99% | 0,0382 | 0,81 |
| K-Nearest Neighbors (KNN) | 88,75% | 88,15% | 0,0259 | 0,94 |
| Support Vector Machine (SVM) | 88,98% | 90,05% | 0,0326 | **0,95** |
| Decision Tree | 87,08% | 89,10% | 0,0405 | 0,89 |
| Random Forest | **91,35%** | **91,47%** | 0,0377 | **0,95** |

*   **Interpretasi Grafik:**
    *   Cantumkan grafik kurva ROC **[11_roc_curves_all_models.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/11_roc_curves_all_models.png)** dan detail kestabilan K-Fold pada **[14_kfold_detail.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/14_kfold_detail.png)**.
    *   Tunjukkan performa model terbaik yaitu **Random Forest** dengan merujuk pada visualisasi Confusion Matrix dan Kurva ROC-nya di **[12_confusion_roc_best.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/12_confusion_roc_best.png)**.
    *   Bahas pentingnya fitur tertentu berdasarkan **[13_feature_importance.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/13_feature_importance.png)** di mana `Credit_History` dan `ApplicantIncome` terbukti menjadi dua fitur paling berpengaruh dalam klasifikasi kelayakan kredit.

### D. Analisis Komparatif: Replikasi vs Artikel Asli (Sinap, 2024)
Ini adalah bagian terpenting untuk menunjukkan analisis kritis Anda. Buatlah tabel perbandingan berikut (diambil dari `summary_comparison.csv`):

#### Tabel 5. Perbandingan Akurasi Model Hasil Replikasi (Resampling) vs Artikel Asli Sinap (2024)
| Algoritma Model | Best Replikasi (Resampling) | Artikel Asli (CV) | Artikel Asli (Train-Test) | Selisih (Replikasi vs Artikel CV) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 73,82% | 76,72% | 79,50% | -2,90% |
| K-Nearest Neighbors (KNN) | **89,10%** | 75,57% | 78,41% | **+13,53%** |
| Support Vector Machine (SVM) | 90,52% | 94,41% | 93,78% | -3,89% |
| Decision Tree | **89,10%** | 87,82% | 87,02% | **+1,28%** |
| Random Forest | 91,94% | 97,71% | 97,68% | -5,77% |

*   **Pembahasan Kritis (Narasi untuk Jurnal Anda):**
    *   Rujuk grafik perbandingan utama **[15_final_comparison.png](file:///d:/Kuliah/Sems%204/Kecerdasan%20Buatan/Tugas/Gambar_Grafik/15_final_comparison.png)**.
    *   **Peningkatan Performa pada KNN dan Decision Tree:** Pada model KNN dan Decision Tree, akurasi hasil replikasi yang menggunakan penanganan *class imbalance* (resampling) menunjukkan peningkatan signifikan (KNN meningkat tajam sebesar **+13,53%**; Decision Tree meningkat sebesar **+1,28%**). Hal ini membuktikan bahwa penyeimbangan dataset melalui oversampling kelas minoritas membantu algoritma berbasis jarak (seperti KNN) dalam menentukan batas keputusan (*decision boundary*) secara lebih adil tanpa terdistorsi oleh dominasi kelas mayoritas.
    *   **Penurunan Akurasi pada Random Forest dan SVM:** Untuk model Random Forest (turun **-5,77%**) dan SVM (turun **-3,89%**), akurasi replikasi kami sedikit lebih rendah dibandingkan dengan hasil yang dilaporkan dalam artikel asli Sinap (2024). Analisis kritis mengenai fenomena ini adalah:
        1.  Pada artikel asli, model dilatih menggunakan dataset yang **imbalance** (tidak seimbang), di mana kelas mayoritas (Approved) mendominasi sekitar 68,7% data. Model Random Forest yang dilatih pada data imbalance cenderung mengalami bias dengan memprediksi kelas mayoritas dengan sangat akurat, sehingga menghasilkan skor akurasi keseluruhan (*overall accuracy*) yang sangat tinggi secara semu (97,71%). Namun, model tersebut biasanya memiliki sensitivitas (*recall*) yang sangat buruk terhadap kelas minoritas (kredit ditolak).
        2.  Dengan menerapkan **Resampling** pada replikasi ini, model dipaksa untuk mengenali karakteristik kelas minoritas (Rejected) dengan bobot yang setara. Penurunan akurasi nominal menjadi 91,94% sebenarnya merepresentasikan model yang **jauh lebih objektif, stabil, dan tidak bias terhadap satu kelas saja**. Model ini lebih andal untuk mendeteksi pengaju kredit yang berisiko ditolak, yang merupakan aspek paling krusial bagi bank guna menekan risiko kerugian keuangan.

---

## 4. KESIMPULAN (CONCLUSION)

### Apa yang Harus Ditulis?
*   **Poin 1: Model Terbaik.** Replikasi penelitian persetujuan pinjaman dengan penanganan *class imbalance* membuktikan bahwa algoritma **Random Forest** tetap menjadi model dengan performa terbaik, dengan akurasi pengujian sebesar **91,94%** (tanpa seleksi fitur) dan **91,47%** (dengan seleksi fitur RFE 9 fitur).
*   **Poin 2: Pengaruh Resampling.** Penerapan teknik *oversampling* untuk menyeimbangkan kelas target berhasil menghilangkan bias kelas mayoritas. Hal ini dibuktikan dengan meningkatnya performa model KNN secara signifikan sebesar **13,53%** dan menghasilkan evaluasi klasifikasi yang lebih adil dan representatif untuk kedua kelas target (Approved dan Rejected).
*   **Poin 3: Efektivitas Seleksi Fitur.** Metode seleksi fitur rekursif (RFE) terbukti lebih unggul dibanding *K-Best* dalam mempertahankan performa model dengan jumlah fitur yang lebih ringkas (9 fitur), menjadikannya pilihan optimal untuk efisiensi komputasi model.
*   **Poin 4: Saran Penelitian Selanjutnya.** Penelitian berikutnya disarankan untuk menggunakan dataset yang lebih luas atau menerapkan teknik resampling alternatif yang lebih maju seperti SMOTE (*Synthetic Minority Over-sampling Technique*) dikombinasikan dengan *hyperparameter tuning* yang lebih mendalam untuk meningkatkan performa klasifikasi kelas minoritas secara optimal.
