# Perbandingan CNN dan SVM untuk Klasifikasi Penyakit Daun Padi

Proyek Akhir Mata Kuliah **Visi Komputer**  
Program Studi Kecerdasan Buatan, Sekolah Sains Data, Matematika dan Informatika (SSDMI)  
**IPB University — 2026/2027**

---

## Anggota Kelompok 12 (Paralel 2)

| No | Nama | NIM | Kontribusi |
| :-: | :--- | :---: | :--- |
| 1 | Siti Fayza Kamila | M0405241005 | EDA dan preprocessing data |
| 2 | Fathiyya Fitriani Refananda | M0405241013 | Implementasi ekstraksi fitur HSV dan GLCM serta SVM (E1) |
| 3 | Siti Khodijah Nailah | M0405241015 | Implementasi CNN dasar (E2) |
| 4 | Shabrina Kireina Jasmine | M0405241035 | Implementasi CNN dengan augmentasi geometris (E3) |
| 5 | Gizelle Keisha Gumilar | M0405241037 | Evaluasi dan visualisasi hasil eksperimen |

---

## Deskripsi Proyek

Proyek ini membandingkan performa metode pembelajaran mesin klasik (**Support Vector Machine / SVM** dengan fitur manual warna HSV dan tekstur GLCM) dan metode *deep learning* (**Convolutional Neural Network / CNN**, tanpa dan dengan augmentasi geometris ringan) untuk mengklasifikasikan tiga penyakit daun padi pada dataset berukuran terbatas:

1. *Bacterial leaf blight* (hawar daun bakteri)
2. *Brown spot* (bercak cokelat)
3. *Leaf smut* (gosong daun)

Seluruh skenario dievaluasi menggunakan skema **Stratified 5-Fold Cross-Validation** (`random_state = 42`) dengan pembagian data identik (96 citra latih dan 24 citra uji per *fold*).

---

## Dataset

* **Nama:** Rice Leaf Diseases (UCI Machine Learning Repository, ID 486)
* **Penulis:** Shah, J., Prajapati, H., & Dabhi, V. (2017)
* **DOI:** `10.24432/C5R013`
* **Tautan Resmi:** https://archive.ics.uci.edu/dataset/486/rice+leaf+diseases
* **Tautan Unduh Langsung (.zip):** https://archive.ics.uci.edu/static/public/486/rice+leaf+diseases.zip
* **MD5 Zip:** `116f880a8396156b907f02d5adf3be03`
* **Jumlah Data:** 120 citra RGB format JPEG (40 citra per kelas, seimbang)
* **Akses Data:** Dataset diunduh dan diekstrak secara otomatis pada sel pertama notebook dari repositori resmi UCI (detail lengkap lihat [`data/README.md`](data/README.md)).

---

## Skenario Eksperimen

Seluruh citra diseragamkan ke dimensi **96 × 288 piksel** dengan mempertahankan rasio aspek asli dan mengisi ruang kosong menggunakan *padding* putih.

* **E1 – SVM (HSV + GLCM):** Pemisahan objek daun menggunakan *mask* daun, ekstraksi 44 fitur (32 fitur histogram HSV: 16 *Hue*, 8 *Saturation*, 8 *Value*; serta 12 fitur GLCM: *grayscale* 32 level, jarak 1–3 piksel, 4 sudut 0°/45°/90°/135° dirata-rata, 4 properti: *contrast, homogeneity, energy, correlation*), normalisasi `StandardScaler`, dan klasifikasi SVM kernel RBF dengan *GridSearchCV* (`C` ∈ `{0.1, 1, 10, 100}`).
* **E2 – CNN Dasar:** Masukan citra RGB ternormalisasi `[0, 1]`, 3 blok konvolusi (16, 32, 64 filter + ReLU + MaxPooling), Global Average Pooling, Dropout 0,5, dan Dense Softmax (3 kelas). Dilatih menggunakan *optimizer* Adam (`learning_rate = 0.001`), *batch size* 16, validasi internal 20%, maksimal 100 *epoch*, dan *Early Stopping* (`patience = 10`).
* **E3 – CNN Dasar + Augmentasi Geometris:** Arsitektur dan parameter identik dengan E2 dengan penambahan augmentasi geometris ringan (*horizontal/vertical flip*, rotasi ±15°, *zoom* 10%, translasi 10%) khusus pada data latih.

---

## Ringkasan Hasil Evaluasi (Stratified 5-Fold CV)

| Skenario | Accuracy | Macro-F1 | Waktu Latih (s) | Inferensi (ms/citra) | Inferensi + Ekstraksi (ms/citra) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E1 – SVM (HSV+GLCM)** | **0,792 ± 0,164** | **0,785 ± 0,163** | **0,073 ± 0,003** | **0,033 ± 0,001** | 3,722 ± 0,001 |
| **E2 – CNN Dasar** | 0,742 ± 0,068 | 0,740 ± 0,069 | 20,813 ± 3,665 | 0,372 ± 0,009 | **0,372 ± 0,009** |
| **E3 – CNN + Augmentasi** | 0,700 ± 0,104 | 0,699 ± 0,100 | 16,772 ± 4,493 | 0,458 ± 0,013 | 0,458 ± 0,013 |

### Performa F1-Score per Kelas (Gabungan 5 Fold)

| Kelas Penyakit | E1 (SVM) | E2 (CNN Dasar) | E3 (CNN + Augmentasi) | Rerata |
| :--- | :---: | :---: | :---: | :---: |
| *Bacterial leaf blight* | 0,821 | 0,727 | 0,650 | 0,733 |
| *Brown spot* | 0,723 | 0,658 | 0,684 | 0,688 |
| *Leaf smut* | 0,835 | 0,833 | 0,762 | 0,810 |

**Temuan Utama:**
* **E1 (SVM)** mencapai rerata *accuracy* (`0,792`) dan *macro-F1* (`0,785`) tertinggi serta pelatihan tercepat (`~0,073 s/fold` di CPU), sehingga paling sesuai pada keterbatasan data dan komputasi, meski variansi antar-*fold* paling tinggi (`±0,164`).
* **E2 (CNN dasar)** menunjukkan kestabilan antar-*fold* lebih baik (`±0,068`), sedangkan **E3 (CNN + augmentasi)** menurunkan rerata performa pada data terbatas (`0,700 ± 0,104`).
* Kelas ***Brown spot*** merupakan kelas yang paling sulit dikenali secara keseluruhan (rerata F1 `0,688`), sedangkan ***Leaf smut*** paling mudah dikenali (rerata F1 `0,810`).

---

## Struktur Repositori

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── Kel_12_Viskom_proyek_1_Eksperimen.ipynb
└── data/
    └── README.md
```

---

## Lingkungan Eksekusi & Reproduksibilitas

Eksperimen pada notebook dijalankan di **Google Colaboratory** dengan spesifikasi berikut:
* **Python:** `3.13.18`
* **NumPy:** `2.4.6` | **pandas:** `2.2.3` | **OpenCV:** `4.14.0`
* **scikit-learn:** `1.6.1` | **scikit-image:** `0.25.2` | **TensorFlow:** `2.21.0`
* **Akselerator:** GPU (untuk E2 & E3) dan CPU (untuk E1)
* **Random Seed:** `42`

---

## Cara Menjalankan Kode

### Opsi 1: Google Colaboratory (Direkomendasikan)
1. Buka file `Kel_12_Viskom_proyek_1_Eksperimen.ipynb` di Google Colab (atau melalui tautan Colab di bawah).
2. Aktifkan GPU melalui **Runtime → Change runtime type → T4 GPU**.
3. Jalankan seluruh sel secara berurutan (**Runtime → Run all**). Sel pertama akan mengunduh dan mengekstrak dataset UCI secara otomatis ke `/content/rice_leaf_diseases`.

### Opsi 2: Lokal (Python / VS Code / Jupyter)
1. Clone repositori:
```bash
git clone https://github.com/sitifayzakamila-ai/pa-ml-kel12-P2-proyek1-RicelLeafDiseases.git
cd pa-ml-kel12-P2-proyek1-RicelLeafDiseases
```
2. Install dependensi:
```bash
pip install -r requirements.txt
```
3. Pada sel pertama notebook, ubah `zip_path` dan `extract_path` dari `/content/...` ke direktori lokal (misalnya `data/rice_leaf_diseases.zip` dan `data/rice_leaf_diseases`), lalu jalankan seluruh sel secara berurutan.

---

## Tautan Penting Proyek

* **Google Colab Notebook:** [Notebook_Kel12_P2_Topik1](https://colab.research.google.com/drive/1A2miT1bZgcKY68ON41PPouaXxT1LuQW3?usp=sharing)
* **Laporan Akhir:** [CV Laporan Akhir Kelompok 12](https://drive.google.com/file/d/1N1NS62CbtJR3GizBKq3fx8Sd0vEOpfc7/view?usp=sharing)
- **Slide Presentasi:** [Slide Presentasi Kelompok 12](https://drive.google.com/file/d/157PYQD5xujl8Qic7qrV-MgQmINy7AK0w/view?usp=sharing)
- **Video Presentasi (10 Menit):** [Video Presentasi Kelompok 12](https://drive.google.com/file/d/1i3Z4UqoWwPzFW7GJxzsBcYiP_1N32mi_/view?usp=drivesdk)
