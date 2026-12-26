```

> **Catatan file pendukung di luar repositori (Google Drive):** `knn_hog.joblib` (~38 MB), `karakter.npz` (~10 MB), dan folder `data_mentah/` disimpan di `/content/drive/MyDrive/knn-plat/` agar repositori tetap ringan.

---

## Prasyarat & Instalasi

Proyek ini dijalankan di **Google Colab** menggunakan Google Drive sebagai penyimpanan dataset, model, dan hasil evaluasi. Jika ingin dijalankan secara lokal, pasang dependensi Python berikut:

```bash
pip install opencv-python numpy pandas scikit-learn scikit-image matplotlib joblib
```

---

## Cara Menjalankan

### 1. Menjalankan Notebook Utama (`notebooks/knn_plat_nomor.ipynb`)

1. Unggah folder proyek `knn-plat/` (beserta Dataset 1 dan Dataset 2) ke Google Drive di path `MyDrive/knn-plat/`.
2. Buka `notebooks/knn_plat_nomor.ipynb` di Google Colab.
3. Jalankan seluruh **16 cell** secara berurutan:
   - **Cell 1–2:** Mount Google Drive, impor library, dan konfigurasi direktori kerja.
   - **Cell 3–4:** Pemuatan Dataset 1 & Dataset 2, normalisasi ukuran & grayscale, serta serialisasi ke `karakter.npz`.
   - **Cell 5–7:** Eksperimen fitur (piksel mentah, piksel + kontras, HOG), pelatihan KNN, dan penyimpanan model `knn_hog.joblib`.
   - **Cell 8–11:** Evolusi segmentasi karakter OpenCV (Iterasi 1–4 hingga `ambil_kotak_v4`).
   - **Cell 12–13:** Lookup table `data/kode_wilayah.csv`, koreksi format posisi plat, dan fungsi `cari_wilayah`.
   - **Cell 14–15:** Evaluasi Iterasi 4 (193 plat), ekspor `hasil/evaluasi_iterasi4.csv`, perbaikan indeks array NumPy (`kelas = np.array(knn.classes_)`), serta pembuatan grafik evaluasi di `hasil/`.
   - **Cell 16:** Audit kualitas dan distribusi kelas Dataset 1 & Dataset 2.

### 2. Menjalankan Demo Interaktif (`demo_auto_zoom.py`)

Pastikan `knn_hog.joblib` dan `data/kode_wilayah.csv` sudah tersedia, lalu jalankan perintah berikut di sel Google Colab:

```python
%run demo_auto_zoom.py
```

Setelah dijalankan, unggah satu foto kendaraan/plat nomor melalui tombol **Choose Files**. Skrip ini terdiri dari 6 fungsi modular:

1. `siapkan()` — inisialisasi, memuat model `knn_hog.joblib`, dan membaca referensi wilayah.
2. `fitur()` — ekstraksi fitur HOG dari potongan citra karakter.
3. `kumpulkan_kandidat_zoom()` — pembangkitan beberapa kandidat area *crop* multi-skala adaptif.
4. `ambil_kotak_v4()` & `segmentasi()` — pemisahan kontur karakter dengan filter geometri Iterasi 4.
5. `baca_plat()` — prediksi kelas karakter via KNN serta koreksi aturan format posisi huruf–angka.
6. `cari_wilayah()` — pemetaan kode awalan plat ke nama provinsi melalui `kode_wilayah.csv`.

---

## Arsitektur & Konfigurasi Model

Alur *end-to-end*:

```text
Citra Plat Masuk
  -> Preprocessing (grayscale, normalisasi ukuran, peningkatan kontras)
  -> Segmentasi Karakter OpenCV (Iterasi 4: CLAHE, RETR_LIST, ambil_kotak_v4)
  -> Ekstraksi Fitur HOG
  -> Klasifikasi KNN (36 kelas: 0-9, A-Z)
  -> Koreksi Format Posisi Plat Indonesia
  -> Lookup kode_wilayah.csv (cari_wilayah)
  -> Output: Nomor Plat & Provinsi Asal
```

Parameter utama:

- **HOG (`skimage.feature.hog`):** `orientations=9`, `pixels_per_cell=(5, 5)`, `cells_per_block=(2, 2)`, `block_norm='L2-Hys'`
- **KNN (`sklearn.neighbors.KNeighborsClassifier`):** `n_neighbors=5`, `weights='distance'`

---

## Audit Dataset (Cell 16)

- **Dataset 2 (karakter, 36 kelas: 0–9 dan A–Z):**
  - Split gambar: `train`: 1.530 | `val`: 179 | `test`: 197 (total **1.906 gambar**)
  - Integritas data: `Corrupt: 0 | Tanpa label: 0 | Label kosong: 0 | Baris aneh: 0`
  - 5 karakter terbanyak: `'1'` (1.761), `'B'` (890), `'2'` (760), `'9'` (737), `'8'` (680)
  - 10 karakter tersedikit: `'Q'` (103), `'X'` (104), `'M'` (130), `'V'` (137), `'I'` (140), `'Y'` (141), `'T'` (155), `'O'` (163), `'P'` (163), `'R'` (165)
  - Ketimpangan kelas tajam: `'1'` sekitar **17,1×** lebih banyak dibanding `'Q'`, sehingga `weights='distance'` digunakan agar tetangga paling mirip lebih berpengaruh dibanding suara mayoritas.
- **Dataset 1 (plat utuh & kode wilayah):**
  - Total variasi kode wilayah: **40 kode**
  - Top-15 terbanyak: `B` (540), `L` (377), `N` (209), `G` (121), `W` (90), `H` (84), `F` (68), `S` (49), `AD` (46), `D` (38), `A` (37), `K` (30), `E` (29), `T` (25), `AB` (20)

---

## Ringkasan Hasil Eksperimen & Evaluasi

### Perbandingan Fitur KNN (`hasil/grafik_perbandingan.png`)

| Skenario Fitur & Konfigurasi | Akurasi | Keterangan |
| :--- | :---: | :--- |
| Piksel mentah | 73,5% | Baseline tanpa pra-pemrosesan kontras |
| Piksel + kontras | 81,5% | +8,0 poin persentase dari baseline |
| HOG + `weights='distance'` (acak / validasi) | 93,8% | `k=5`, konfigurasi HOG akhir |
| HOG + `weights='distance'` (data test) | 91,9% | Klasifikasi karakter terpotong pada data uji |

### Evolusi Segmentasi OpenCV (`hasil/01_progres_segmentasi.png`)

| Iterasi | Metode Utama | Plat Terpotong Pas | Perubahan |
| :--- | :--- | :---: | :---: |
| Iterasi 1 | Otsu thresholding | 11,7% | Baseline (acuan 197 plat) |
| Iterasi 2 | CLAHE + filter kontur | 27,4% | +15,7 poin |
| Iterasi 3 | `cv2.RETR_LIST` | 41,6% | +14,2 poin |
| Iterasi 4 | `ambil_kotak_v4` + validasi geometri | **52,85%** (102/193) | ~4,52× dari Iterasi 1 |

### Evaluasi Akhir Iterasi 4 (`hasil/evaluasi_iterasi4.csv`)

> **Transparansi data:** Folder `test` Dataset 2 memuat 197 berkas gambar, sedangkan `evaluasi_iterasi4.csv` mencatat **193 entri plat valid** dari 99 foto uji unik (`test001.jpg`–`test100.jpg`; `test034.jpg` tidak memiliki baris entri).

| Metrik Evaluasi | Nilai | Persentase |
| :--- | :---: | :---: |
| Segmentasi pas (`seg_pas = True`) | 102 / 193 | 52,85% |
| Akurasi karakter pada `seg_pas = True` (raw) | 697 / 759 | 91,83% |
| Akurasi karakter pada `seg_pas = True` (setelah format posisi, `pred_fmt`) | 709 / 759 | **93,41%** |
| Exact match seluruh plat (raw) | 68 / 193 (68/102 `seg_pas`) | 35,23% (66,67% `seg_pas`) |
| Exact match seluruh plat (`pred_fmt`) | 75 / 193 (75/102 `seg_pas`) | 38,86% (73,53% `seg_pas`) |
| Gagal total (`pred_raw` kosong) | 11 / 193 | 5,70% |
| Kode wilayah terbaca (`kode_pred` tidak kosong) | 148 / 193 | 76,68% |
| Kode wilayah tepat benar (dari seluruh 193 plat uji) | 121 / 193 | 62,69% |
| Kode wilayah tepat benar (dari 148 plat terbaca) | 121 / 148 | **81,76%** |

### Analisis Kesalahan Karakter & Wilayah

- **Sebelum koreksi format (`raw`, saat `seg_pas = True`):** `O → 0` (5×), `Q → 0` (4×), `8 → 0` (3×), `M → N` (2×), `9 → 8` (2×).
- **Sesudah koreksi format (`pred_fmt`):** Kesalahan lintas kategori `O → 0` dan `Q → 0` teratasi 100%. Kesalahan tersisa berasal dari kemiripan bentuk sejenis: `8 → 0` (3×), `M → N` (2×), `9 → 8` (2×), `O → D` (1×), `V → A` (1×), `8 → B` (1×), `1 → A` (1×), `8 → 1` (1×), `7 → 8` (1×), dan `B → 7` (1×).
- **Top-12 akurasi kode wilayah (tepat / total):** `B` 40/56 | `L` 15/31 | `N` 13/24 | `G` 9/11 | `W` 6/11 | `T` 5/6 | `AD` 5/6 | `H` 3/6 | `S` 4/5 | `D` 3/5 | `F` 0/5 | `E` 3/4. Seluruh sampel uji kode `F` mengalami gangguan segmentasi di karakter paling depan sehingga terbaca keliru/terpotong.

---

## Keterbatasan & Pengembangan Selanjutnya

**Keterbatasan saat ini:**
- Segmentasi belum pas pada 91/193 plat (47,15%) akibat karakter menyatu, sudut miring ekstrem, plat kotor, baut/bingkai tebal, atau pencahayaan rendah.
- Ketimpangan kelas yang tajam (rasio `'1'` terhadap `'Q'` sebesar 17,1×) dan minimnya sampel di beberapa kode wilayah.
- Belum menerapkan transformasi perspektif (*perspective warp*) otomatis untuk plat miring.

**Rencana pengembangan:**
- Augmentasi data khusus karakter minoritas untuk menyeimbangkan distribusi kelas.
- Penambahan koreksi perspektif otomatis sebelum tahap segmentasi.
- Integrasi detektor plat *deep learning* ringan (mis. YOLO) sebagai tahap lokalisasi awal sebelum segmentasi OpenCV.
- Pemisahan aturan yang lebih spesifik untuk kode wilayah multi-provinsi (contoh: plat `B` yang mencakup DKI Jakarta / Banten / Jawa Barat).

---

## Tim & Pembagian Peran

Program Studi S1 Teknik Komputer, Fakultas Teknik Elektro, Universitas Telkom — Kelas **TK-48-07**  
Mata Kuliah: **Pembelajaran Mesin untuk Pengenalan**

| Nama | NIM | Peran & Bobot | Tanggung Jawab Utama |
| :--- | :---: | :--- | :--- |
| **Nabil Putra Hidayah** | 101032400054 | Project Lead & ML/Demo Engineer (50%) | Arsitektur *end-to-end*, pipeline ML, ekstraksi fitur HOG, optimasi KNN (`k=5`, `weights='distance'`), perbaikan `np.array(knn.classes_)` (Cell 15), skrip `demo_auto_zoom.py`, koordinasi GitHub & evaluasi akhir |
| **Yudha Bagus Pratama** | 101032400196 | Data Engineer & Segmentasi Citra (25%) | Akuisisi & pengelolaan Dataset 1 & 2, audit dataset (Cell 16), preprocessing citra, evolusi segmentasi OpenCV Iterasi 1–4 (`Otsu`, `CLAHE`, `RETR_LIST`, `ambil_kotak_v4`) |
| **Azfa Hilmy Abiyan** | 101032430012 | Modul Wilayah, Evaluasi & Dokumentasi (25%) | Penyusunan `kode_wilayah.csv` & fungsi `cari_wilayah`, visualisasi grafik di `hasil/`, analisis error karakter & wilayah, sitasi/referensi & laporan akhir |

---

## Sumber Dataset & Lisensi

- **Dataset 1 (plat utuh & kode wilayah):(https://www.kaggle.com/datasets/juanthomaswijaya/indonesian-license-plate-dataset)
- **Dataset 2 (karakter plat nomor Indonesia):(https://www.kaggle.com/datasets/juanthomaswijaya/indonesian-license-plate-dataset)`

