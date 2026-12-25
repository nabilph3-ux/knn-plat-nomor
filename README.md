# Sistem Pengenalan Plat Nomor dan Wilayah Registrasi Kendaraan Berbasis KNN pada Gerbang Akses Area

Pencatatan kendaraan di gerbang akses area yang masih manual lambat, rawan salah baca, dan tidak mencatat asal wilayah kendaraan. Proyek ini membangun sistem berbasis KNN yang membaca plat nomor dari citra kamera dan mengenali wilayah registrasinya.

**Mata kuliah / materi:** Pembelajaran Mesin untuk Pengenalan (K-Nearest Neighbors)  
**Status:** Selesai — Iterasi 4 segmentasi, evaluasi akhir, dan demo interaktif siap digunakan

## Anggota Kelompok

| No | Nama | NIM | Peran |
|---|---|---|---|
| 1 | Nabil Putra Hidayah | 101032400054 | (isi peran, misalnya: dataset dan pelatihan KNN) |
| 2 | Yudha Bagus Pratama | 101032400196 | (isi peran) |
| 3 | Azfa Hilmy Abiyan | 101032430012 | (isi peran) |

**Kelompok:** (isi nomor atau nama kelompok)

---

## Latar Belakang

Gerbang akses area, seperti kampus, perumahan, perkantoran, dan area parkir, dilalui banyak kendaraan setiap hari, dan pencatatannya umumnya masih dilakukan manual oleh petugas keamanan. Cara ini lambat, rawan salah baca karakter plat, dan menyulitkan penelusuran data kendaraan. Informasi asal wilayah kendaraan juga tidak tercatat, padahal berguna untuk membedakan kendaraan terdaftar dari kendaraan tamu.

## Tujuan

1. Mengenali karakter pada plat nomor kendaraan dari citra menggunakan KNN.
2. Menentukan wilayah registrasi kendaraan dari kode huruf di awal plat.
3. Mengukur akurasi pengenalan karakter dan wilayah.

## Alur Sistem

1. Citra kendaraan diambil, area plat dipotong (pada demo mendukung *auto-zoom* multi-kandidat).
2. Citra plat diproses: grayscale, peningkatan kontras (CLAHE), thresholding (Otsu & Adaptif).
3. Plat disegmentasi menjadi karakter terpisah menggunakan kontur OpenCV (`RETR_LIST`), pemisahan karakter menyatu (*vertical projection profile*), dan penyaringan baris dominan.
4. Fitur HOG diekstraksi dari tiap karakter, lalu diklasifikasikan oleh KNN (huruf A-Z dan angka 0-9).
5. Hasil disusun menjadi teks plat dengan aturan format plat Indonesia (1-2 huruf, 1-4 angka, 0-3 huruf).
6. Kode wilayah dipisahkan dan dicocokkan dengan tabel kode wilayah (61 kode).

## Hasil Evaluasi

### 1. Pelatihan Model KNN + HOG

| Tahap | Hasil |
|---|---|
| Akurasi baca karakter, fitur piksel mentah (baseline) | 73,5% |
| Akurasi baca karakter, piksel + regang kontras | 81,5% |
| Akurasi baca karakter, HOG + KNN (k=5, bobot jarak), data uji terpisah | **91,9%** |

*Catatan: baris pertama dan kedua diukur pada pembagian acak awal. Angka 91,9% diukur pada folder `test` yang tidak dipakai saat pelatihan.*

### 2. Perbaikan Segmentasi & Evaluasi Akhir (`n = 193` plat uji)

| Metrik | Iterasi 3 | Iterasi 4 | Perubahan |
|---| :---: | :---: | :---: |
| Plat dengan jumlah karakter terpotong tepat | 41,6% | **52,8%** (102/193) | +11,2 poin |
| Plat persis benar (tanpa aturan format) | — | **35,2%** (68/193) | — |
| Plat persis benar (dengan aturan format) | 31,0% | **38,9%** (75/193) | +7,9 poin |
| Akurasi baca karakter saat segmentasi pas (`n = 759` kar.) | — | **93,41%** | — |

*(Progres jumlah karakter tepat dari Iterasi 1 → 4: **11,7% → 27,4% → 41,6% → 52,8%**)*

### 3. Deteksi Kode Wilayah

| Metrik | Hasil |
|---|---|
| Kode wilayah berhasil terbaca | **148/193 (76,7%)** |
| Kode wilayah tepat, dari semua plat uji | **121/193 (62,7%)** |
| Kode wilayah tepat, dari plat yang berhasil terbaca | **121/148 (81,8%)** |

Pasangan karakter yang paling sering tertukar pada plat uji segmentasi pas adalah `8 → 0` (3×), `M → N` (2×), dan `9 → 8` (2×).

## Grafik & Artefak Evaluasi

Semua grafik hasil evaluasi tersimpan di folder `hasil/`:
- `hasil/01_progres_segmentasi.png` — Perbandingan segmentasi Iterasi 3 vs Iterasi 4
- `hasil/02_confusion_matrix.png` — *Confusion matrix* 36 kelas (karakter dari plat uji segmentasi pas)
- `hasil/03_top10_salah_baca.png` — Top-10 pasangan karakter salah baca
- `hasil/04_akurasi_wilayah.png` — Top-12 kode wilayah: total plat asli vs tepat terbaca
- `hasil/evaluasi_iterasi4.csv` — Rekap hasil evaluasi per plat

## Struktur Folder

```text
.
├── README.md
├── demo_auto_zoom.py         # skrip demo interaktif (upload foto via Choose Files)
├── data/
│   └── kode_wilayah.csv      # tabel kode plat -> wilayah (61 kode, 22 di Jawa)
├── hasil/
│   ├── 01_progres_segmentasi.png
│   ├── 02_confusion_matrix.png
│   ├── 03_top10_salah_baca.png
│   ├── 04_akurasi_wilayah.png
│   └── evaluasi_iterasi4.csv
└── notebooks/
    └── knn_plat_nomor.ipynb  # seluruh alur: dataset, pelatihan, segmentasi, wilayah, evaluasi
