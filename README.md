# Sistem Pengenalan Plat Nomor dan Wilayah Registrasi Kendaraan Berbasis KNN pada Gerbang Akses Area

Pencatatan kendaraan di gerbang akses area yang masih manual lambat, rawan salah baca, dan tidak mencatat asal wilayah kendaraan. Proyek ini membangun sistem berbasis KNN yang membaca plat nomor dari citra kamera dan mengenali wilayah registrasinya.

**Mata kuliah / materi:** Pembelajaran Mesin untuk Pengenalan (K-Nearest Neighbors)
**Status:** Prototipe berjalan, perbaikan segmentasi masih berlangsung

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

1. Citra kendaraan diambil, area plat dipotong.
2. Citra plat diproses: grayscale, peningkatan kontras (CLAHE), thresholding.
3. Plat disegmentasi menjadi karakter terpisah menggunakan kontur OpenCV.
4. Fitur HOG diekstraksi dari tiap karakter, lalu diklasifikasikan oleh KNN (huruf A-Z dan angka 0-9).
5. Hasil disusun menjadi teks plat dengan aturan format plat Indonesia (1-2 huruf, 1-4 angka, 0-3 huruf).
6. Kode wilayah dipisahkan dan dicocokkan dengan tabel kode wilayah.

## Hasil Sementara

| Tahap | Hasil |
|---|---|
| Akurasi baca karakter, fitur piksel mentah (baseline) | 73,5% |
| Akurasi baca karakter, piksel + regang kontras | 81,5% |
| Akurasi baca karakter, HOG + KNN (k=5, bobot jarak), data uji terpisah | 91,9% |
| Akurasi baca karakter saat segmentasi tepat | 94,4% |
| Plat dengan jumlah karakter terpotong tepat (3 iterasi segmentasi) | 11,7% → 27,4% → 41,6% |
| Kode wilayah benar, dari semua plat uji (197 plat) | 57,9% |
| Kode wilayah benar, dari plat yang berhasil dibaca (150 plat) | 76,0% |

Catatan: baris pertama sampai ketiga diukur pada pembagian acak awal. Angka 91,9% diukur pada folder `test` yang tidak dipakai saat pelatihan.

## Struktur Folder

```
.
├── README.md
├── data/
│   └── kode_wilayah.csv      # tabel kode plat -> wilayah (61 kode, 22 di Jawa)
└── notebooks/
    └── knn_plat_nomor.ipynb  # seluruh alur: dataset, pelatihan, segmentasi, wilayah
```

Dataset gambar tidak disimpan di repo (ukuran besar dan lisensi milik pembuatnya).

## Teknologi

- Python
- OpenCV, NumPy, scikit-learn, scikit-image (HOG), pandas, Matplotlib
- Google Colab dan Google Drive

## Dataset

- Foto plat dan label karakter: [Indonesian License Plate Dataset (Kaggle, juanthomaswijaya)](https://www.kaggle.com/datasets/juanthomaswijaya/indonesian-license-plate-dataset). Berisi dua bagian: foto kendaraan dengan kotak plat dan teks plat, serta potongan plat dengan kotak per karakter (36 kelas). Lisensi tertulis "unknown" di Kaggle.
- Tabel kode wilayah: disusun dari Wikipedia (Vehicle registration plates of Indonesia), Mojok.co, dan detik Jatim. Perlu diverifikasi dengan sumber resmi Samsat/Korlantas.

## Cara Menjalankan

1. Buat token API di Kaggle (Settings, API), simpan di Colab Secrets dengan nama `KAGGLE_API_TOKEN`.
2. Buka `notebooks/knn_plat_nomor.ipynb` di Google Colab.
3. Jalankan sel secara berurutan. Dataset diunduh ke Google Drive.

## Batasan

- Fokus pada plat nomor Indonesia berformat standar.
- Posisi plat pada foto kendaraan diambil dari label dataset, belum dideteksi otomatis.
- Segmentasi klasik (kontur) masih gagal pada plat buram, kontras rendah, atau karakter yang menyatu.
- Huruf dan angka yang mirip (O/0, I/1, B/8, Q/0) sering tertukar.
- Kode wilayah menunjukkan tempat registrasi kendaraan, bukan lokasi kendaraan saat ini.
- Beberapa kode mencakup lebih dari satu kota (misalnya `B` untuk Jabodetabek).

## Rencana Pengerjaan

- [x] Menentukan dataset karakter plat
- [x] Menyusun tabel kode wilayah
- [x] Preprocessing dan segmentasi karakter (iterasi awal)
- [x] Melatih dan menguji KNN
- [x] Modul pencocokan wilayah
- [ ] Perbaikan segmentasi (karakter menyatu, tulisan masa berlaku)
- [ ] Evaluasi akhir dan laporan
