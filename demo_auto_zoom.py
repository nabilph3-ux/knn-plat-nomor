import io
import os
import re
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from skimage.feature import hog
from google.colab import drive, files

drive.mount('/content/drive')

BASE = '/content/drive/MyDrive/knn-plat'
MODEL_PATH = os.path.join(BASE, 'knn_hog.joblib')
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model tidak ditemukan di {MODEL_PATH}. Pastikan folder MyDrive/knn-plat sudah ada."
    )

knn = joblib.load(MODEL_PATH)
kelas = knn.classes_
adalah_angka = np.array([k.isdigit() for k in kelas])
W, H = 20, 40

# 61 kode wilayah kendaraan Indonesia
WILAYAH = {
    'A': ('Banten', 'Kab./Kota Serang; Cilegon; Pandeglang; Lebak'),
    'B': ('DKI Jakarta / Banten / Jawa Barat', 'DKI Jakarta; Depok; Tangerang; Tangsel; Bekasi'),
    'F': ('Jawa Barat', 'Kab./Kota Bogor; Cianjur; Kab./Kota Sukabumi'),
    'T': ('Jawa Barat', 'Purwakarta; Karawang; Subang'),
    'E': ('Jawa Barat', 'Kab./Kota Cirebon; Indramayu; Majalengka; Kuningan'),
    'D': ('Jawa Barat', 'Kab./Kota Bandung; Cimahi; Bandung Barat'),
    'Z': ('Jawa Barat', 'Garut; Kab./Kota Tasikmalaya; Sumedang; Ciamis; Pangandaran; Banjar'),
    'R': ('Jawa Tengah', 'Banyumas; Cilacap; Purbalingga; Banjarnegara'),
    'G': ('Jawa Tengah', 'Kab./Kota Pekalongan; Kab./Kota Tegal; Brebes; Batang; Pemalang'),
    'H': ('Jawa Tengah', 'Kab./Kota Semarang; Salatiga; Kendal; Demak'),
    'K': ('Jawa Tengah', 'Pati; Kudus; Jepara; Rembang; Blora; Grobogan'),
    'AA': ('Jawa Tengah', 'Kab./Kota Magelang; Purworejo; Kebumen; Temanggung; Wonosobo'),
    'AD': ('Jawa Tengah', 'Surakarta; Sukoharjo; Boyolali; Sragen; Karanganyar; Wonogiri; Klaten'),
    'AB': ('DI Yogyakarta', 'Seluruh DI Yogyakarta'),
    'AE': ('Jawa Timur', 'Kab./Kota Madiun; Ngawi; Magetan; Ponorogo; Pacitan'),
    'AG': ('Jawa Timur', 'Kab./Kota Kediri; Kab./Kota Blitar; Tulungagung; Nganjuk; Trenggalek'),
    'S': ('Jawa Timur', 'Bojonegoro; Kab./Kota Mojokerto; Tuban; Lamongan; Jombang'),
    'W': ('Jawa Timur', 'Sidoarjo; Gresik'),
    'L': ('Jawa Timur', 'Kota Surabaya'),
    'M': ('Jawa Timur', 'Madura: Bangkalan; Sampang; Pamekasan; Sumenep'),
    'N': ('Jawa Timur', 'Kab./Kota Malang; Probolinggo; Pasuruan; Lumajang; Batu'),
    'P': ('Jawa Timur', 'Bondowoso; Situbondo; Jember; Banyuwangi'),
    'BL': ('Aceh', 'Seluruh Aceh'),
    'BB': ('Sumatera Utara', 'Wilayah barat: Sibolga; Nias; Tapanuli; Padangsidimpuan; dll.'),
    'BK': ('Sumatera Utara', 'Wilayah timur: Medan; Binjai; Deli Serdang; Pematangsiantar; dll.'),
    'BA': ('Sumatera Barat', 'Seluruh Sumatera Barat'),
    'BM': ('Riau', 'Seluruh Riau'),
    'BP': ('Kepulauan Riau', 'Seluruh Kepulauan Riau'),
    'BH': ('Jambi', 'Seluruh Jambi'),
    'BD': ('Bengkulu', 'Seluruh Bengkulu'),
    'BG': ('Sumatera Selatan', 'Seluruh Sumatera Selatan'),
    'BN': ('Kepulauan Bangka Belitung', 'Seluruh Kepulauan Bangka Belitung'),
    'BE': ('Lampung', 'Seluruh Lampung'),
    'KB': ('Kalimantan Barat', 'Seluruh Kalimantan Barat'),
    'KH': ('Kalimantan Tengah', 'Seluruh Kalimantan Tengah'),
    'DA': ('Kalimantan Selatan', 'Seluruh Kalimantan Selatan'),
    'KT': ('Kalimantan Timur', 'Seluruh Kalimantan Timur'),
    'KU': ('Kalimantan Utara', 'Seluruh Kalimantan Utara'),
    'DL': ('Sulawesi Utara', 'Kepulauan: Sangihe; Talaud; Sitaro'),
    'DB': ('Sulawesi Utara', 'Daratan: Manado; Bitung; Tomohon; Minahasa; Bolmong; dll.'),
    'DM': ('Gorontalo', 'Seluruh Gorontalo'),
    'DN': ('Sulawesi Tengah', 'Seluruh Sulawesi Tengah'),
    'DC': ('Sulawesi Barat', 'Seluruh Sulawesi Barat'),
    'DP': ('Sulawesi Selatan', 'Wilayah utara: Parepare; Toraja; Palopo; Luwu; dll.'),
    'DW': ('Sulawesi Selatan', 'Wilayah tengah: Bone; Soppeng; Wajo; Sinjai'),
    'DD': ('Sulawesi Selatan', 'Wilayah selatan: Makassar; Gowa; Maros; Bulukumba; dll.'),
    'DT': ('Sulawesi Tenggara', 'Seluruh Sulawesi Tenggara'),
    'DK': ('Bali', 'Seluruh Bali'),
    'DR': ('Nusa Tenggara Barat', 'Pulau Lombok'),
    'EA': ('Nusa Tenggara Barat', 'Pulau Sumbawa'),
    'ED': ('Nusa Tenggara Timur', 'Pulau Sumba'),
    'EB': ('Nusa Tenggara Timur', 'Pulau Flores; Alor; Lembata'),
    'DH': ('Nusa Tenggara Timur', 'Pulau Timor'),
    'DE': ('Maluku', 'Seluruh Maluku'),
    'DG': ('Maluku Utara', 'Seluruh Maluku Utara'),
    'PA': ('Papua', 'Seluruh Papua'),
    'PB': ('Papua Barat', 'Seluruh Papua Barat'),
    'PG': ('Papua Pegunungan', 'Seluruh Papua Pegunungan'),
    'PS': ('Papua Selatan', 'Seluruh Papua Selatan'),
    'PT': ('Papua Tengah', 'Seluruh Papua Tengah'),
    'PY': ('Papua Barat Daya', 'Seluruh Papua Barat Daya'),
}


def siapkan(img):
    sudut = np.concatenate([
        img[:5, :5].ravel(), img[:5, -5:].ravel(),
        img[-5:, :5].ravel(), img[-5:, -5:].ravel()
    ])
    if sudut.mean() > 127:
        img = 255 - img
    img = img.astype('float32')
    lo, hi = img.min(), img.max()
    return (img - lo) / (hi - lo + 1e-6)


def fitur(crop_gray):
    c = siapkan(cv2.resize(crop_gray, (W, H)))
    return hog(
        c, orientations=9, pixels_per_cell=(5, 5),
        cells_per_block=(2, 2), block_norm='L2-Hys'
    )


def baca_plat(crops):
    if not crops:
        return '', '', 0.0
    P = knn.predict_proba(np.array([fitur(c) for c in crops]))
    raw = ''.join(kelas[P.argmax(1)])
    n = len(crops)
    terbaik, hasil = -1e18, raw
    for nreg in (1, 2):
        for nnum in range(1, 5):
            nsuf = n - nreg - nnum
            if not 0 <= nsuf <= 3:
                continue
            jenis = [False] * nreg + [True] * nnum + [False] * nsuf
            skor, huruf = 0.0, []
            for i, angka in enumerate(jenis):
                boleh = adalah_angka if angka else ~adalah_angka
                pi = np.where(boleh, P[i] + 1e-6, 0)
                j = pi.argmax()
                skor += np.log(pi[j])
                huruf.append(kelas[j])
            if skor > terbaik:
                terbaik, hasil = skor, ''.join(huruf)
    conf = float(np.exp(terbaik / n)) if terbaik > -1e17 else 0.0
    return raw, hasil, conf


def cari_wilayah(teks):
    m = re.match(r'^([A-Z]{1,2})(\d{1,4})([A-Z]{0,3})$', teks)
    if not m:
        return None, None
    kode = m.group(1)
    if kode not in WILAYAH:
        return m.groups(), None
    prov, cak = WILAYAH[kode]
    return m.groups(), (kode, prov, cak)


def ambil_kotak(bw):
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    Hh, Ww = bw.shape
    kotak = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (0.18 * Hh < h < 0.88 * Hh and 0.14 * h < w < 1.15 * h):
            continue
        if x <= 1 or x + w >= Ww - 1 or y <= 1 or y + h >= Hh - 1:
            continue
        # Buang objek padat/garis pagar yang hampir full putih atau kosong
        fill_px = bw[y:y + h, x:x + w].mean() / 255.0
        if fill_px > 0.88 or fill_px < 0.12:
            continue
        kotak.append((x, y, w, h))
    if not kotak:
        return []

    # Pilih baris horizontal paling dominan (hindari gangguan masa berlaku / bingkai)
    best_cl = None
    for ref in kotak:
        ry = ref[1] + ref[3] / 2
        rh = ref[3]
        cl = [
            b for b in kotak
            if abs((b[1] + b[3] / 2) - ry) < 0.16 * Hh
            and abs(b[3] - rh) < 0.30 * rh
        ]
        cl.sort(key=lambda b: b[2] * b[3], reverse=True)
        uniq = []
        for b in cl:
            ok = True
            for k in uniq:
                ix = max(0, min(b[0] + b[2], k[0] + k[2]) - max(b[0], k[0]))
                iy = max(0, min(b[1] + b[3], k[1] + k[3]) - max(b[1], k[1]))
                if ix * iy / min(b[2] * b[3], k[2] * k[3]) >= 0.3:
                    ok = False
                    break
            if ok:
                uniq.append(b)
        n = len(uniq)
        if n == 0:
            continue
        mean_h = np.mean([b[3] for b in uniq])
        score_cl = (n if n <= 9 else 1) * (mean_h ** 0.35)
        if best_cl is None or score_cl > best_cl[0]:
            best_cl = (score_cl, sorted(uniq))
    return best_cl[1] if best_cl else []


def segmentasi(plat_bgr):
    g = cv2.cvtColor(plat_bgr, cv2.COLOR_BGR2GRAY)
    s = 100 / max(g.shape[0], 1)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=interp)
    gc = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
    blur = cv2.GaussianBlur(gc, (3, 3), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adap = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )
    terbaik, skor_terbaik = [], -1
    Hh, Ww = g.shape
    for b in (255 - otsu, otsu, 255 - adap, adap):
        kotak = ambil_kotak(b)
        n = len(kotak)
        if 4 <= n <= 9:
            hs = np.array([k[3] for k in kotak], dtype=float)
            ys = np.array([k[1] + k[3] / 2 for k in kotak], dtype=float)
            span_x = (kotak[-1][0] + kotak[-1][2] - kotak[0][0]) / max(Ww, 1)
            kons = 1.0 / (1.0 + 1.5 * hs.std() / (hs.mean() + 1e-6) + 1.5 * ys.std() / 100.0)
            h_frac = hs.mean() / 100.0
            h_bonus = 1.0 - min(abs(h_frac - 0.45), 0.35)
            span_bonus = min(span_x / 0.70, 1.0)
            len_bonus = 1.15 if 6 <= n <= 9 else 0.85
            skor = (n ** 1.1) * len_bonus * kons * (0.4 + 0.6 * h_bonus) * (0.4 + 0.6 * span_bonus)
        elif 1 <= n < 4:
            skor = n * 0.2
        else:
            skor = 0.0
        if skor > skor_terbaik:
            terbaik, skor_terbaik = kotak, skor
    pad = 3
    crops = [
        g[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
        for x, y, w, h in terbaik
    ]
    return g, terbaik, crops, skor_terbaik


def kumpulkan_kandidat_zoom(img_bgr):
    oh, ow = img_bgr.shape[:2]
    skala = min(1.0, 900 / max(oh, ow))
    kecil = cv2.resize(img_bgr, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(kecil, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    kh, kw = gray.shape
    luas_total = kh * kw
    kandidat = []

    def tambah(label, x1, y1, x2, y2, pad_x=0.02, pad_y=0.04):
        x1, y1, x2, y2 = int(x1 / skala), int(y1 / skala), int(x2 / skala), int(y2 / skala)
        w, h = x2 - x1, y2 - y1
        if w < 50 or h < 25:
            return
        px, py = int(w * pad_x), int(h * pad_y)
        box = (max(x1 - px, 0), max(y1 - py, 0), min(x2 + px, ow), min(y2 + py, oh))
        for _, b in kandidat:
            ix = max(0, min(box[2], b[2]) - max(box[0], b[0]))
            iy = max(0, min(box[3], b[3]) - max(box[1], b[1]))
            inter = ix * iy
            union = (box[2] - box[0]) * (box[3] - box[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6
            if inter / union > 0.85:
                return
        kandidat.append((label, box))

    # 1. Auto-deteksi kotak plat (terang / gelap)
    _, th_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th_adap = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 8
    )
    for nama_m, mask in [
        ('Auto-plat terang (Otsu)', th_otsu),
        ('Auto-plat gelap (Otsu)', 255 - th_otsu),
        ('Auto-plat terang (Adaptif)', th_adap),
        ('Auto-plat gelap (Adaptif)', 255 - th_adap),
    ]:
        m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c_list = []
        for c in cnts:
            area = cv2.contourArea(c)
            if not (0.025 * luas_total < area < 0.90 * luas_total):
                continue
            x, y, w, h = cv2.boundingRect(c)
            rasio = w / (h + 1e-6)
            fill = area / (w * h + 1e-6)
            if 1.3 < rasio < 5.5 and fill > 0.55:
                c_list.append((area * fill, x, y, w, h))
        c_list.sort(reverse=True)
        for _, x, y, w, h in c_list[:2]:
            tambah(nama_m, x, y, x + w, y + h)

    # 2. Multi-level zoom otomatis dari tengah (tinggi dipotong lebih agresif)
    kandidat.append(('Asli 1.0x', (0, 0, ow, oh)))
    for z in (1.2, 1.4, 1.65, 2.0, 2.4):
        zw = int(ow / (1.0 + (z - 1.0) * 0.65))
        zh = int(oh / z)
        x1 = max((ow - zw) // 2, 0)
        y1 = max((oh - zh) // 2, 0)
        kandidat.append((f'Zoom {z:.2f}x (tengah)', (x1, y1, x1 + zw, y1 + zh)))

    # 3. Zoom geser vertikal (kalau plat agak di atas atau di bawah tengah)
    for nama_pos, cy_frac in [('Zoom 1.8x (atas)', 0.35), ('Zoom 1.8x (bawah)', 0.68)]:
        zw = int(ow * 0.85)
        zh = int(oh * 0.45)
        x1 = max((ow - zw) // 2, 0)
        y1 = max(min(int(oh * cy_frac - zh / 2), oh - zh), 0)
        kandidat.append((nama_pos, (x1, y1, x1 + zw, y1 + zh)))

    return kandidat


def baca_gambar_aman(sumber):
    # Menerima path file maupun bytes hasil upload, sekaligus hormati rotasi EXIF HP
    src = io.BytesIO(sumber) if isinstance(sumber, (bytes, bytearray)) else sumber
    pil = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def proses_auto_zoom(nama_file, img_bgr):
    oh, ow = img_bgr.shape[:2]
    kandidat = kumpulkan_kandidat_zoom(img_bgr)
    semua_hasil = []

    for label, (x1, y1, x2, y2) in kandidat:
        g, kotak, crops, skor_seg = segmentasi(img_bgr[y1:y2, x1:x2])
        raw, fmt, conf = '', '', 0.0
        bagian, info = None, None
        skor_total = skor_seg

        if len(crops) >= 4:
            raw, fmt, conf = baca_plat(crops)
            bagian, info = cari_wilayah(fmt)
            if bagian:
                skor_total += 0.8
            if info:
                skor_total += 1.2
            skor_total += 2.0 * conf
        elif len(crops) >= 3:
            raw, fmt, conf = baca_plat(crops)
            bagian, info = cari_wilayah(fmt)

        semua_hasil.append({
            'label': label, 'box': (x1, y1, x2, y2),
            'zoom_x': ow / max(x2 - x1, 1), 'zoom_y': oh / max(y2 - y1, 1),
            'g': g, 'kotak': kotak, 'crops': crops,
            'raw': raw, 'fmt': fmt, 'bagian': bagian, 'info': info,
            'conf': conf, 'skor_seg': skor_seg, 'skor_total': skor_total
        })

    peringkat = sorted(semua_hasil, key=lambda r: r['skor_total'], reverse=True)
    terbaik = peringkat[0]
    x1, y1, x2, y2 = terbaik['box']
    n_kar = len(terbaik['crops'])

    print(f"=== {nama_file} ===")
    print(f"Auto-zoom terpilih : {terbaik['label']} | Zoom {terbaik['zoom_x']:.2f}x (lebar) x {terbaik['zoom_y']:.2f}x (tinggi)")
    print(f"Area crop (px)     : ({x1}, {y1}) -> ({x2}, {y2}) dari ukuran asli {ow}x{oh}")
    print(f"Karakter terdeteksi: {n_kar} | Confidence KNN: {terbaik['conf'] * 100:.1f}%")

    if n_kar < 3:
        print('Hasil              : Gagal (<3 karakter terdeteksi)')
        judul_kanan = 'Gagal (<3 karakter terdeteksi)'
    else:
        tampil = ' '.join(b for b in terbaik['bagian'] if b) if terbaik['bagian'] else terbaik['fmt']
        print(f"Tanpa aturan       : {terbaik['raw']}")
        print(f"Dengan aturan      : {tampil}")
        if terbaik['info']:
            print(f"Wilayah            : {terbaik['info'][0]} — {terbaik['info'][1]} ({terbaik['info'][2]})")
        else:
            print('Wilayah            : tidak dikenali')
        judul_kanan = f"Hasil: {tampil} ({n_kar} kar.)"

    print('\nTop 5 kandidat zoom yang diuji:')
    for i, r in enumerate(peringkat[:5], 1):
        baca_str = r['fmt'] or '-'
        print(
            f"  {i}. {r['label']:27s} | zoom {r['zoom_x']:.2f}x x {r['zoom_y']:.2f}x "
            f"| n={len(r['crops'])} | baca={baca_str:10s} | skor={r['skor_total']:.2f}"
        )

    # Visualisasi: kiri = foto asli + kotak merah zoom, kanan = hasil zoom + kotak hijau huruf
    vis_asal = img_bgr.copy()
    cv2.rectangle(vis_asal, (x1, y1), (x2, y2), (0, 0, 255), max(3, min(ow, oh) // 180))

    vis_plat = cv2.cvtColor(terbaik['g'], cv2.COLOR_GRAY2RGB)
    for kx, ky, kw, kh in terbaik['kotak']:
        cv2.rectangle(vis_plat, (kx, ky), (kx + kw, ky + kh), (0, 255, 0), 1)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].imshow(cv2.cvtColor(vis_asal, cv2.COLOR_BGR2RGB))
    ax[0].set_title(f"{terbaik['label']}\nZoom {terbaik['zoom_x']:.2f}x x {terbaik['zoom_y']:.2f}x")
    ax[0].axis('off')

    ax[1].imshow(vis_plat)
    ax[1].set_title(judul_kanan)
    ax[1].axis('off')

    plt.tight_layout()
    plt.show()


def upload_dan_deteksi():
    print('Silakan pilih satu atau beberapa foto plat nomor:')
    uploaded = files.upload()
    if not uploaded:
        print('Tidak ada foto yang dipilih.')
        return
    for nama_file, konten in uploaded.items():
        try:
            proses_auto_zoom(nama_file, baca_gambar_aman(konten))
        except Exception as e:
            print(f'Gagal memproses {nama_file}: {e}')


if __name__ == '__main__':
    upload_dan_deteksi()
