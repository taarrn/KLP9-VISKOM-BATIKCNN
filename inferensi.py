"""Memuat model terlatih dan memprediksi motif dari satu citra RGB, atau beberapa motif sekaligus
(cari_motif: jendela geser + peta suara per kelas, lalu daerah yang sama dikelompokkan)."""
import json
import os
import threading

import cv2
import numpy as np

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
SKALA_SCAN = (0.5, 0.34, 0.24)  # skala kecil menangkap motif halus pada gambar diam
SKALA_LIVE = (0.5, 0.34)       # batasi beban agar preview kamera tetap responsif


class Pengenal:
    def __init__(self, folder=FOLDER):
        jalur_model = os.path.join(folder, "batik_model.keras")
        jalur_kelas = os.path.join(folder, "kelas.json")
        if not (os.path.exists(jalur_model) and os.path.exists(jalur_kelas)):
            raise FileNotFoundError("Model belum ada. Jalankan dulu:  python latih.py")
        import tensorflow as tf
        self.model = tf.keras.models.load_model(jalur_model)
        with open(jalur_kelas, encoding="utf-8") as f:
            self.kelas = json.load(f)
        self.ukuran = 224
        self._kunci = threading.Lock()
        self.prob(np.zeros((self.ukuran, self.ukuran, 3), np.uint8))   # pemanasan

    def prob(self, rgb):
        x = cv2.resize(rgb, (self.ukuran, self.ukuran), interpolation=cv2.INTER_AREA)
        x = x.astype("float32")[None]
        with self._kunci:
            return self.model(x, training=False).numpy()[0]

    def top(self, prob, n=3):
        urut = np.argsort(prob)[::-1][:n]
        return [(self.kelas[i], float(prob[i])) for i in urut]

    # ------------------------------------------------------------ banyak motif dalam satu gambar
    def prob_banyak(self, daftar_rgb, per_batch=16):
        """Prediksi banyak potongan sekaligus. Return array (n, jumlah_kelas)."""
        hasil = []
        for i in range(0, len(daftar_rgb), per_batch):
            x = np.stack([cv2.resize(r, (self.ukuran, self.ukuran), interpolation=cv2.INTER_AREA)
                          for r in daftar_rgb[i:i + per_batch]]).astype("float32")
            with self._kunci:
                hasil.append(self.model(x, training=False).numpy())
        return np.concatenate(hasil) if hasil else np.zeros((0, len(self.kelas)), np.float32)

    @staticmethod
    def _jendela(h, w, skala, tumpang=0.5):
        """Jendela persegi bertumpang tindih yang menutupi seluruh gambar. skala = sisi jendela
        sebagai pecahan sisi pendek gambar."""
        m = min(h, w)
        hasil = []
        for k in skala:
            s = int(min(m, max(48, m * k)))
            nx = 1 if w <= s else int(np.ceil((w - s) / (s * tumpang))) + 1
            ny = 1 if h <= s else int(np.ceil((h - s) / (s * tumpang))) + 1
            for y in np.linspace(0, h - s, ny).round().astype(int):
                for x in np.linspace(0, w - s, nx).round().astype(int):
                    hasil.append((int(x), int(y), s))
        return hasil

    def cari_motif(self, rgb, ambang=0.45, min_luas=0.06, maks=5, skala=SKALA_SCAN,
                   peta_lama=None, campur=0.5):
        """Cari semua motif batik dalam satu gambar (misal beberapa kain di satu foto).

        Cara kerja: gambar dipotong jadi jendela bertumpang tindih, tiap jendela diprediksi,
        probabilitasnya dijumlahkan ke peta kasar, tiap titik peta memilih kelas terkuat, lalu
        daerah yang kelasnya sama dan cukup luas dijadikan satu temuan. Jendela polos (hampir satu
        warna) dilewati supaya dinding atau lantai tidak ikut ditebak.

        peta_lama: peta dari panggilan sebelumnya (untuk kamera live) supaya hasil tidak berkedip.
        Return (daftar temuan, peta). Temuan = dict: kelas, p (keyakinan rata-rata), top (3 teratas),
        box (x0, y0, x1, y1 piksel), luas (pecahan gambar), crop (potongan persegi terbesar yang
        masih di dalam daerah itu, siap jadi tekstur kain). Urut dari yang paling luas."""
        h, w = rgb.shape[:2]
        n_kelas = len(self.kelas)
        k = 128.0 / max(h, w)                                   # peta kasar, sisi terpanjang 128
        gh, gw = max(2, int(np.ceil(h * k))), max(2, int(np.ceil(w * k)))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        pakai = [(x, y, s) for x, y, s in self._jendela(h, w, skala) if gray[y:y + s, x:x + s].std() >= 10]
        acc = np.zeros((n_kelas, gh, gw), np.float32)
        cnt = np.zeros((gh, gw), np.float32)
        if pakai:
            probs = self.prob_banyak([rgb[y:y + s, x:x + s] for x, y, s in pakai])
            for (x, y, s), p in zip(pakai, probs):
                gx0, gx1 = int(np.floor(x * k)), min(gw, int(np.ceil((x + s) * k)))
                gy0, gy1 = int(np.floor(y * k)), min(gh, int(np.ceil((y + s) * k)))
                acc[:, gy0:gy1, gx0:gx1] += p[:, None, None]
                cnt[gy0:gy1, gx0:gx1] += 1
        ada = cnt > 0
        P = acc / np.maximum(cnt, 1)
        if peta_lama is not None and peta_lama.shape == P.shape:
            P = np.where(ada[None], campur * peta_lama + (1 - campur) * P, peta_lama)
            ada = ada | (peta_lama.sum(0) > 0)
        peta = P
        lab = P.argmax(0)
        conf = P.max(0)
        lab = np.where(ada & (conf >= ambang), lab + 1, 0).astype(np.uint8)     # 0 = tidak yakin
        lab = cv2.medianBlur(lab, 3)
        # pinggir polos (lantai, dinding) yang cuma terbawa jendela ikut dibuang, tapi celah polos
        # kecil di dalam kain tetap dipertahankan (ditutup dengan morphology close)
        ks = 640.0 / max(h, w)                          # tekstur diukur di resolusi kerja, bukan di peta kasar
        g = (cv2.resize(gray, None, fx=ks, fy=ks, interpolation=cv2.INTER_AREA) if ks < 1.0 else gray).astype(np.float32)
        std = np.sqrt(np.maximum(cv2.blur(g * g, (7, 7)) - cv2.blur(g, (7, 7)) ** 2, 0))
        std = cv2.resize(std, (gw, gh), interpolation=cv2.INTER_AREA)
        tek = cv2.morphologyEx((std >= 5).astype(np.uint8), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        lab[tek == 0] = 0

        temuan = []
        luas_min = min_luas * gh * gw
        for c in np.unique(lab):
            if c == 0:
                continue
            mask = (lab == c).astype(np.uint8)
            n, cc, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] < luas_min:
                    continue
                m = (cc == i)
                pv = P[:, m].mean(1)
                kelas_i = int(pv.argmax())
                if pv[kelas_i] < ambang:
                    continue
                x0, y0 = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP]
                bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
                box = (int(x0 / k), int(y0 / k), min(w, int((x0 + bw) / k)), min(h, int((y0 + bh) / k)))
                dt = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
                cy, cx = np.unravel_index(int(dt.argmax()), dt.shape)
                setengah = int(max(24, 0.85 * dt.max() / k))
                px, py = int((cx + 0.5) / k), int((cy + 0.5) / k)
                setengah = min(setengah, px, py, w - px, h - py) if min(px, py, w - px, h - py) >= 24 else setengah
                x1c, y1c = max(0, px - setengah), max(0, py - setengah)
                x2c, y2c = min(w, px + setengah), min(h, py + setengah)
                crop = rgb[y1c:y2c, x1c:x2c].copy()
                urut = np.argsort(pv)[::-1][:3]
                temuan.append(dict(kelas=self.kelas[kelas_i], p=float(pv[kelas_i]),
                                   top=[(self.kelas[j], float(pv[j])) for j in urut],
                                   box=box, luas=float(st[i, cv2.CC_STAT_AREA] / (gh * gw)), crop=crop))
        temuan.sort(key=lambda d: -d["luas"])
        return temuan[:maks], peta
