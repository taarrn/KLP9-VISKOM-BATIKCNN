"""Coba kemeja virtual: kain batik hasil scan dipasang ke badan.

Alur: pose.py cari titik badan -> bentuk kemeja digambar dari titik itu, dengan POTONGAN BEDA
untuk pria dan wanita (bahu, dada, pinggang, pinggul, kerah, lengan, kancing) -> tiap bagian
diberi tekstur kain dengan arah motif sendiri -> bayangan lembut dari foto asli supaya menempel.

Bahu dan lengan: siluet baju (badan + lengan) digabung lalu dihaluskan, jadi bahu bulat dan
miring seperti baju sungguhan, bukan kotak kaku.

Motif gabungan (biasanya untuk kemeja wanita): badan atas pakai kain utama, pinggiran bawah dan
lengan pakai kain padanan, kerah + strip kancing pakai warna polos. Kain padanan bisa dipilih
sendiri, atau dibuat otomatis dari kain utama (warna dibalik).
Kalau model pose belum siap, dipakai posisi panduan di tengah bingkai.

Banyak orang: analisis() mengembalikan daftar orang, pakai_banyak() memasang kemeja satu per satu
dari yang terjauh ke yang terdekat (orang depan menutupi orang belakang). Banyak kain: tiap
orang bisa memakai kain berbeda (urut kiri ke kanan) atau semuanya satu kain."""
import threading

import numpy as np
import cv2

from kain import bersihkan
from pose import Pose

PENDEK, PANJANG = "pendek", "panjang"
PRIA, WANITA = "pria", "wanita"
UBIN = 0.55          # lebar satu ubin kain, dalam satuan lebar bahu (skala slider = pengali)
PIT_B = 0.34         # kedalaman ketiak (satuan sw)

# Potongan kemeja per jenis badan. Semua ukuran dalam satuan lebar bahu (sw).
# leher: titik pangkal leher | bahu: titik antara leher dan ujung bahu | tip: ujung jahitan bahu
# lubang: titik lubang lengan (jahitan lengan) menuju ketiak | pendek/panjang: lebar lengan
POLA = {
    PRIA: dict(
        leher=(0.165, -0.115), v=0.10,
        bahu=[(0.27, -0.097), (0.40, -0.060)], tip=(0.535, -0.018),
        lubang=[(0.520, 0.085), (0.500, 0.200)],
        atas=0.55, dada=0.50, bust=0.0, pinggang=0.48,
        hem_extra=0.24, hem_min=0.54, hem_plus=0.10, lekuk=0.05,
        pendek=(0.35, 0.37), pend_frac=0.58, panjang=(0.32, 0.29, 0.20),
        kerah=[(0.205, -0.105), (0.050, -0.128), (0.012, 0.100), (0.150, 0.238), (0.208, 0.075)],
        kancing=(0.24, 0.28, 0.022), saku=True),
    WANITA: dict(
        leher=(0.150, -0.105), v=0.13,
        bahu=[(0.255, -0.088), (0.370, -0.052)], tip=(0.500, -0.012),
        lubang=[(0.488, 0.090), (0.465, 0.200)],
        atas=0.52, dada=0.46, bust=0.485, pinggang=0.40,
        hem_extra=0.20, hem_min=0.50, hem_plus=0.08, lekuk=0.06,
        pendek=(0.30, 0.32), pend_frac=0.50, panjang=(0.27, 0.245, 0.18),
        kerah=[(0.185, -0.095), (0.050, -0.116), (0.012, 0.128), (0.135, 0.218), (0.182, 0.070)],
        kancing=(0.30, 0.25, 0.019), saku=False),
}


def _chaikin(P, k=2):
    """Haluskan garis patah: sudut dipotong, ujung tetap."""
    P = np.asarray(P, np.float64)
    for _ in range(k):
        Q = [P[0]]
        for p, q in zip(P[:-1], P[1:]):
            Q += [0.75 * p + 0.25 * q, 0.25 * p + 0.75 * q]
        Q.append(P[-1])
        P = np.array(Q)
    return P


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-6)


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _catmull(pts, n=6):
    """Kurva halus lewat semua titik (Catmull-Rom). 2 titik = garis lurus."""
    P = [np.asarray(p, np.float64) for p in pts]
    if len(P) < 3:
        return np.array([P[0] + (P[-1] - P[0]) * t for t in np.linspace(0, 1, n * 2)])
    Q = [P[0]] + P + [P[-1]]
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1])
    return np.array(out)


class TryOn:
    def __init__(self):
        self.pose = Pose()
        self._ubins = []                                # ubin bersih tiap kain
        self._padan_user = None
        self._sets = []                                 # per kain: {"varian": {...}, "cache": {...}}
        self._prev = []                                 # titik tiap orang di frame sebelumnya
        self._casc = None
        self._kunci = threading.Lock()
        self._tl = threading.local()                    # kain yang sedang dipakai pakai() di thread ini

    # ------------------------------------------------------------ kain
    def set_kain(self, rgb):
        """Satu kain. Bersihkan scan dan siap dipakai. Return ubin bersih (untuk sampel)."""
        return self.set_kain_banyak([rgb])[0]

    def set_kain_banyak(self, daftar_rgb):
        """Beberapa kain sekaligus (tiap orang bisa beda). Return daftar ubin bersih."""
        self._ubins = [bersihkan(x) for x in daftar_rgb]
        self._padan_user = None                         # kain utama ganti -> padanan ikut otomatis lagi
        self._rakit_varian()
        return list(self._ubins)

    def set_padanan(self, rgb):
        """Kain kedua untuk lengan + pinggiran bawah (motif gabungan), dipakai semua kain.
        Return ubin bersihnya."""
        if not self._ubins:
            return None
        self._padan_user = bersihkan(rgb)
        self._rakit_varian()
        return self._padan_user

    def hapus_padanan(self):
        """Buang kain padanan pilihan sendiri; padanan kembali dibuat otomatis dari kain utama."""
        self._padan_user = None
        self._rakit_varian()

    @property
    def ada_kain(self):
        return bool(self._ubins)

    @property
    def jumlah_kain(self):
        return len(self._ubins)

    @property
    def ada_padanan_sendiri(self):
        return self._padan_user is not None

    def _rakit_varian(self):
        baru = []
        for utama in self._ubins:
            padan = self._padan_user if self._padan_user is not None else self._tonal(utama)
            sumber_polos = self._padan_user if self._padan_user is not None else utama
            baru.append({"varian": {"utama": utama, "padan": padan, "polos": self._polos(sumber_polos)},
                         "cache": {}})
        with self._kunci:
            self._sets = baru

    @staticmethod
    def _warna_dasar(ubin):
        """Warna dasar kain = rata-rata bagian tergelapnya."""
        L = cv2.cvtColor(ubin, cv2.COLOR_RGB2LAB)[..., 0]
        m = L <= np.percentile(L, 30)
        return ubin[m].mean(0) if m.any() else ubin.reshape(-1, 3).mean(0)

    def _tonal(self, ubin):
        """Padanan otomatis yang selaras: kain yang sama tapi lebih kalem (kontras dan warna
        dikurangi, ditarik ke warna dasar). Dipakai dengan motif diputar dan lebih kecil."""
        lab = cv2.cvtColor(ubin, cv2.COLOR_RGB2LAB).astype(np.float32)
        L = lab[..., 0]
        lab[..., 0] = L.mean() + (L - L.mean()) * 0.55
        lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 0.75
        t = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
        t = 0.70 * t + 0.30 * self._warna_dasar(ubin)[None, None, :]
        return np.clip(t, 0, 255).astype(np.uint8)

    def _polos(self, ubin):
        """Warna polos dari warna dasar kain, dengan serat halus supaya tidak seperti cat."""
        c = self._warna_dasar(ubin)
        tile = np.empty((256, 256, 3), np.float32)
        tile[:] = c
        n = np.random.RandomState(7).randn(256, 256).astype(np.float32)
        tile += (cv2.GaussianBlur(n, (0, 0), 0.9) * 9.0)[..., None]
        return np.clip(tile, 0, 255).astype(np.uint8)

    def _ubin_px(self, bahan, px):
        px = max(24, int(round(px / 4.0)) * 4)
        k = (bahan, px)
        v = self._tl.v
        with self._kunci:
            t = v["cache"].get(k)
            if t is None:
                if len(v["cache"]) > 24:
                    v["cache"].clear()
                t0 = v["varian"][bahan]
                t = cv2.resize(t0, (px, px), interpolation=cv2.INTER_AREA
                               if px < t0.shape[0] else cv2.INTER_CUBIC)
                v["cache"][k] = t
        return t

    def tutup(self):
        self.pose.tutup()

    # ------------------------------------------------------------ titik badan
    def analisis(self, frame, video=False, maks=1):
        """Return (orang, status). orang = daftar (titik, seg), satu per orang yang badannya
        terlihat (paling banyak `maks`). Kosong kalau tidak ada."""
        if not self.pose.siap:
            return self._analisis_wajah(frame, video, maks)
        hasil = self.pose.deteksi_banyak(frame, video, maks)
        if not hasil:
            self._prev = []
            return [], "Badan belum terdeteksi. Mundur sampai bahu terlihat."
        orang = [(lm, seg) for lm, seg in hasil if lm["S1"][1] >= 0.4 and lm["S2"][1] >= 0.4]
        if not orang:
            self._prev = []
            return [], "Bahu belum terlihat jelas."
        orang = self._haluskan_banyak(orang, video)
        n = len(orang)
        return orang, ("Badan terdeteksi." if n == 1 else f"{n} orang terdeteksi.")

    @staticmethod
    def _haluskan_dengan(lm, prev):
        """Redam getaran saat diam, tapi ikut cepat saat badan bergerak (supaya tidak patah-patah)."""
        sw0 = float(np.linalg.norm(lm["S2"][0] - lm["S1"][0])) + 1e-6
        for k, (p, v) in lm.items():
            if k in prev:
                q = prev[k][0]
                a = 0.45 + 0.55 * min(1.0, float(np.linalg.norm(p - q)) / (0.05 * sw0))
                lm[k] = (q * (1 - a) + p * a, v)
        return lm

    def _haluskan_banyak(self, orang, video):
        """Tiap orang dihaluskan dengan dirinya di frame sebelumnya (dicari yang bahunya terdekat)."""
        if not video:
            self._prev = []
            return orang
        prev, dipakai, baru = self._prev, set(), []
        for lm, seg in orang:
            M = (lm["S1"][0] + lm["S2"][0]) / 2
            sw = float(np.linalg.norm(lm["S2"][0] - lm["S1"][0])) + 1e-6
            j_min, d_min = None, 1.0 * sw
            for j, pl in enumerate(prev):
                if j in dipakai:
                    continue
                d = float(np.linalg.norm((pl["S1"][0] + pl["S2"][0]) / 2 - M))
                if d < d_min:
                    j_min, d_min = j, d
            if j_min is not None:
                dipakai.add(j_min)
                lm = self._haluskan_dengan(lm, prev[j_min])
            baru.append((lm, seg))
        self._prev = [lm for lm, _ in baru]
        return baru

    def _analisis_wajah(self, frame, video, maks=1):
        """Cadangan saat model pose belum siap: bahu ditaksir dari wajah, jadi baju tetap ikut
        posisi dan ukuran orang (maju-mundur, geser), tidak menempel di tengah bingkai."""
        if self._casc is None:
            self._casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        h, w = frame.shape[:2]
        k = min(1.0, 640.0 / max(h, w))
        g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        if k < 1.0:
            g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        g = cv2.equalizeHist(g)
        wajah = self._casc.detectMultiScale(g, 1.1, 5, minSize=(max(30, int(0.06 * g.shape[1])),) * 2)
        info = self.pose.status
        if len(wajah) == 0:
            self._prev = []
            return [], f"Wajah belum terlihat. Hadap kamera. ({info})"
        pilih = []
        for r in sorted(wajah, key=lambda r: -r[2] * r[3]):
            x, y, fw, fh = [float(v) / k for v in r]
            c = np.array([x + fw / 2, y + fh / 2])
            if all(np.linalg.norm(c - pc) > 0.7 * max(fw, pfw) for pc, pfw in pilih):   # buang wajah dobel
                pilih.append((c, fw, fh, x, y))
            if len(pilih) >= maks:
                break
        orang = []
        for c, fw, fh, x, y in pilih:
            cx, sw, sy = x + fw / 2, 2.6 * fw, y + fh * 1.55
            orang.append(({"S1": (np.array([cx - sw / 2, sy]), 1.0), "S2": (np.array([cx + sw / 2, sy]), 1.0)}, None))
        orang = self._haluskan_banyak(orang, video)
        return orang, f"Mode wajah, belum ikut gerak lengan. {info}"

    # ------------------------------------------------------------ gambar baju
    def pakai(self, frame, lm, seg=None, skala=1.0, lengan=PENDEK, badan=PRIA, gabung=False, kain=0):
        """Satu orang. frame RGB uint8. lm dari analisis(). badan: PRIA/WANITA. gabung: motif
        gabungan. kain: nomor kain (0 = pertama). Return citra RGB dengan kemeja terpasang."""
        with self._kunci:
            sets = self._sets
        if not sets or lm is None:
            return frame
        self._tl.v = sets[min(max(0, kain), len(sets) - 1)]
        h, w = frame.shape[:2]
        pola = POLA.get(badan, POLA[PRIA])
        wanita = badan == WANITA
        S1, S2 = lm["S1"][0], lm["S2"][0]
        sh = S2 - S1
        sw = float(np.linalg.norm(sh)) + 1e-6
        u = sh / sw
        d = np.array([-u[1], u[0]])
        if d[1] < 0:
            d = -d
        M = (S1 + S2) / 2

        def pt(a, b):                                   # a: kanan(+)/kiri(-), b: ke bawah, satuan sw
            return M + u * a * sw + d * b * sw

        def valid(k, vmin=0.5):
            if k not in lm or lm[k][1] < vmin:
                return None
            p = lm[k][0]
            return p if -0.1 * w < p[0] < 1.1 * w and -0.1 * h < p[1] < 1.15 * h else None

        # ---- ukuran badan + arah tulang punggung dari titik pose
        H1, H2 = valid("H1"), valid("H2")
        if H1 is not None and H2 is not None:
            Hm = (H1 + H2) / 2
            v = Hm - M
            tl = float(np.clip(np.linalg.norm(v) / sw, 1.0, 1.9))
            dd = _unit(v)
            # badan miring/membungkuk: sumbu bawah mengikuti bahu -> pinggul, bukan tegak lurus bahu
            if dd[1] > 0.5 and abs(u[0] * dd[1] - u[1] * dd[0]) > 0.5:
                d = dd
            hip_half = float(np.clip(np.linalg.norm(H2 - H1) / sw / 2, 0.35, 0.75))
        else:
            tl, hip_half = 1.45, 0.5
        Binv = np.linalg.inv(np.array([[u[0], d[0]], [u[1], d[1]]]))   # piksel -> (a, b)
        hem_b = tl + pola["hem_extra"]
        hem_half = max(pola["hem_min"], hip_half + pola["hem_plus"])
        lekuk = pola["lekuk"]

        # ---- potongan badan (lebar tiap ketinggian), lalu dicocokkan dengan siluet orang kalau ada
        bs, hs = self._profil(pola, wanita, tl, hem_b, hem_half, lekuk)
        hs = self._cocokkan_seg(seg, bs, hs, tl, pt, M, u, d, sw, h, w)
        badan_poly = self._poligon_badan(pola, bs, hs, hem_b, lekuk, pt)

        pit_a = float(np.interp(PIT_B, bs, hs))
        lengan_list = [self._lengan(lm, "1", S1, M, u, d, sw, lengan, valid, pola, pt, pit_a),
                       self._lengan(lm, "2", S2, M, u, d, sw, lengan, valid, pola, pt, pit_a)]
        kerah = []
        for sisi in (-1, 1):
            kerah.append(np.array([pt(sisi * a, b) for a, b in pola["kerah"]], np.float32))

        # ---- kotak kerja (hanya area baju, supaya ringan)
        P = np.vstack([badan_poly] + [ln["poly"] for ln in lengan_list] + kerah)
        mrg = int(0.2 * sw) + 3
        x0, x1 = max(0, int(P[:, 0].min()) - mrg), min(w, int(P[:, 0].max()) + mrg + 1)
        y0, y1 = max(0, int(P[:, 1].min()) - mrg), min(h, int(P[:, 1].max()) + mrg + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return frame
        rh, rw = y1 - y0, x1 - x0
        off = (x0, y0)
        X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        dx, dy = X - M[0], Y - M[1]
        a_r = (Binv[0, 0] * dx + Binv[0, 1] * dy) / sw
        b_r = (Binv[1, 0] * dx + Binv[1, 1] * dy) / sw

        # ---- siluet: badan + lengan digabung, bahu dihaluskan
        mb = self._mask(badan_poly, rh, rw, off)
        ms = [self._mask(ln["poly"], rh, rw, off) for ln in lengan_list]
        U = np.maximum.reduce([mb] + ms)
        r = max(2, int(round(0.045 * sw)))              # sudut cembung (bahu, ujung lengan) dibulatkan
        U = cv2.morphologyEx(U, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        Ub = cv2.GaussianBlur(U, (0, 0), max(0.8, 0.02 * sw))
        alpha = _smooth((Ub - 0.38) / 0.24)
        klip = self._klip_orang(seg, badan_poly, sw, h, w)
        if isinstance(klip, np.ndarray):
            klip = klip[y0:y1, x0:x1]
        alpha = alpha * klip

        ref = self._ref_cahaya(frame, badan_poly, sw)[y0:y1, x0:x1]
        foto = np.clip(ref, 0.78, 1.22)

        putar_padan = gabung and not self.ada_padanan_sendiri

        # ---- tekstur + bayangan badan
        half_px = np.interp(b_r, bs, hs).astype(np.float32)
        an_b = np.clip(a_r / half_px, -1, 1)
        s = half_px * np.arcsin(0.92 * an_b) / np.arcsin(0.92)
        tex = self._peta(s, b_r, skala, sw, bahan="utama").astype(np.float32)
        edge_b = hem_b + lekuk * an_b * an_b
        gelap = 1.0 - 0.10 * _smooth((b_r - (edge_b - 0.06)) / 0.025)
        if gabung:
            b_split = hem_b - 0.34
            low = self._peta(s, b_r, skala * 0.8, sw, geser=(0.2, 0.1), putar=putar_padan, bahan="padan").astype(np.float32)
            wl = _smooth((b_r - b_split) / 0.014)[..., None]
            tex = tex * (1 - wl) + low * wl
            gelap = gelap * (1.0 - 0.22 * _smooth(1 - np.abs(b_r - b_split) / 0.012))
            polos = self._peta(a_r, b_r, skala, sw, bahan="polos").astype(np.float32)
            wp = (_smooth((0.055 - np.abs(a_r)) / 0.01) * _smooth((b_r - 0.06) / 0.02))[..., None]
            tex = tex * (1 - wp) + polos * wp
        if wanita:                                       # lekuk dada + bayangan bawah dada
            bump = sum(np.exp(-(((a_r - c) ** 2 + (b_r - 0.52) ** 2) / (2 * 0.11 ** 2))) for c in (-0.20, 0.20))
            bawah = np.exp(-((b_r - 0.69) ** 2) / (2 * 0.045 ** 2)) * _smooth((0.36 - np.abs(a_r)) / 0.1)
            gelap = gelap * (1.0 + 0.05 * bump) * (1.0 - 0.07 * bawah)
        if pola.get("saku"):                             # saku dada kiri pemakai (kanan di layar)
            sa, sb_, sl, st = 0.255, 0.385, 0.185, 0.205
            da = np.abs(a_r - sa) / (sl / 2)
            bawah_s = sb_ + st - 0.075 * da
            ps = ((da < 1) & (b_r > sb_) & (b_r < bawah_s)).astype(np.uint8)
            tepi_s = ps - cv2.erode(ps, np.ones((3, 3), np.uint8))
            tepi_s = cv2.GaussianBlur(tepi_s.astype(np.float32), (0, 0), 0.6)
            bay_s = np.exp(-((b_r - (sb_ + st + 0.012)) ** 2) / (2 * 0.012 ** 2)) * (da < 1.05)
            gelap = gelap * (1.0 - 0.34 * np.clip(tepi_s * 1.6, 0, 1)) * (1.0 - 0.10 * bay_s)
        sil = 0.80 + 0.20 * np.sqrt(np.clip(1 - an_b * an_b, 0, 1))
        shade = sil * gelap

        # bayangan lengan jatuh ke badan
        msum = np.maximum.reduce(ms)
        shade = shade * (1.0 - 0.22 * cv2.GaussianBlur(msum, (0, 0), max(1.0, 0.03 * sw)) * (1 - msum))

        # ---- lengan (menimpa badan)
        bahan_l = "padan" if gabung else "utama"
        k_er = max(1, int(round(0.006 * sw)))
        for ln, wgt in zip(lengan_list, ms):
            tx, an_l, gl = self._tekstur_lengan(X, Y, ln, skala * 0.8 if putar_padan else skala * 0.96, sw, bahan_l, putar_padan)
            sh_l = (0.80 + 0.20 * np.sqrt(np.clip(1 - an_l * an_l, 0, 1))) * gl
            sam = np.clip(wgt - cv2.erode(wgt, np.ones((2 * k_er + 1, 2 * k_er + 1), np.uint8)), 0, 1)
            sh_l = sh_l * (1.0 - 0.28 * sam)             # garis jahitan lingkar lengan
            w3 = wgt[..., None]
            tex = tex * (1 - w3) + tx.astype(np.float32) * w3
            shade = shade * (1 - wgt) + sh_l * wgt

        shade = shade * (1.0 + 0.55 * (foto - 1.0))
        warna = np.clip(tex * shade[..., None], 0, 255)
        tepi = np.clip(alpha - cv2.erode(alpha, np.ones((3, 3), np.uint8)), 0, 1)
        warna *= (1.0 - 0.28 * tepi)[..., None]

        out = frame.astype(np.float32)
        roi = out[y0:y1, x0:x1]
        a_ = np.clip(alpha * 0.985, 0, 1)[..., None]
        roi[:] = roi * (1 - a_) + warna * a_

        # ---- placket (kancing) + kerah
        awal_b, jarak, rad = pola["kancing"]
        self._placket(out, pt, sw, hem_b, awal_b, jarak, rad)
        mk = self._mask_banyak(kerah, rh, rw, off) * klip
        if mk.max() > 0.01:
            bk = "polos" if gabung else "utama"
            tk = self._peta(a_r, b_r, skala, sw, geser=(0.31, 0.17), putar=not gabung, bahan=bk).astype(np.float32)
            wk = tk * np.clip(1.06 * (1 + 0.55 * (foto - 1.0)), 0, 2)[..., None]
            tp = np.clip(mk - cv2.erode(mk, np.ones((3, 3), np.uint8)), 0, 1) * 1.6
            wk = np.clip(wk * (0.94 if not gabung else 1.0) * (1.0 - 0.42 * np.clip(tp, 0, 1))[..., None], 0, 255)
            a2 = np.clip(mk * 0.985, 0, 1)[..., None]
            roi = out[y0:y1, x0:x1]
            bay = cv2.GaussianBlur(mk, (0, 0), max(1.0, 0.022 * sw)) * (1 - mk)     # bayangan kerah jatuh ke baju
            roi *= (1.0 - 0.20 * bay)[..., None]
            roi[:] = roi * (1 - a2) + wk * a2
        return np.clip(out, 0, 255).astype(np.uint8)

    def pakai_banyak(self, frame, orang, skala=1.0, lengan=PENDEK, badan=PRIA, gabung=False,
                     bergilir=True, kain_utama=0):
        """Banyak orang. orang = hasil analisis(). bergilir=True: orang urut kiri ke kanan memakai
        kain 1, 2, 3, ... (diulang kalau orang lebih banyak dari kain). False: semua memakai kain_utama.
        Digambar dari yang terjauh (bahu paling sempit) ke yang terdekat, dan orang depan
        menutupi baju orang belakang."""
        if not orang or not self._ubins:
            return frame
        h, w = frame.shape[:2]
        n_kain = len(self._ubins)
        lebar = [float(np.linalg.norm(lm["S2"][0] - lm["S1"][0])) for lm, _ in orang]
        kiri_kanan = sorted(range(len(orang)), key=lambda i: orang[i][0]["S1"][0][0] + orang[i][0]["S2"][0][0])
        nomor = {}
        for rank, i in enumerate(kiri_kanan):
            nomor[i] = rank % n_kain if (bergilir and n_kain > 1) else min(max(0, kain_utama), n_kain - 1)
        urut = sorted(range(len(orang)), key=lambda i: lebar[i])
        out = frame
        for pos, i in enumerate(urut):
            lm, seg = orang[i]
            baru = self.pakai(out, lm, seg, skala, lengan, badan, gabung, kain=nomor[i])
            depan = [orang[j][1] for j in urut[pos + 1:]
                     if lebar[j] > 1.10 * lebar[i] and orang[j][1] is not None and orang[j][1].shape[:2] == (h, w)]
            if depan:
                tutup = np.maximum.reduce([(sg > 0.5).astype(np.uint8) for sg in depan])
                tutup = cv2.erode(tutup, np.ones((3, 3), np.uint8))
                t = cv2.GaussianBlur(tutup.astype(np.float32), (0, 0), 1.0)[..., None]
                baru = np.clip(baru.astype(np.float32) * (1 - t) + out.astype(np.float32) * t, 0, 255).astype(np.uint8)
            out = baru
        return out

    # ------------------------------------------------------------ bentuk
    def _profil(self, pola, wanita, tl, hem_b, hem_half, lekuk):
        """Setengah lebar baju tiap ketinggian b. Wanita: dada, pinggang kecil, pinggul melebar."""
        b_w = PIT_B + 0.55 * (tl - PIT_B)
        kb, kh = [-0.12, PIT_B], [pola["atas"], pola["dada"]]
        if pola["bust"]:
            kb.append(0.50); kh.append(pola["bust"])
        kb.append(b_w); kh.append(pola["pinggang"])
        if wanita:
            kb.append(tl); kh.append(hem_half - 0.02)
        kb.append(hem_b); kh.append(hem_half)
        bs = np.linspace(-0.12, hem_b + lekuk + 0.02, 90)
        hs = np.interp(bs, kb, kh)
        return bs, self._haluskan(hs)

    @staticmethod
    def _haluskan(hs, sigma=5.0, n=12):
        k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
        k /= k.sum()
        return np.convolve(np.pad(hs, (n, n), mode="edge"), k, mode="valid")

    def _cocokkan_seg(self, seg, bs, hs, tl, pt, M, u, d, sw, h, w):
        """Kalau siluet orang ada: baju tidak boleh lebih lebar dari badan (plus sedikit longgar).
        Hanya dikecilkan, tidak pernah dilebarkan, karena lengan yang menempel bikin ukuran kelihatan besar."""
        if seg is None or seg.shape[:2] != (h, w):
            return hs
        aa = np.linspace(0, 1.15, 60)
        lv, meas = [], []
        for b in np.linspace(0.45, tl, 6):
            e = []
            for sisi in (-1, 1):
                P = M[None] + (aa * sisi)[:, None] * u * sw + b * d * sw
                xi, yi = np.round(P[:, 0]).astype(int), np.round(P[:, 1]).astype(int)
                ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
                val = np.zeros(len(aa))
                val[ok] = seg[yi[ok], xi[ok]]
                if val[0] < 0.5:
                    e = None
                    break
                lewat = np.where(val < 0.5)[0]
                e.append(aa[lewat[0]] if len(lewat) else aa[-1])
            if e:
                lv.append(b); meas.append(sum(e) / 2)
        if len(lv) < 2:
            return hs
        m = np.interp(bs, lv, meas)
        baru = np.where(bs >= 0.45, np.minimum(hs, 1.06 * m), hs)
        return self._haluskan(baru, sigma=3.0, n=9)

    @staticmethod
    def _rantai_atas(sg, pola, pit_a):
        """Satu kurva halus: pangkal leher -> bahu -> ujung bahu -> lubang lengan -> ketiak.
        Return (kurva Nx2 dalam (a, b), indeks ujung bahu)."""
        pts = [(sg * pola["leher"][0], pola["leher"][1])]
        pts += [(sg * a, b) for a, b in pola["bahu"]]
        pts.append((sg * pola["tip"][0], pola["tip"][1]))
        it = len(pts) - 1
        pts += [(sg * a, b) for a, b in pola["lubang"]]
        pts.append((sg * pit_a, PIT_B))
        return _catmull(pts, 6), it * 6

    def _poligon_badan(self, pola, bs, hs, hem_b, lekuk, pt):
        def setengah(b):
            return float(np.interp(b, bs, hs))
        pit_a = setengah(PIT_B)
        rantai = {}
        for sg in (-1, 1):
            atas, _ = self._rantai_atas(sg, pola, pit_a)
            dasar = hem_b + lekuk
            sisi = [(sg * setengah(b), b) for b in bs if PIT_B < b < dasar]
            rantai[sg] = np.vstack([atas, np.array(sisi), [(sg * setengah(dasar), dasar)]])
        hh = setengah(hem_b)
        hem = [(t * hh, hem_b + lekuk * t * t) for t in np.linspace(-1, 1, 21)[1:-1]]
        ab = np.vstack([rantai[-1], np.array(hem), rantai[1][::-1], [(0.0, pola["v"])]])
        return np.array([pt(a, b) for a, b in ab], np.float32)

    def _lengan(self, lm, sisi, S, M, u, d, sw, jenis, valid, pola, pt, pit_a):
        """Lengan satu sisi. Garis luar lengan menyambung mulus dari bahu (satu kurva), jahitan
        lengan (lubang lengan) jadi batas lengan dengan badan, ujung dalam bertemu di ketiak."""
        sg = -1 if sisi == "1" else 1
        luar = -u if sisi == "1" else u
        E = valid("E" + sisi, 0.45)
        # siku diterima kalau panjang lengan atas masuk akal, kalau tidak lengan dibuat menggantung
        if E is None or not (0.45 * sw < np.linalg.norm(E - S) < 1.25 * sw):
            E = S + d * 0.80 * sw + luar * 0.10 * sw
        ax = _unit(E - S)
        Q0 = S + ax * 0.11 * sw                                              # pusat lengan, sedikit di bawah sendi bahu
        if jenis == PENDEK:
            titik = [Q0, S + (E - S) * pola["pend_frac"]]
            lebar = list(pola["pendek"])
        else:
            W = valid("W" + sisi, 0.45)
            if W is None or not (0.4 * sw < np.linalg.norm(W - E) < 1.2 * sw):
                W = E + _unit(E - S + d * 0.15 * sw) * 0.78 * sw
            titik = [Q0, E, W - _unit(W - E) * 0.02 * sw]
            lebar = list(pola["panjang"])
        lebar = [x * sw for x in lebar]
        titik = [np.asarray(p, np.float64) for p in titik]
        seg_dir = [_unit(titik[i + 1] - titik[i]) for i in range(len(titik) - 1)]
        normal = []
        for i in range(len(titik)):
            if i == 0:
                dv = seg_dir[0]
            elif i == len(titik) - 1:
                dv = seg_dir[-1]
            else:
                dv = _unit(seg_dir[i - 1] + seg_dir[i])
            normal.append(np.array([-dv[1], dv[0]]))
        panjang = [0.0]
        for i in range(len(titik) - 1):
            panjang.append(panjang[-1] + float(np.linalg.norm(titik[i + 1] - titik[i])))

        # ---- sisi luar & dalam lengan
        cl = _catmull(titik, 7)
        sp = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))])
        sp = sp / max(sp[-1], 1e-6) * panjang[-1]
        lw = np.interp(sp, panjang, lebar)
        tg = np.gradient(cl, axis=0)
        tg = tg / (np.linalg.norm(tg, axis=1, keepdims=True) + 1e-6)
        nm = np.stack([-tg[:, 1], tg[:, 0]], axis=1)
        if float(nm[0] @ luar) < 0:
            nm = -nm
        sisi_luar = cl + nm * (lw / 2)[:, None]
        sisi_dalam = cl - nm * (lw / 2)[:, None]

        # ---- garis luar: ujung bahu -> tonjolan bahu (deltoid) -> sisi luar lengan, dibulatkan
        T = pt(sg * pola["tip"][0], pola["tip"][1])
        pm = 0.5 * (T + sisi_luar[min(3, len(sisi_luar) - 1)]) - d * 0.012 * sw
        luar_garis = _chaikin(np.vstack([T, pm, sisi_luar[1:]]), 2)
        # ---- ujung lengan (sedikit melengkung) + sisi dalam naik ke ketiak
        O, I = sisi_luar[-1], sisi_dalam[-1]
        mid = (O + I) / 2 + tg[-1] * 0.014 * sw
        k2 = int(len(sisi_dalam) * 0.40)
        A = pt(sg * pit_a, PIT_B)
        dalam = _chaikin(np.vstack([sisi_dalam[::-1][:len(sisi_dalam) - k2], A]), 2)
        # ---- jahitan lengan dari ketiak naik ke ujung bahu (sama persis dengan tepi badan)
        atas, it = self._rantai_atas(sg, pola, pit_a)
        jahit = np.array([pt(a, b) for a, b in atas[it:]])[::-1]
        poly = np.vstack([luar_garis, mid[None], dalam, jahit]).astype(np.float32)
        return dict(poly=poly, titik=titik, dir=seg_dir, normal=normal, lebar=lebar,
                    panjang=panjang, jenis=jenis)

    # ------------------------------------------------------------ mask & cahaya
    def _mask(self, poly, h, w, off=(0, 0)):
        m = np.zeros((h, w), np.uint8)
        p = np.round(np.asarray(poly) - np.array(off)).astype(np.int32)
        cv2.fillPoly(m, [p], 255, lineType=cv2.LINE_AA)
        return cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), 0.7)

    def _mask_banyak(self, polys, h, w, off=(0, 0)):
        m = np.zeros((h, w), np.uint8)
        for poly in polys:
            p = np.round(np.asarray(poly) - np.array(off)).astype(np.int32)
            cv2.fillPoly(m, [p], 255, lineType=cv2.LINE_AA)
        return cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), 0.7)

    def _klip_orang(self, seg, badan, sw, h, w):
        """Potong bagian baju yang jatuh di luar siluet orang (latar), tanpa melubangi baju."""
        if seg is None or seg.shape[:2] != (h, w):
            return 1.0
        k = 0.5                                           # kerjakan di setengah ukuran, lalu dibesarkan
        hk, wk = max(2, int(h * k)), max(2, int(w * k))
        orang = (cv2.resize(seg, (wk, hk), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
        r = max(1, int(0.07 * sw * k))
        orang = cv2.dilate(orang, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        poly = np.zeros((hk, wk), np.uint8)
        cv2.fillPoly(poly, [np.round(badan * k).astype(np.int32)], 1)
        if poly.sum() == 0 or (orang & poly).sum() < 0.35 * poly.sum():
            return 1.0                                    # segmentasi tidak bisa dipercaya
        m = cv2.GaussianBlur(orang.astype(np.float32), (0, 0), 0.8)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)

    def _ref_cahaya(self, frame, badan, sw):
        h, w = frame.shape[:2]
        k = 0.25                                          # cahaya itu halus, cukup dihitung kecil
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_RGB2GRAY).astype(np.float32)
        low = cv2.GaussianBlur(gray, (0, 0), max(1.0, sw * 0.06 * k))
        poly = np.zeros(gray.shape, np.uint8)
        cv2.fillPoly(poly, [np.round(badan * k).astype(np.int32)], 1)
        ref = float(low[poly > 0].mean()) if poly.any() else 128.0
        return cv2.resize(low / (ref + 1e-3), (w, h), interpolation=cv2.INTER_LINEAR)

    # ------------------------------------------------------------ tekstur
    def _peta(self, a, b, skala, sw, geser=(0.0, 0.0), putar=False, bahan="utama"):
        """a: posisi lateral (satuan sw), b: posisi sepanjang panel -> peta remap ke ubin."""
        px = max(24, UBIN * skala * sw)
        t = self._ubin_px(bahan, px)
        T = float(t.shape[0])
        satu = UBIN * skala
        tx = (a + geser[0]) / satu * T
        ty = (b + geser[1]) / satu * T
        if putar:
            tx, ty = (tx + ty) * 0.7071, (ty - tx) * 0.7071
        # gelombang segitiga = ubin dicerminkan bolak-balik: tanpa sambungan dan tanpa motif dobel
        mx = np.abs(np.mod(tx, 2 * T) - T).astype(np.float32) * ((T - 1) / T)
        my = np.abs(np.mod(ty, 2 * T) - T).astype(np.float32) * ((T - 1) / T)
        return cv2.remap(t, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _tekstur_lengan(self, X, Y, ln, skala, sw, bahan="utama", putar=False):
        titik, dirs, normal = ln["titik"], ln["dir"], ln["normal"]
        panjang, lebar = ln["panjang"], ln["lebar"]
        b = np.zeros_like(X)
        a = np.zeros_like(X)
        for i in range(len(dirs)):
            rx, ry = X - titik[i][0], Y - titik[i][1]
            ti = rx * dirs[i][0] + ry * dirs[i][1]
            ni = rx * normal[i][0] + ry * normal[i][1]
            if i == 0:
                b, a = panjang[0] + ti, ni
            else:
                lewat = ((X - titik[i][0]) * dirs[i - 1][0] + (Y - titik[i][1]) * dirs[i - 1][1]) > 0
                b = np.where(lewat, panjang[i] + ti, b)
                a = np.where(lewat, ni, a)
        lb = np.interp(b, panjang, lebar)
        setengah = np.maximum(lb / 2, 1.0)
        an = np.clip(a / setengah, -1, 1)
        s = (setengah / sw) * np.arcsin(0.92 * an) / np.arcsin(0.92)
        tex = self._peta(s, b / sw, skala, sw, geser=(0.13, 0.29), putar=putar, bahan=bahan)
        total = panjang[-1]
        sisa = (total - b) / sw
        if ln["jenis"] == PENDEK:
            gelap = 1.0 - 0.12 * _smooth((0.05 - sisa) / 0.02)
        else:
            band = _smooth((0.13 - sisa) / 0.015)          # manset
            garis = _smooth(1 - np.abs(sisa - 0.13) / 0.008)
            gelap = 1.0 - 0.08 * band - 0.18 * garis
        return tex, an, gelap

    def _placket(self, out, pt, sw, hem_b, awal_b, jarak, rad):
        """Garis tengah + kancing. Digambar di kotak kecil saja supaya ringan."""
        h, w = out.shape[:2]
        awal, akhir = pt(0.0, awal_b - 0.15), pt(0.0, hem_b - 0.02)
        x0, x1 = int(min(awal[0], akhir[0])) - 4, int(max(awal[0], akhir[0])) + 5
        y0, y1 = int(min(awal[1], akhir[1])) - 4, int(max(awal[1], akhir[1])) + 5
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        roi = out[y0:y1, x0:x1]
        lay = np.zeros(roi.shape[:2], np.float32)
        tipis = max(1, int(round(sw * 0.008)))
        cv2.line(lay, (int(awal[0]) - x0, int(awal[1]) - y0), (int(akhir[0]) - x0, int(akhir[1]) - y0),
                 1.0, tipis, cv2.LINE_AA)
        roi *= (1.0 - 0.30 * lay)[..., None]
        r = max(2, int(round(rad * sw)))
        b = awal_b
        while b < hem_b - 0.12:
            c = pt(0.0, b)
            cx, cy = int(round(c[0])) - x0, int(round(c[1])) - y0
            for rd, col in ((r + 1, (70, 70, 70)), (r, (238, 238, 230))):
                tmp = np.zeros(roi.shape[:2], np.uint8)
                cv2.circle(tmp, (cx, cy), rd, 255, -1, cv2.LINE_AA)
                al = (tmp.astype(np.float32) / 255.0)[..., None]
                roi[:] = roi * (1 - al) + np.array(col, np.float32) * al
            b += jarak
