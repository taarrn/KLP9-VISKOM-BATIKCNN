"""Membersihkan hasil scan kain supaya enak dipakai sebagai tekstur baju.

Masalah scan kain asli: pinggir kena latar, cahaya tidak rata (ada sisi gelap/terang), noise
kamera, dan kurang tajam. Semua itu bikin baju terlihat burik di badan. Fungsi bersihkan()
mengurus keempatnya dan mengembalikan satu
ubin persegi. Pengulangan tanpa sambungan dibuat saat dipasang (ubin dicerminkan),
bukan lewat cross-fade, karena cross-fade bikin motif dobel/ghosting."""
import cv2
import numpy as np

UKURAN = 512


def _ratakan_cahaya(x):
    """Buang gradasi cahaya besar (pojok gelap, kilau) tanpa menghapus detail motif."""
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    latar = cv2.GaussianBlur(L, (0, 0), UKURAN * 0.16)
    lab[..., 0] = np.clip(L - 0.9 * (latar - latar.mean()), 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _atur_kontras(x):
    """Tarik kontras pelan-pelan (percentile 1-99) dan segarkan warna sedikit."""
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    lo, hi = np.percentile(L, (1, 99))
    if hi - lo > 20:
        tarik = np.clip((L - lo) / (hi - lo), 0, 1) * 255
        lab[..., 0] = 0.7 * tarik + 0.3 * L
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 1.08
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _denoise(x):
    try:
        return cv2.fastNlMeansDenoisingColored(x, None, 3, 3, 5, 15)
    except Exception:
        return cv2.bilateralFilter(x, 7, 30, 5)


def _tajamkan(x, jumlah=0.45):
    blur = cv2.GaussianBlur(x, (0, 0), 1.2)
    return cv2.addWeighted(x, 1 + jumlah, blur, -jumlah, 0)


def bersihkan(rgb):
    """rgb: citra kain apa pun (foto/scan/kamera). Return ubin UKURAN x UKURAN RGB uint8."""
    h, w = rgb.shape[:2]
    s = max(32, int(min(h, w) * 0.88))                 # buang pinggir yang sering kena latar
    y0, x0 = (h - s) // 2, (w - s) // 2
    x = rgb[y0:y0 + s, x0:x0 + s]
    x = cv2.resize(x, (UKURAN, UKURAN), interpolation=cv2.INTER_AREA if s > UKURAN else cv2.INTER_CUBIC)
    x = _ratakan_cahaya(x)
    x = _denoise(x)
    x = _atur_kontras(x)
    x = _tajamkan(x)
    return x
