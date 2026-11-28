"""Data cleaning: hapus duplikat piksel-identik tanpa menggabungkan motif yang hanya mirip."""
import hashlib

import numpy as np


def kunci(nama):
    return nama.replace("_", "").replace("-", "").lower()


_ALIAS_MOTIF = {
    "barong": "Bali_Barong",
    "ondelondel": "DKI_Ondel_Ondel",
    "megamendung": "JawaBarat_Megamendung",
    "pring": "JawaTimur_Pring",
    "dayak": "Kalimantan_Dayak",
    "kawung": "Yogyakarta_Kawung",
    "lontara": "SulawesiSelatan_Lontara",
    "mataketeran": "Madura_Mataketeran",
    "cendrawasih": "Papua_Cendrawasih",
    "rumahminang": "SumateraBarat_Rumah_Minang",
    "parang": "Solo_Parang",
    "yogyakartaparang": "Solo_Parang",
}


def peta_kelas_kanonik(daftar_nama):
    """Gabungkan variasi penamaan wilayah/motif ke nama kelas kanonik."""
    grup = {}
    for n in daftar_nama:
        grup.setdefault(kunci(n), []).append(n)
    peta = {}
    for anggota in grup.values():
        kanon = min(anggota, key=lambda s: (s.count("_"), s))
        for n in anggota:
            peta[n] = kanon

    for alias, nama_kanonik in _ALIAS_MOTIF.items():
        if any(kunci(n) == alias for n in daftar_nama):
            kandidat = grup.get(kunci(nama_kanonik), [nama_kanonik])
            kanon = min(kandidat, key=lambda s: (s.count("_"), s))
            for nama in daftar_nama:
                if kunci(nama) == alias:
                    peta[nama] = kanon
    return peta


def buang_duplikat(gambar, label):
    """Buang gambar piksel-identik dalam kelas yang sama.

    Hash dHash grayscale 8x8 mengabaikan warna dan bentuk kecil, sehingga motif
    berbeda bisa ikut terhapus. Hash piksel RGB dipakai agar hanya salinan nyata
    yang dibuang; gambar dengan warna atau tekstur berbeda tetap menjadi data.
    """
    simpan, hash_per_kelas = [], {}
    for i, (im, lb) in enumerate(zip(gambar, label)):
        x = np.ascontiguousarray(im)
        h = hashlib.sha256(np.asarray(x.shape, dtype=np.int64).tobytes() + x.tobytes()).digest()
        ada = hash_per_kelas.setdefault(lb, set())
        if h in ada:
            continue
        ada.add(h)
        simpan.append(i)
    return np.array(simpan, dtype=int)
