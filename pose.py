"""Deteksi titik badan (bahu, siku, pergelangan, pinggul) dengan MediaPipe.

MediaPipe versi baru (>= 0.10.30) sudah menghapus `mp.solutions`, jadi kode lama jatuh ke "mode
panduan" dan baju tidak mengikuti badan. Modul ini memakai API baru (PoseLandmarker) dan tetap
mendukung API lama kalau masih ada.

API baru butuh file model `model/pose_landmarker_full.task`. Kalau belum ada, diunduh otomatis
sekali saja (sekitar 9 MB). Kalau internet mati, unduh manual dari URL_MODEL dan taruh di folder model/."""
import os
import threading
import time
import urllib.request

import cv2
import numpy as np

try:
    import mediapipe as mp
    _ERR_IMPOR = ""
except Exception as e:             # tidak terpasang / rusak
    mp = None
    _ERR_IMPOR = str(e)

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
NAMA_MODEL = "pose_landmarker_full.task"
URL_MODEL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/latest/pose_landmarker_full.task")

# indeks landmark MediaPipe
_BAHU, _SIKU, _TANGAN, _PINGGUL = (11, 12), (13, 14), (15, 16), (23, 24)


class Pose:
    def __init__(self):
        self.jalur = os.path.join(FOLDER, NAMA_MODEL)
        self.backend = None
        self._status = ""
        self._mengunduh = False
        self._obj = {}
        self._ts = 0
        if mp is None:
            self._status = "mediapipe belum terpasang (pip install mediapipe)."
        elif hasattr(mp, "solutions"):
            self.backend = "solutions"
        else:
            self.backend = "tasks"
            if not os.path.exists(self.jalur):
                self._mengunduh = True
                self._status = "Mengunduh model pose, sekitar 9 MB..."
                threading.Thread(target=self._unduh, daemon=True).start()

    # ---------------- status ----------------
    @property
    def siap(self):
        if self.backend == "solutions":
            return True
        return self.backend == "tasks" and not self._mengunduh and os.path.exists(self.jalur)

    @property
    def status(self):
        return self._status or ("Model pose siap." if self.siap else "Model pose belum siap.")

    def _unduh(self):
        tmp = self.jalur + ".tmp"
        galat = None
        try:
            os.makedirs(FOLDER, exist_ok=True)
            for coba in range(3):
                try:
                    req = urllib.request.Request(URL_MODEL, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=30) as r, open(tmp, "wb") as f:
                        total = int(r.headers.get("Content-Length") or 0)
                        dapat = 0
                        while True:
                            blok = r.read(65536)
                            if not blok:
                                break
                            f.write(blok)
                            dapat += len(blok)
                            self._status = (f"Mengunduh model pose... {dapat / 1e6:.1f} dari {total / 1e6:.1f} MB"
                                            if total else f"Mengunduh model pose... {dapat / 1e6:.1f} MB")
                    if os.path.getsize(tmp) < 1_000_000:
                        raise IOError("file unduhan tidak lengkap")
                    os.replace(tmp, self.jalur)
                    self._status = ""
                    galat = None
                    break
                except Exception as e:
                    galat = e
                    self._status = f"Unduhan gagal, mencoba lagi ({coba + 1}/3)..."
                    time.sleep(2)
            if galat is not None:
                self._status = (f"Model pose gagal diunduh ({galat}). Unduh manual dari {URL_MODEL} "
                                f"dan simpan di folder model/ dengan nama {NAMA_MODEL}, lalu buka ulang app.")
        finally:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            self._mengunduh = False

    # ---------------- deteksi ----------------
    def _buat(self, video):
        if self.backend == "solutions":
            return mp.solutions.pose.Pose(
                static_image_mode=not video, model_complexity=1,
                enable_segmentation=True, smooth_segmentation=video,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        with open(self.jalur, "rb") as f:            # lewat buffer: aman untuk path ber-spasi/non-ASCII
            data = f.read()
        opsi = vision.PoseLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_buffer=data),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_poses=1, output_segmentation_masks=True,
            min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        return vision.PoseLandmarker.create_from_options(opsi)

    def _satu(self, rgb, video):
        """Satu putaran deteksi. rgb lebarnya HARUS kelipatan 4 (lihat deteksi_banyak).
        Return (landmark [(x, y, vis)], seg float32 HxW atau None), atau None kalau tidak ada orang."""
        if video not in self._obj:
            self._obj[video] = self._buat(video)
        o = self._obj[video]
        if self.backend == "solutions":
            res = o.process(rgb)
            if not res.pose_landmarks:
                return None
            lm = [(p.x, p.y, p.visibility) for p in res.pose_landmarks.landmark]
            seg = res.segmentation_mask
        else:
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            if video:
                self._ts = max(self._ts + 1, int(time.monotonic() * 1000))
                res = o.detect_for_video(img, self._ts)
            else:
                res = o.detect(img)
            if not res.pose_landmarks:
                return None
            lm = [(p.x, p.y, p.visibility if p.visibility is not None else 1.0) for p in res.pose_landmarks[0]]
            seg = res.segmentation_masks[0].numpy_view() if res.segmentation_masks else None
        if seg is not None:
            seg = np.array(seg, dtype=np.float32)
            if seg.ndim == 3:
                seg = seg[..., 0]
        return lm, seg

    @staticmethod
    def _ke_titik(lm, w, h):
        def titik(i):
            x, y, v = lm[i]
            return np.array([x * w, y * h]), float(v)

        kiri_dulu = lm[_BAHU[0]][0] < lm[_BAHU[1]][0]    # landmark 11 = bahu kiri orang
        a, b = (0, 1) if kiri_dulu else (1, 0)
        out = {}
        for nama, pasang in (("S", _BAHU), ("E", _SIKU), ("W", _TANGAN), ("H", _PINGGUL)):
            out[nama + "1"] = titik(pasang[a])
            out[nama + "2"] = titik(pasang[b])
        return out

    @staticmethod
    def _masuk_akal(t, seg, w, h, ketat):
        """Buang tebakan palsu: bahu di luar gambar, terlalu kecil, garis bahu tegak, atau
        siluet orang tidak ada di bawah bahu. Dipakai ketat untuk orang kedua dan seterusnya."""
        s1, v1 = t["S1"]
        s2, v2 = t["S2"]
        if min(v1, v2) < (0.5 if ketat else 0.4):
            return False
        for p in (s1, s2):
            if not (-0.03 * w <= p[0] <= 1.03 * w and -0.02 * h <= p[1] <= 1.0 * h):
                return False
        sw = float(np.linalg.norm(s2 - s1))
        if sw < 0.05 * min(h, w):
            return False
        dx, dy = abs(s2[0] - s1[0]), abs(s2[1] - s1[1])
        if dx < 0.6 * dy:
            return False
        if ketat and seg is not None and seg.shape[:2] == (h, w):
            M = (s1 + s2) / 2
            ada = 0
            for b in (0.15, 0.40):
                x, y = int(round(M[0])), int(round(M[1] + b * sw))
                if 0 <= x < w and 0 <= y < h and seg[y, x] > 0.5:
                    ada += 1
            if ada == 0:
                return False
        return True

    def deteksi_banyak(self, rgb, video=False, maks=1):
        """rgb uint8 HxWx3. Return daftar (titik, seg), satu per orang, paling banyak `maks`.
        titik: dict kunci S1,S2 (bahu), E1,E2 (siku), W1,W2 (pergelangan), H1,H2 (pinggul);
        angka 1 = sisi kiri di layar, 2 = sisi kanan. Nilai = (array [x, y] piksel, visibilitas).
        seg: topeng siluet orang itu saja (HxW) atau None.

        MediaPipe sendiri biasanya hanya mengembalikan satu orang walau num_poses > 1, jadi orang
        yang sudah ketemu ditutup abu-abu lalu gambar dideteksi lagi untuk orang berikutnya.
        Gambar dilebarkan ke kelipatan 4 piksel: lebar lain membuat MediaPipe mematikan Python
        (galat 'ChannelSize') saat topeng siluet dibaca."""
        if not self.siap:
            return []
        h, w = rgb.shape[:2]
        w4 = (w + 3) // 4 * 4
        cur = cv2.resize(rgb, (w4, h), interpolation=cv2.INTER_LINEAR) if w4 != w else rgb.copy()
        cur = np.ascontiguousarray(cur)
        hasil = []
        percobaan = 0
        while len(hasil) < maks and percobaan < maks + 2:
            r = self._satu(cur, video and percobaan == 0)
            percobaan += 1
            if r is None:
                break
            lm, seg = r
            if seg is not None and seg.shape[:2] != (h, w):
                seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_LINEAR)
            t = self._ke_titik(lm, w, h)
            if self._masuk_akal(t, seg, w, h, ketat=bool(hasil)):
                hasil.append((t, seg))
            if maks == 1:
                break
            if seg is not None:                          # tutup orang ini, cari orang berikutnya
                m = cv2.dilate((seg > 0.4).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
                m = cv2.resize(m.astype(np.uint8), (w4, h), interpolation=cv2.INTER_NEAREST) > 0 if w4 != w else m
                cur[m] = (127, 127, 127)
            else:
                break
        return hasil

    def deteksi(self, rgb, video=False):
        """Satu orang saja (kompatibel dengan kode lama). Return (titik, seg) atau None."""
        h = self.deteksi_banyak(rgb, video, 1)
        return h[0] if h else None

    def tutup(self):
        for o in self._obj.values():
            try:
                o.close()
            except Exception:
                pass
        self._obj = {}
