"""Batik Scan versi website. Jalankan:  python app.py   lalu buka http://localhost:5050

Server ini memakai ulang mesin yang sama dengan versi desktop (inferensi.py, tryon.py, pose.py,
kain.py). Yang baru hanya tampilannya: halaman web di folder static/, yang bicara dengan server
lewat beberapa alamat /api/...

Alur:
  1. /api/deteksi   foto kain -> motif yang ditemukan (nama, asal, makna) + kain dipasang untuk coba baju
  2. /api/live      satu frame kamera -> motif yang ditemukan (tidak disimpan)
  3. /api/foto      foto orang -> kemeja terpasang;  /api/render = gambar ulang foto yang sama
  4. /api/frame     satu frame kamera -> kemeja terpasang (dipanggil terus-menerus)
"""
import base64
import os
import socket
import threading
import time
import webbrowser
from urllib.parse import quote

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from inferensi import SKALA_LIVE
from motif_info import info_untuk
from tryon import PANJANG, PENDEK, PRIA, TryOn, WANITA

FOLDER = os.path.dirname(os.path.abspath(__file__))
AMBANG_YAKIN = 0.45
MAKS_MOTIF = 5
MAKS_SISI_FOTO = 1100        # foto orang diperkecil ke sini supaya coba baju tetap cepat
MAKS_SISI_KAIN = 1280

app = Flask(__name__, static_folder=os.path.join(FOLDER, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024


# ------------------------------------------------------------------ keadaan bersama (satu pengguna, lokal)
class Keadaan:
    def __init__(self, kelas_pengenal=None):
        self.pengenal = None
        self.err_model = ""
        self.model_selesai = False
        self.tryon = TryOn()
        self.kain_info = []                 # [{nama, p, thumb}] untuk kain yang sedang dipakai
        self.foto = None                    # foto orang (RGB)
        self.orang_foto = []
        self.st_foto = ""
        self.maks_foto = None
        self.flag_siap = None
        self.out_terakhir = None            # hasil coba baju terakhir (RGB)
        self.peta_live = None
        self.kunci_try = threading.RLock()
        self.kunci_det = threading.Lock()
        threading.Thread(target=self._muat, args=(kelas_pengenal,), daemon=True).start()

    def _muat(self, kelas_pengenal):
        try:
            if kelas_pengenal is None:
                from inferensi import Pengenal as kelas_pengenal
            self.pengenal = kelas_pengenal()
        except Exception as e:                          # noqa: BLE001
            self.err_model = str(e)
        self.model_selesai = True


S = None


# ------------------------------------------------------------------ pembantu
def galat(pesan, kode=400):
    return jsonify(galat=pesan), kode


def baca_gambar(data, maks_sisi=None):
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if maks_sisi:
        h, w = rgb.shape[:2]
        k = maks_sisi / max(h, w)
        if k < 1:
            rgb = cv2.resize(rgb, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return rgb


def jpeg(rgb, mutu=90):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, mutu])
    return buf.tobytes()


def uri_kecil(rgb, sisi=128):
    h, w = rgb.shape[:2]
    m = min(h, w)
    y0, x0 = (h - m) // 2, (w - m) // 2
    kecil = cv2.resize(rgb[y0:y0 + m, x0:x0 + m], (sisi, sisi), interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(jpeg(kecil, 85)).decode()


def roi_tengah(rgb, fraksi=0.62):
    h, w = rgb.shape[:2]
    s = max(1, int(min(h, w) * fraksi))
    x0, y0 = (w - s) // 2, (h - s) // 2
    return rgb[y0:y0 + s, x0:x0 + s].copy(), (x0, y0, s)


def paket_temuan(t, h, w, dengan_thumb=False):
    """Ubah satu temuan dari pengenal jadi JSON. Kotak dinormalkan 0..1 supaya bebas ukuran layar."""
    info = info_untuk(t["kelas"])
    x0, y0, x1, y1 = t["box"]
    d = dict(
        kelas=t["kelas"],
        nama=info["nama"] if info else t["kelas"],
        asal=info["asal"] if info else "",
        makna=info["makna"] if info else "Belum ada keterangan untuk motif ini.",
        verifikasi=bool(info and info["verifikasi"]),
        sumber_asal=(info or {}).get("sumber_asal", "Belum dicantumkan"),
        sumber_makna=(info or {}).get("sumber_makna", "Belum dicantumkan"),
        p=float(t["p"]),
        top=[dict(nama=(info_untuk(k) or {}).get("nama", k), p=float(p)) for k, p in t["top"]],
        box=[x0 / w, y0 / h, x1 / w, y1 / h],
        luas=float(t.get("luas", 1.0)),
    )
    if dengan_thumb:
        d["thumb"] = uri_kecil(t["crop"])
    return d


def pasang_kain(temuan):
    """Jadikan temuan (berisi 'crop') sebagai kain coba baju. Return daftar info kain."""
    with S.kunci_try:
        ubin = S.tryon.set_kain_banyak([t["crop"] for t in temuan])
        S.out_terakhir = None
        S.kain_info = [dict(nama=(info_untuk(t["kelas"]) or {}).get("nama", t["kelas"]),
                            p=float(t["p"]), thumb=uri_kecil(u, 160))
                       for t, u in zip(temuan, ubin)]
    return S.kain_info


def parameter():
    a = request.args

    def angka(k, awal, lo, hi):
        try:
            return min(hi, max(lo, float(a.get(k, awal))))
        except ValueError:
            return awal
    badan = a.get("badan", PRIA)
    lengan = a.get("lengan", PENDEK)
    return dict(
        badan=badan if badan in (PRIA, WANITA) else PRIA,
        lengan=lengan if lengan in (PENDEK, PANJANG) else PENDEK,
        gabung=a.get("gabung") == "1",
        skala=angka("skala", 1.0, 0.5, 1.6),
        maks=int(angka("maks", 3, 1, 4)),
        bergilir=a.get("bergilir", "1") == "1",
        utama=int(angka("utama", 0, 0, 20)),
    )


def kirim_gambar(rgb, status, n_orang):
    r = Response(jpeg(rgb, 88), mimetype="image/jpeg")
    r.headers["X-Status"] = quote(status)
    r.headers["X-Orang"] = str(n_orang)
    r.headers["X-Pose"] = "siap" if S.tryon.pose.siap else "panduan"
    r.headers["Cache-Control"] = "no-store"
    return r


def gambar_baju(rgb, orang, p):
    return S.tryon.pakai_banyak(rgb, orang, p["skala"], p["lengan"], p["badan"], p["gabung"],
                                p["bergilir"], p["utama"])


@app.after_request
def tanpa_cache(resp):
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


# ------------------------------------------------------------------ halaman
@app.route("/")
def beranda():
    return send_from_directory(os.path.join(FOLDER, "static"), "index.html")


@app.route("/api/status")
def status():
    pose = S.tryon.pose
    if not S.model_selesai:
        model = "memuat"
    else:
        model = "siap" if S.pengenal is not None else "galat"
    return jsonify(model=model, galat=S.err_model, ambang=AMBANG_YAKIN,
                   pose=dict(siap=bool(pose.siap), status=pose.status),
                   kain=S.kain_info, foto=S.foto is not None,
                   jumlah_motif=len(S.pengenal.kelas) if S.pengenal else 0)


# ------------------------------------------------------------------ deteksi motif
def perlu_model():
    if S.pengenal is None:
        if not S.model_selesai:
            return galat("Model masih dimuat. Coba lagi sebentar.", 503)
        return galat(f"Gagal memuat model: {S.err_model}", 500)
    return None


@app.route("/api/deteksi", methods=["POST"])
def deteksi():
    """Foto kain -> motif. Kalau ada yang yakin, otomatis dipasang sebagai kain coba baju."""
    g = perlu_model()
    if g:
        return g
    f = request.files.get("file")
    if f is None:
        return galat("Tidak ada gambar yang dikirim.")
    rgb = baca_gambar(f.read(), MAKS_SISI_KAIN)
    if rgb is None:
        return galat("Gagal membaca gambar. Coba file JPG atau PNG lain.", 415)
    mode = request.form.get("mode", "banyak")
    h, w = rgb.shape[:2]
    with S.kunci_det:
        if mode == "satu":
            roi, (x0, y0, s) = roi_tengah(rgb)
            top = S.pengenal.top(S.pengenal.prob(roi))
            temuan = [dict(kelas=top[0][0], p=top[0][1], top=top, box=(x0, y0, x0 + s, y0 + s),
                           luas=1.0, crop=roi)]
        else:
            temuan, _ = S.pengenal.cari_motif(rgb, maks=MAKS_MOTIF, ambang=AMBANG_YAKIN)
            if not temuan:                                       # tidak ada daerah yang yakin: tebak seluruh gambar
                top = S.pengenal.top(S.pengenal.prob(rgb))
                temuan = [dict(kelas=top[0][0], p=top[0][1], top=top, box=(0, 0, w, h), luas=1.0, crop=rgb)]
    yakin = [t for t in temuan if t["p"] >= AMBANG_YAKIN]
    kain = pasang_kain(yakin) if yakin else S.kain_info
    return jsonify(w=w, h=h, mode=mode, yakin=bool(yakin), kain=kain,
                   temuan=[paket_temuan(t, h, w, True) for t in (yakin or temuan)])


@app.route("/api/live", methods=["POST"])
def deteksi_live():
    """Satu frame kamera. Tidak mengubah kain; dipakai untuk kotak + panel hasil saat kamera menyala."""
    g = perlu_model()
    if g:
        return g
    rgb = baca_gambar(request.get_data(), 640)
    if rgb is None:
        return galat("Frame kamera tidak terbaca.", 415)
    h, w = rgb.shape[:2]
    mode = request.args.get("mode", "banyak")
    with S.kunci_det:
        if mode == "satu":
            roi, (x0, y0, s) = roi_tengah(rgb)
            top = S.pengenal.top(S.pengenal.prob(roi))
            temuan = [dict(kelas=top[0][0], p=top[0][1], top=top, box=(x0, y0, x0 + s, y0 + s), luas=1.0)]
        else:
            temuan, S.peta_live = S.pengenal.cari_motif(rgb, maks=MAKS_MOTIF, ambang=AMBANG_YAKIN,
                                                        skala=SKALA_LIVE, peta_lama=S.peta_live)
    return jsonify(w=w, h=h, mode=mode, temuan=[paket_temuan(t, h, w) for t in temuan])


@app.route("/api/live/reset", methods=["POST"])
def reset_live():
    S.peta_live = None
    return jsonify(ok=True)


@app.route("/api/kain", methods=["POST"])
def kain_upload():
    """Satu atau beberapa foto kain langsung dari halaman coba baju. Tiap file = satu kain."""
    g = perlu_model()
    if g:
        return g
    files = request.files.getlist("file")[:MAKS_MOTIF]
    temuan, ditolak, gagal = [], 0, 0
    with S.kunci_det:
        for f in files:
            rgb = baca_gambar(f.read(), MAKS_SISI_KAIN)
            if rgb is None:
                gagal += 1
                continue
            top = S.pengenal.top(S.pengenal.prob(rgb))
            if top[0][1] < AMBANG_YAKIN:
                ditolak += 1
                continue
            h, w = rgb.shape[:2]
            temuan.append(dict(kelas=top[0][0], p=top[0][1], top=top, box=(0, 0, w, h), luas=1.0, crop=rgb))
    if not temuan:
        pesan = "Gambar tidak terbaca. Coba file JPG atau PNG lain." if gagal and not ditolak else \
            "Motif belum yakin. Kain sebelumnya tetap dipakai. Coba foto lebih dekat dan terang."
        return galat(pesan, 422)
    kain = pasang_kain(temuan)
    catatan = f"{ditolak} gambar dilewati karena belum yakin." if ditolak else ""
    return jsonify(kain=kain, catatan=catatan)


@app.route("/api/padanan", methods=["POST", "DELETE"])
def padanan():
    """Kain kedua untuk lengan + pinggiran bawah (motif gabungan)."""
    with S.kunci_try:
        if not S.tryon.ada_kain:
            return galat("Belum ada kain utama. Pilih kain dulu.", 409)
        if request.method == "DELETE":
            S.tryon.hapus_padanan()
            return jsonify(ok=True)
        f = request.files.get("file")
        rgb = baca_gambar(f.read(), MAKS_SISI_KAIN) if f else None
        if rgb is None:
            return galat("Gagal membaca gambar. Coba file JPG atau PNG lain.", 415)
        ubin = S.tryon.set_padanan(rgb)
        return jsonify(ok=True, thumb=uri_kecil(ubin, 160))


# ------------------------------------------------------------------ coba baju
def analisis_foto(maks):
    S.orang_foto, S.st_foto = S.tryon.analisis(S.foto, video=False, maks=maks)
    S.maks_foto = maks
    S.flag_siap = S.tryon.pose.siap


def render_foto(p):
    with S.kunci_try:
        if S.foto is None:
            return galat("Belum ada foto. Pilih foto orang dulu.", 409)
        if not S.tryon.ada_kain:
            return galat("Belum ada kain. Kenali motif dulu atau pilih foto kain.", 409)
        if S.flag_siap != S.tryon.pose.siap or S.maks_foto != p["maks"]:
            analisis_foto(p["maks"])
        if S.orang_foto:
            out = gambar_baju(S.foto, S.orang_foto, p)
            S.out_terakhir = out
        else:
            out, S.out_terakhir = S.foto, None
        return kirim_gambar(out, S.st_foto, len(S.orang_foto))


@app.route("/api/foto", methods=["POST"])
def foto():
    f = request.files.get("file")
    rgb = baca_gambar(f.read(), MAKS_SISI_FOTO) if f else None
    if rgb is None:
        return galat("Gagal membaca gambar. Coba file JPG atau PNG lain.", 415)
    p = parameter()
    with S.kunci_try:
        if not S.tryon.ada_kain:
            return galat("Belum ada kain. Kenali motif dulu atau pilih foto kain.", 409)
        S.foto = rgb
        analisis_foto(p["maks"])
        return render_foto(p)


@app.route("/api/render", methods=["POST"])
def render():
    return render_foto(parameter())


@app.route("/api/frame", methods=["POST"])
def frame():
    """Satu frame kamera -> kemeja terpasang. Halaman memanggil ini terus selama kamera menyala."""
    rgb = baca_gambar(request.get_data(), 640)
    if rgb is None:
        return galat("Frame kamera tidak terbaca.", 415)
    p = parameter()
    with S.kunci_try:
        if not S.tryon.ada_kain:
            return galat("Belum ada kain. Kenali motif dulu atau pilih foto kain.", 409)
        if request.args.get("baru") == "1":
            S.tryon._prev = []
        orang, status_ = S.tryon.analisis(rgb, video=True, maks=p["maks"])
        out = gambar_baju(rgb, orang, p) if orang else rgb
        S.out_terakhir = out if orang else None
        return kirim_gambar(out, status_, len(orang))


@app.route("/api/foto/hapus", methods=["POST"])
def foto_hapus():
    with S.kunci_try:
        S.foto, S.orang_foto, S.out_terakhir = None, [], None
    return jsonify(ok=True)


@app.route("/api/hasil.png")
def hasil_png():
    with S.kunci_try:
        out = S.out_terakhir
    if out is None:
        return galat("Belum ada hasil untuk disimpan.", 404)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    r = Response(buf.tobytes(), mimetype="image/png")
    r.headers["Content-Disposition"] = 'attachment; filename="coba_kemeja_batik.png"'
    return r


# ------------------------------------------------------------------ jalan
def port_kosong(awal=5050):
    for port in range(awal, awal + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return awal


def mulai(kelas_pengenal=None, buka_browser=True, port=None):
    global S
    S = Keadaan(kelas_pengenal)
    port = port or port_kosong()
    alamat = f"http://localhost:{port}"
    print(f"\n  Batik Scan siap di {alamat}\n  Tekan Ctrl+C untuk berhenti.\n")
    if buka_browser:
        threading.Timer(1.2, lambda: webbrowser.open(alamat)).start()
    try:
        app.run(host="127.0.0.1", port=port, threaded=True, debug=False)
    finally:
        S.tryon.tutup()


if __name__ == "__main__":
    mulai()
