"""Evaluasi model pada foto lapangan yang terpisah dari data latih.

Struktur folder: satu subfolder per motif, dan opsional folder bukan_batik/unknown.
Folder yang namanya tidak cocok dengan label model dihitung sebagai input tak dikenal.
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np

import data_bersih as db
from inferensi import FOLDER, Pengenal

UNKNOWN = "__belum_yakin__"
UNKNOWN_NAMES = {db.kunci(n) for n in (
    "bukan_batik", "non_batik", "unknown", "tidak_dikenal", "lainnya"
)}
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_THRESHOLDS = (0.35, 0.45, 0.55, 0.65, 0.75)


def prediksi_dengan_ambang(prob, kelas, ambang):
    """Kembalikan kelas teratas, atau UNKNOWN bila keyakinan di bawah ambang."""
    p = np.asarray(prob, dtype=np.float64).reshape(-1)
    if p.size != len(kelas) or p.size == 0:
        raise ValueError("Jumlah probabilitas harus sama dengan jumlah kelas dan tidak boleh kosong")
    if not 0.0 <= float(ambang) <= 1.0:
        raise ValueError("ambang harus di antara 0 dan 1")
    if not np.all(np.isfinite(p)):
        return UNKNOWN
    i = int(np.argmax(p))
    return kelas[i] if p[i] >= ambang else UNKNOWN


def hitung_metrik(y_benar, y_pred, kelas):
    """Hitung akurasi kelas dikenal, coverage, akurasi prediksi diterima, dan penolakan unknown."""
    if len(y_benar) != len(y_pred):
        raise ValueError("Jumlah label benar dan prediksi harus sama")
    known = [i for i, y in enumerate(y_benar) if y in kelas]
    unknown = [i for i, y in enumerate(y_benar) if y not in kelas]
    diterima = [i for i in known if y_pred[i] != UNKNOWN]
    benar_diterima = sum(y_pred[i] == y_benar[i] for i in diterima)
    benar_total = sum(y_pred[i] == y_benar[i] for i in range(len(y_benar)))
    return {
        "jumlah": len(y_benar),
        "overall_accuracy": benar_total / len(y_benar) if y_benar else None,
        "known_accuracy": sum(y_pred[i] == y_benar[i] for i in known) / len(known) if known else None,
        "known_coverage": len(diterima) / len(known) if known else None,
        "accepted_accuracy": benar_diterima / len(diterima) if diterima else None,
        "unknown_rejection": sum(y_pred[i] == UNKNOWN for i in unknown) / len(unknown) if unknown else None,
        "unknown_count": len(unknown),
        "known_count": len(known),
    }


def kumpulkan_foto(root, kelas_model):
    """Temukan gambar uji di subfolder kelas; kelas yang tak dikenal dianggap UNKNOWN."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder uji tidak ditemukan: {root}")
    kelas_map = {db.kunci(k): k for k in kelas_model}
    sampel = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        kunci = db.kunci(folder.name)
        label = UNKNOWN if kunci in UNKNOWN_NAMES else kelas_map.get(kunci, UNKNOWN)
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in EXT:
                sampel.append((path, label))
    if not sampel:
        raise ValueError("Tidak ada JPG/PNG di subfolder folder uji")
    return sampel


def muat_probabilitas(root, pengenal):
    """Muat foto, jalankan model, dan pulangkan label asli serta vektor probabilitas."""
    sampel = kumpulkan_foto(root, pengenal.kelas)
    y_benar, probabilitas, gagal = [], [], []
    for path, label in sampel:
        bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            gagal.append(str(path))
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        y_benar.append(label)
        probabilitas.append(pengenal.prob(rgb))
    if not probabilitas:
        raise ValueError("Semua gambar uji gagal dibaca")
    return y_benar, probabilitas, gagal


def ringkas_ambang(y_benar, probabilitas, kelas, ambang):
    pred = [prediksi_dengan_ambang(p, kelas, ambang) for p in probabilitas]
    return hitung_metrik(y_benar, pred, kelas)


def _fmt(nilai):
    return "n/a" if nilai is None else f"{nilai * 100:.1f}%"


def main():
    ap = argparse.ArgumentParser(description="Uji model pada foto batik/bukan batik yang belum dipakai melatih.")
    ap.add_argument("--dataset", required=True, help="folder berisi subfolder per motif dan opsional bukan_batik/")
    ap.add_argument("--model-folder", default=FOLDER, help="folder model, misalnya model_candidate_200")
    ap.add_argument("--thresholds", nargs="+", type=float, default=DEFAULT_THRESHOLDS,
                    help="ambang keyakinan yang dibandingkan (default: 0.35 0.45 0.55 0.65 0.75)")
    ap.add_argument("--output", default="evaluasi_lapangan.txt", help="simpan tabel hasil ke file ini")
    args = ap.parse_args()
    if any(t < 0 or t > 1 for t in args.thresholds):
        ap.error("semua threshold harus di antara 0 dan 1")

    pengenal = Pengenal(args.model_folder)
    y_benar, probabilitas, gagal = muat_probabilitas(args.dataset, pengenal)
    lines = [f"Model: {os.path.abspath(args.model_folder)}",
             f"Foto terbaca: {len(y_benar)} | known: {sum(y in pengenal.kelas for y in y_benar)} | unknown: {sum(y not in pengenal.kelas for y in y_benar)}"]
    if gagal:
        lines.append(f"Gagal dibaca: {len(gagal)}")
    lines.append("threshold | known acc | coverage | accepted acc | unknown reject | overall")
    for t in args.thresholds:
        m = ringkas_ambang(y_benar, probabilitas, pengenal.kelas, t)
        lines.append(f"{t:.2f} | {_fmt(m['known_accuracy'])} | {_fmt(m['known_coverage'])} | "
                     f"{_fmt(m['accepted_accuracy'])} | {_fmt(m['unknown_rejection'])} | {_fmt(m['overall_accuracy'])}")
    teks = "\n".join(lines)
    print(teks)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(teks + "\n", encoding="utf-8")
    print("Laporan:", out.resolve())


if __name__ == "__main__":
    main()
