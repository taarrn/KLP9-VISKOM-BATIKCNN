"""Latih model: gabungkan kelas ganda, hapus duplikat piksel-identik, augmentasi, dan fine-tuning.

Pakai:  python latih.py
        python latih.py --max-per-class 200 --output model_kandidat
        python latih.py --dataset "D:/data/batik" --max-per-class 200
"""
import argparse
import csv
import json
import os
import random

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import data_bersih as db

SEED = 42
UKURAN = 224
MAKS_PER_KELAS = 200
EPOCH_HEAD = 25
EPOCH_FT = 15
BUKA_LAPISAN = 20
FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
NAMA_SPLIT = {"train", "test", "val", "valid", "validation"}

random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)


def cari_gambar(root_dir):
    per_kelas = {}
    for root, _, files in os.walk(root_dir):
        bagian = os.path.relpath(root, root_dir).split(os.sep)
        split = next((nama.lower() for nama in bagian if nama.lower() in NAMA_SPLIT), None)
        if split in {"valid", "validation"}:
            split = "val"
        for f in sorted(files):
            if f.lower().endswith(EXT):
                label = os.path.basename(root)
                if label.lower() in NAMA_SPLIT:
                    label = os.path.basename(os.path.dirname(root))
                per_kelas.setdefault(label, []).append((os.path.join(root, f), split))
    return per_kelas


def muat_data(root_dir, maks_per_kelas=MAKS_PER_KELAS, acak_split=False):
    if maks_per_kelas < 1:
        raise ValueError("maks_per_kelas harus minimal 1")
    per_kelas = cari_gambar(root_dir)
    assert per_kelas, "Tidak ada gambar ditemukan, cek struktur folder dataset."
    print(f"[1/5] Data ditemukan: {len(per_kelas)} folder kelas.")

    # Gabungkan kelas dengan nama kanonik yang sama.
    peta = db.peta_kelas_kanonik(list(per_kelas))
    gabung = {}
    for lama, daftar in per_kelas.items():
        gabung.setdefault(peta[lama], []).extend(daftar)
        if peta[lama] != lama:
            print(f"  digabung: {lama} -> {peta[lama]}")
    kelas = sorted(gabung)
    print(f"[2/5] Label kelas disatukan: {len(per_kelas)} -> {len(kelas)} kelas.")

    rng = random.Random(SEED)
    rekaman = []
    urutan_split = {"test": 0, "val": 1, "train": 2, None: 3}
    gagal_baca = 0
    for idx, k in enumerate(kelas):
        per_split = {}
        for path, split in gabung[k]:
            per_split.setdefault(split, []).append(path)
        for split in sorted(per_split, key=lambda s: urutan_split.get(s, 4)):
            paths = per_split[split][:]
            rng.shuffle(paths)
            for p in paths[:maks_per_kelas * 2]:
                bgr = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    gagal_baca += 1
                    continue
                gambar = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (UKURAN, UKURAN))
                rekaman.append((gambar, idx, None if acak_split else split, p))
    print(f"[3/5] Gambar valid dimuat: {len(rekaman)}; gagal dibaca: {gagal_baca}.")
    X = np.array([r[0] for r in rekaman], np.uint8)
    y = np.array([r[1] for r in rekaman])
    split_data = np.array([r[2] for r in rekaman], dtype=object)
    jalur = np.array([r[3] for r in rekaman], dtype=object)

    # Keep test images first so exact copies in training are removed, not the held-out test.
    simpan = db.buang_duplikat(X, y)
    print(f"[4/5] Duplikat piksel-identik dibuang: {len(X) - len(simpan)}.")
    X, y = X[simpan], y[simpan]
    split_data, jalur = split_data[simpan], jalur[simpan]

    # Batasi jumlah gambar secara terpisah per kelas dan partisi sumber.
    jumlah_per_grup = {}
    pilih = []
    for i, (label, split) in enumerate(zip(y, split_data)):
        kunci_grup = (int(label), split)
        if jumlah_per_grup.get(kunci_grup, 0) < maks_per_kelas:
            pilih.append(i)
            jumlah_per_grup[kunci_grup] = jumlah_per_grup.get(kunci_grup, 0) + 1
    pilih = np.array(pilih, dtype=int)
    X, y = X[pilih], y[pilih]
    split_data, jalur = split_data[pilih], jalur[pilih]
    print(f"[5/5] Batas {maks_per_kelas} gambar unik per kelas dan partisi sumber diterapkan.")
    print("Data akhir:", X.shape, "| per kelas:", dict(zip(*np.unique(y, return_counts=True))))
    return X, y, kelas, split_data, jalur


def random_resized_crop(gambar, ukuran=UKURAN, skala=(0.65, 1.0), rasio=(0.75, 1.3333333)):
    """Ambil crop acak dengan luas/rasio bervariasi, lalu ubah ke ukuran input model."""
    gambar = tf.cast(gambar, tf.float32)
    bentuk = tf.shape(gambar)
    tinggi, lebar = bentuk[0], bentuk[1]
    luas = tf.cast(tinggi * lebar, tf.float32)
    luas_crop = luas * tf.random.uniform((), skala[0], skala[1])
    rasio_crop = tf.exp(tf.random.uniform((), np.log(rasio[0]), np.log(rasio[1])))
    tinggi_crop = tf.clip_by_value(
        tf.cast(tf.round(tf.sqrt(luas_crop / rasio_crop)), tf.int32), 1, tinggi
    )
    lebar_crop = tf.clip_by_value(
        tf.cast(tf.round(tf.sqrt(luas_crop * rasio_crop)), tf.int32), 1, lebar
    )
    atas = tf.random.uniform((), 0, tinggi - tinggi_crop + 1, dtype=tf.int32)
    kiri = tf.random.uniform((), 0, lebar - lebar_crop + 1, dtype=tf.int32)
    crop = tf.image.crop_to_bounding_box(gambar, atas, kiri, tinggi_crop, lebar_crop)
    return tf.image.resize(crop, (ukuran, ukuran), method="bilinear")


def buat_augmentasi_data():
    """Buat transformasi acak khusus subset latih, bukan validasi atau uji."""
    rotasi = layers.RandomRotation(15 / 360, fill_mode="reflect")
    kecerahan = layers.RandomBrightness(0.15, value_range=(0, 255))
    kontras = layers.RandomContrast(0.20)

    def augmentasi(gambar):
        gambar = random_resized_crop(gambar)
        gambar = tf.image.random_flip_left_right(gambar)
        gambar = tf.image.random_flip_up_down(gambar)
        gambar = rotasi(gambar[None, ...], training=True)[0]
        gambar = kecerahan(gambar[None, ...], training=True)[0]
        gambar = kontras(gambar[None, ...], training=True)[0]
        gambar = tf.image.random_saturation(gambar / 255.0, 0.8, 1.2) * 255.0
        return tf.clip_by_value(gambar, 0.0, 255.0)

    return augmentasi


def buat_dataset_latih(X, Y, y, indeks_latih, bobot, ukuran_batch=32):
    """Dataset latih dengan augmentasi on-the-fly dan bobot kelas per contoh."""
    bobot_sampel = np.asarray([bobot[int(y[i])] for i in indeks_latih], dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices(
        (X[indeks_latih], Y[indeks_latih], bobot_sampel)
    )
    dataset = dataset.shuffle(
        max(1, len(indeks_latih)), seed=SEED, reshuffle_each_iteration=True
    )
    augmentasi = buat_augmentasi_data()
    dataset = dataset.map(
        lambda gambar, label, bobot_item: (augmentasi(gambar), label, bobot_item),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(ukuran_batch).prefetch(tf.data.AUTOTUNE)


def hitung_distribusi_kelas_per_subset(y, kelas, subset):
    """Hitung jumlah contoh tiap kelas di subset latih, validasi, dan uji."""
    return {
        nama: np.bincount(y[indeks], minlength=len(kelas))
        for nama, indeks in subset.items()
    }


def cetak_distribusi_kelas_per_subset(y, kelas, subset):
    distribusi = hitung_distribusi_kelas_per_subset(y, kelas, subset)
    lebar_kelas = max(20, max(len(nama) for nama in kelas))
    print("\nDistribusi kelas per subset (jumlah gambar):")
    print(f"{'Kelas':<{lebar_kelas}} " + " ".join(f"{nama:>10}" for nama in subset))
    for i, nama_kelas in enumerate(kelas):
        print(f"{nama_kelas:<{lebar_kelas}} " +
              " ".join(f"{int(distribusi[nama][i]):>10}" for nama in subset))
    print(f"{'TOTAL':<{lebar_kelas}} " +
          " ".join(f"{int(distribusi[nama].sum()):>10}" for nama in subset))
    return distribusi


def bangun_model(n_kelas):
    basis = MobileNetV2(weights="imagenet", include_top=False, input_shape=(UKURAN, UKURAN, 3))
    basis.trainable = False
    masuk = keras.Input((UKURAN, UKURAN, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(masuk)
    x = basis(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    keluar = layers.Dense(n_kelas, activation="softmax")(x)
    return keras.Model(masuk, keluar), basis


def hitung_metrik_uji(y_benar, probabilitas, kelas):
    """Hitung metrik pada data uji; urutan kelas mengikuti indeks label model."""
    label = np.arange(len(kelas))
    prediksi = np.argmax(probabilitas, axis=1)
    top_k = min(3, len(kelas))
    return {
        "prediksi": prediksi,
        "matriks": confusion_matrix(y_benar, prediksi, labels=label),
        "akurasi": accuracy_score(y_benar, prediksi),
        "akurasi_seimbang": balanced_accuracy_score(y_benar, prediksi),
        "top_k": top_k,
        "akurasi_top_k": top_k_accuracy_score(y_benar, probabilitas, k=top_k, labels=label),
        "laporan": classification_report(
            y_benar, prediksi, labels=label, target_names=kelas, zero_division=0
        ),
    }


def normalisasi_baris_matriks(matriks):
    """Normalisasi per kelas aktual; tiap baris menunjukkan sebaran hasil prediksi."""
    jumlah_baris = matriks.sum(axis=1, keepdims=True)
    return np.divide(
        matriks, jumlah_baris, out=np.zeros_like(matriks, dtype=float), where=jumlah_baris != 0
    )


def normalisasi_kolom_matriks(matriks):
    """Normalisasi per hasil prediksi; tiap kolom menunjukkan kelas aktualnya."""
    jumlah_kolom = matriks.sum(axis=0, keepdims=True)
    return np.divide(
        matriks, jumlah_kolom, out=np.zeros_like(matriks, dtype=float), where=jumlah_kolom != 0
    )


def simpan_matriks_konfusi(matriks, kelas, folder_out):
    """Simpan confusion matrix ternormalisasi per aktual dan per hasil prediksi."""
    per_aktual = normalisasi_baris_matriks(matriks)
    per_prediksi = normalisasi_kolom_matriks(matriks)
    for nama_file, data in (
        ("confusion_matrix.csv", per_aktual),
        ("confusion_matrix_prediksi.csv", per_prediksi),
    ):
        jalur_csv = os.path.join(folder_out, nama_file)
        with open(jalur_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["aktual/prediksi", *kelas])
            for nama, baris in zip(kelas, data):
                writer.writerow([nama, *baris.tolist()])

    lebar = max(14, min(26, len(kelas) * 0.9))
    fig, axes = plt.subplots(1, 2, figsize=(lebar, 7))
    for ax, data, judul in (
        (axes[0], per_aktual, "Dari kelas aktual: sebaran hasil prediksi\n(baris terisi berjumlah 1.0)"),
        (axes[1], per_prediksi, "Dari hasil prediksi: sebaran kelas aktual\n(kolom terisi berjumlah 1.0)"),
    ):
        gambar = ax.imshow(data, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(judul, fontsize=10)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_xticks(np.arange(len(kelas)))
        ax.set_xticklabels(kelas, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(kelas)))
        ax.set_yticklabels(kelas)
        ax.tick_params(axis="both", labelsize=max(6, min(9, 72 // len(kelas))))
        fig.colorbar(gambar, ax=ax, fraction=0.046, pad=0.04, ticks=np.linspace(0.0, 1.0, 6))
        ukuran_font = max(4, min(8, 72 // len(kelas)))
        for i, j in np.ndindex(data.shape):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center",
                    color="white" if data[i, j] > 0.55 else "black", fontsize=ukuran_font)
    fig.suptitle("Confusion Matrix ternormalisasi (rentang 0–1)")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(os.path.join(folder_out, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def simpan_salah_prediksi(y_benar, probabilitas, kelas, jalur_gambar, folder_out):
    """Simpan gambar uji yang salah diprediksi agar mudah diperiksa."""
    prediksi = np.argmax(probabilitas, axis=1)
    jalur_csv = os.path.join(folder_out, "salah_prediksi.csv")
    with open(jalur_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "jalur_gambar", "kelas_aktual", "prediksi",
            "keyakinan_prediksi", "probabilitas_kelas_aktual",
        ])
        for i in np.flatnonzero(prediksi != y_benar):
            writer.writerow([
                jalur_gambar[i],
                kelas[y_benar[i]],
                kelas[prediksi[i]],
                f"{probabilitas[i, prediksi[i]]:.4f}",
                f"{probabilitas[i, y_benar[i]]:.4f}",
            ])
    return jalur_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", help="folder dataset lokal (kalau kosong, unduh lewat kagglehub)")
    ap.add_argument("--max-per-class", type=int, default=MAKS_PER_KELAS,
                    help=f"maksimum gambar unik per kelas dan split (default: {MAKS_PER_KELAS})")
    ap.add_argument("--output", default=FOLDER, help="folder keluaran model (default: model/)")
    ap.add_argument("--bagi-acak", action="store_true",
                    help="abaikan folder train/val/test, bagi acak 70/15/15 per kelas (tanpa gambar kembar)")
    args = ap.parse_args()
    if args.max_per_class < 1:
        ap.error("--max-per-class harus minimal 1")

    if args.dataset:
        path = args.dataset
    else:
        import kagglehub
        path = kagglehub.dataset_download("hendryhb/batik-nusantara-batik-indonesia-dataset")
    print("Dataset:", path)

    X, y, kelas, split_data, jalur_gambar = muat_data(path, args.max_per_class, args.bagi_acak)
    if args.bagi_acak:
        print("Pembagian acak 70% latih / 15% validasi / 15% uji (folder train/val/test diabaikan).")
    idx = np.arange(len(y))
    split_resmi = {"train", "test"}.issubset(set(split_data) - {None})
    if split_resmi:
        pool_latih = idx[np.array([s in {"train", None} for s in split_data])]
        te = idx[split_data == "test"]
        pool_validasi = idx[split_data == "val"]
        if len(pool_validasi):
            tr, va = pool_latih, pool_validasi
        else:
            tr, va = train_test_split(
                pool_latih, test_size=0.15, stratify=y[pool_latih], random_state=SEED
            )
        print("Menggunakan split resmi dataset; data test tidak dicampur ke data latih.")
    else:
        tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
        va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
    print(f"Latih {len(tr)} | Validasi {len(va)} | Uji {len(te)}")
    cetak_distribusi_kelas_per_subset(
        y, kelas, {"Latih": tr, "Validasi": va, "Uji": te}
    )
    print(
        "Augmentasi subset Latih: Random Resized Crop, Horizontal Flip, Vertical Flip, "
        "rotasi ±15°, Color Jitter (kecerahan, kontras, saturasi)."
    )

    n = len(kelas)
    Y = keras.utils.to_categorical(y, n)
    bobot = compute_class_weight("balanced", classes=np.arange(n), y=y[tr])
    bobot = {i: float(b) for i, b in enumerate(bobot)}

    model, basis = bangun_model(n)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
    Xf = X.astype("float32")
    data_latih = buat_dataset_latih(Xf, Y, y, tr, bobot)

    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    cb = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6)]
    h1 = model.fit(data_latih, validation_data=(Xf[va], Y[va]), epochs=EPOCH_HEAD,
                   shuffle=False, callbacks=cb, verbose=2)

    # fine-tuning: buka lapisan atas (BatchNorm tetap beku supaya stabil)
    basis.trainable = True
    for lap in basis.layers[:-BUKA_LAPISAN]:
        lap.trainable = False
    for lap in basis.layers:
        if isinstance(lap, layers.BatchNormalization):
            lap.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(3e-5), loss=loss, metrics=["accuracy"])
    cb2 = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7)]
    h2 = model.fit(data_latih, validation_data=(Xf[va], Y[va]), epochs=EPOCH_FT,
                   shuffle=False, callbacks=cb2, verbose=2)

    probabilitas_validasi = model.predict(Xf[va], batch_size=64, verbose=0)
    probabilitas = model.predict(Xf[te], batch_size=64, verbose=0)
    evaluasi = hitung_metrik_uji(y[te], probabilitas, kelas)
    akurasi_validasi_terbaik = max(
        max(h1.history["val_accuracy"]), max(h2.history["val_accuracy"])
    )
    ringkasan = (
        f"Akurasi uji: {evaluasi['akurasi']:.3f}\n"
        f"Akurasi seimbang: {evaluasi['akurasi_seimbang']:.3f}\n"
        f"Akurasi validasi terbaik: {akurasi_validasi_terbaik:.3f}\n"
        f"Akurasi validasi (model final): "
        f"{accuracy_score(y[va], np.argmax(probabilitas_validasi, axis=1)):.3f}\n"
        f"Top-{evaluasi['top_k']} accuracy: {evaluasi['akurasi_top_k']:.3f}\n"
        f"\nLaporan per kelas (precision, recall, F1-score):\n{evaluasi['laporan']}"
    )
    print(f"\n{ringkasan}")

    folder_out = os.path.abspath(args.output)
    os.makedirs(folder_out, exist_ok=True)
    model.save(os.path.join(folder_out, "batik_model.keras"))
    with open(os.path.join(folder_out, "kelas.json"), "w", encoding="utf-8") as f:
        json.dump(kelas, f, ensure_ascii=False, indent=2)
    with open(os.path.join(folder_out, "laporan.txt"), "w", encoding="utf-8") as f:
        f.write(ringkasan)
    simpan_matriks_konfusi(evaluasi["matriks"], kelas, folder_out)
    jalur_salah_prediksi = simpan_salah_prediksi(
        y[te], probabilitas, kelas, jalur_gambar[te], folder_out
    )

    acc_h = h1.history["accuracy"] + h2.history["accuracy"]
    vacc_h = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    los_h = h1.history["loss"] + h2.history["loss"]
    vlos_h = h1.history["val_loss"] + h2.history["val_loss"]
    b = len(h1.history["accuracy"]) - 0.5
    plt.figure(figsize=(11, 4))
    for i, (a_, b_, jd) in enumerate([(acc_h, vacc_h, "Akurasi"), (los_h, vlos_h, "Loss")]):
        plt.subplot(1, 2, i + 1)
        plt.plot(a_, label="latih"); plt.plot(b_, label="validasi")
        plt.axvline(b, color="gray", ls="--"); plt.title(jd); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(folder_out, "kurva.png"), dpi=130)
    print("Laporan, confusion matrix, kurva, daftar salah prediksi, dan model tersimpan di", folder_out)
    print("Daftar salah prediksi:", jalur_salah_prediksi)


if __name__ == "__main__":
    main()
