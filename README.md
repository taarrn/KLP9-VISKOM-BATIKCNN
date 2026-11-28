# KLP9-VISKOM-BATIKCNN

# Batik Scan

Aplikasi website lokal untuk **mengenali motif batik dari foto kain** dan **mencoba kemeja berpola batik di badan** lewat foto atau kamera. Dikerjakan oleh Kelompok 9 untuk mata kuliah Visi Komputer (UAS).

- **Langkah 1, Kenali motif.** Unggah foto kain atau nyalakan kamera. Model CNN membaca motifnya, menampilkan nama, asal daerah, makna, dan tingkat keyakinan. Satu foto bisa berisi beberapa kain.
- **Langkah 2, Coba baju.** Kain hasil langkah 1 dipasang sebagai kemeja di foto orang atau kamera langsung. Bahu dan lengan mengikuti pose badan, potongannya beda untuk pria dan wanita, dan bisa untuk beberapa orang sekaligus.

## Teknologi

| Bagian | Pakai |
|---|---|
| Klasifikasi motif | MobileNetV2 (transfer learning + fine-tuning), TensorFlow/Keras |
| Deteksi pose badan | MediaPipe Pose Landmarker |
| Pengolahan gambar | OpenCV, NumPy, Pillow |
| Server | Flask (Python) |
| Tampilan | HTML, CSS, JavaScript biasa. Font Crimson Text dan DM Sans dibundel di `static/fonts` |

## Hasil model

Diuji pada 320 gambar (16 per kelas) dari 20 kelas motif.

| Metrik | Nilai |
|---|---|
| Akurasi uji | 92,8% |
| Akurasi seimbang | 92,8% |
| Akurasi validasi terbaik | 94,7% |
| Top-3 accuracy | 97,2% |

Laporan lengkap per kelas ada di `model/laporan.txt`, grafik latih di `model/kurva.png`, dan confusion matrix di `model/confusion_matrix.png`.

**20 motif yang dikenali:** Pintu Aceh, Barong, Merak (Bali), Ondel-ondel, Megamendung, Pring, Dayak, Gajah (Lampung), Mataketeran, Pala, Lumbung, Asmat, Cendrawasih, Tifa, Parang Solo, Lontara, Rumah Minang, Boraspati, Kawung, Parang Yogyakarta.

## Cara menjalankan

Butuh Python 3.10 sampai 3.12 (TensorFlow dan MediaPipe belum cocok dengan versi yang lebih baru).

```bash
pip install -r requirements.txt
python app.py
```

Browser terbuka sendiri di **http://localhost:5050**. Kalau port itu terpakai, aplikasi memilih port berikutnya dan menuliskannya di terminal. Hentikan dengan `Ctrl+C`.

Catatan:

- Folder `model/` harus ada di samping `app.py`. Isinya `batik_model.keras`, `kelas.json`, dan `pose_landmarker_full.task`.
- Kamera di browser hanya jalan lewat `localhost`. Izinkan akses kamera saat diminta.
- Untuk coba baju, bahu sampai pinggul harus terlihat di foto. Foto tegak lurus dari depan memberi hasil terbaik.

## Struktur proyek

```
app.py                server Flask dan semua alamat /api
static/               halaman web: index.html, style.css, app.js, font, pita ikat
inferensi.py          memuat model, membaca motif, mencari beberapa motif dalam satu gambar
tryon.py              memasang kemeja: bentuk bahu dan lengan, beda pria dan wanita, tekstur kain
pose.py               pembungkus MediaPipe untuk foto dan video
kain.py               membersihkan foto kain jadi ubin motif yang bisa diulang
motif_info.py         nama, asal, makna, dan sumber tiap motif
latih.py              melatih model
data_bersih.py        membersihkan dataset: gabung kelas ganda, buang duplikat
evaluasi_lapangan.py  menguji model pada foto lapangan di luar data latih
model/                model terlatih, laporan, dan grafik evaluasi
data/                 data latih
```

## Melatih ulang model

Dataset memakai [Batik Nusantara (Kaggle)](https://www.kaggle.com/datasets/hendryhb/batik-nusantara-batik-indonesia-dataset). Kalau tidak diberi folder lokal, `latih.py` mengunduhnya lewat `kagglehub`.

```bash
python latih.py                                    # unduh dataset, latih, simpan ke model/
python latih.py --dataset "D:/data/batik"          # pakai folder lokal
python latih.py --max-per-class 200 --output model_kandidat
```

Alur latih: gabung kelas ganda, buang gambar yang pikselnya identik, augmentasi saat latih, latih kepala klasifikasi (25 epoch), lalu fine-tuning lapisan atas MobileNetV2 (15 epoch) dengan label smoothing 0,1 dan bobot kelas.

Untuk menguji pada foto lapangan sendiri, siapkan satu subfolder per motif, lalu jalankan `python evaluasi_lapangan.py`. Folder bernama `bukan_batik` atau `unknown` dihitung sebagai input yang seharusnya tidak dikenali.
