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

## Dataset

Sumber: dua dataset dari Kaggle, digabung di folder `data/`.

1. [Batik Nusantara (Batik Indonesia Dataset)](https://www.kaggle.com/datasets/hendryhb/batik-nusantara-batik-indonesia-dataset)
2. [Motif Batik Dataset](https://www.kaggle.com/datasets/buyungsaloka/motif-batik-dataset)


Folder `data/` berisi 2.360 gambar sebelum dibersihkan:

| Bagian | Jumlah gambar |
|---|---|
| Latih (`train`) | 1.760 |
| Validasi (`val`) | 370 |
| Uji (`test`) | 230 |
| **Total** | **2.360** |

`latih.py` menggabungkan folder kelas ganda (yang namanya hanya beda garis bawah, misalnya `JawaBarat_Megamendung` dan `Jawa_Barat_Megamendung`) dan membuang gambar yang pikselnya identik, jadi jumlah akhir yang dipakai model lebih sedikit. Hasilnya 22 kelas: 19 motif daerah dan 3 kelas umum (celup, ceplok, insang). Motif Parang dari Solo dan Yogyakarta digabung jadi satu kelas.

## Hasil model

Diuji pada 315 gambar uji dari 22 kelas. Angka diambil dari `model/laporan.txt`.

| Metrik | Nilai |
|---|---|
| Akurasi uji | 0,876 |
| Akurasi seimbang | 0,862 |
| Macro F1-score | 0,84 |
| Top-3 accuracy | 0,952 |
| Akurasi validasi terbaik | 0,904 |

Laporan lengkap per kelas ada di `model/laporan.txt`, grafik latih di `model/kurva.png`, dan confusion matrix di `model/confusion_matrix.png`.

**22 kelas yang dikenali:** Pintu Aceh, Barong, Merak (Bali), Ondel-ondel, Megamendung, Pring, Dayak, Gajah (Lampung), Mataketeran, Pala, Lumbung, Asmat, Cendrawasih, Tifa, Parang (Solo dan Yogyakarta digabung), Lontara, Rumah Minang, Boraspati, Kawung, serta kelas umum celup, ceplok, dan insang.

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
bagi_ulang.py         membagi ulang data jadi 70/15/15 per kelas
evaluasi_lapangan.py  menguji model pada foto lapangan di luar data latih
model/                model terlatih, laporan, dan grafik evaluasi
data/                 data latih
```

## Melatih ulang model

Taruh dataset di folder `data/` (satu subfolder per kelas). Kalau `--dataset` tidak diisi, `latih.py` mengunduh dataset Batik Nusantara dari Kaggle lewat `kagglehub`, bukan memakai folder `data/`.

```bash
python latih.py --dataset data                     # latih dari folder data/, pakai pembagian folder train/val/test
python latih.py --dataset data --bagi-acak         # abaikan folder, bagi acak 70/15/15 per kelas
python latih.py --dataset data --max-per-class 200 --output model_kandidat
```

Alur latih: gabung kelas ganda, buang gambar yang pikselnya identik, augmentasi saat latih, latih kepala klasifikasi (25 epoch), lalu fine-tuning lapisan atas MobileNetV2 (15 epoch) dengan label smoothing 0,1 dan bobot kelas.

Untuk menguji pada foto lapangan sendiri, siapkan satu subfolder per motif, lalu jalankan `python evaluasi_lapangan.py`. Folder bernama `bukan_batik` atau `unknown` dihitung sebagai input yang seharusnya tidak dikenali.

## Cara kerja singkat

1. **Baca motif.** Gambar dipotong jadi jendela pada beberapa skala. Tiap jendela diklasifikasi, lalu daerah yang yakin (di atas 45%) digabung jadi satu motif per kain.
2. **Siapkan kain.** Tiap motif dibersihkan dan dijadikan ubin yang bisa diulang.
3. **Cari badan.** MediaPipe menemukan bahu, siku, dan pinggul.
4. **Pasang kemeja.** Bentuk baju dihitung dari titik bahu, lalu diisi tekstur kain lengkap dengan bayangan, lipatan, kerah, dan kancing. Pria dapat saku dada, wanita dapat bentuk pinggang dan V-neck lebih dalam.

## Keterbatasan

- Model hanya mengenali 22 kelas. Kain di luar itu bisa salah dikenali, jadi ada ambang keyakinan dan pesan "belum yakin".
- Makna motif diambil dari `motif_info.py`. Beberapa belum punya sumber pasti dan diberi tanda agar dicek ulang. Kelas umum (celup, ceplok, insang) belum punya keterangan asal dan makna, jadi aplikasi hanya menampilkan namanya.
- Coba baju tampak paling baik pada foto depan dengan badan jelas. Pose miring, tangan menutupi badan, atau pakaian tebal bisa mengurangi ketepatan.

## Kelompok 9

| Nama | NPM |
|---|---|
| Hazairin | 2408107010001 |
| Raisa Salsa Nabila | 2408107010007 |
| Thary Nabila Jannatul Rizki | 2408107010009 |
