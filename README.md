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
