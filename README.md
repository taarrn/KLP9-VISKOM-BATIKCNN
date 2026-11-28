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
