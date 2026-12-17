# Deteksi Penyakit Daun Tomat (offline Android)

Proyek UAS PCD: model klasifikasi penyakit daun tomat yang dilatih dari anotasi VOC Roboflow dan dijalankan lokal di Android memakai TensorFlow Lite. Foto yang dipilih tetap diproses di perangkat; aplikasi tidak memerlukan koneksi internet saat inferensi.

> APK adalah file Android biasa dan didistribusikan terpisah. Program tidak disamarkan atau disisipkan sebagai executable di dalam gambar.

## Pilihan model

Model yang dipilih adalah **EfficientNetV2B0**, bukan keluarga MobileNet. Versi ini merupakan classifier transfer-learning yang relatif ringkas dan memiliki rasio akurasi/komputasi yang baik untuk target ponsel. Dari daftar model teman, yang paling dekat adalah EfficientNetB0; V2B0 adalah varian berbeda dan dipilih karena cocok untuk klasifikasi gambar serta ekspor TFLite. Model deteksi seperti YOLO/RT-DETR tidak diperlukan untuk keluaran satu kelas penyakit per foto; kotak VOC dipakai untuk mengambil crop daun saat training.

Satu run lokal pada dataset versi 4 (100 crop test) menghasilkan akurasi Keras **68%**, akurasi TFLite **67%**, dan macro-F1 TFLite **0,670**. Ini hasil satu run, bukan jaminan. Notebook menampilkan confusion matrix, distribusi kelas, dan contoh prediksi untuk membantu analisis kesalahan.

## Isi proyek

- `notebooks/train_tomato_efficientnetv2b0.ipynb`: pipeline Colab/local, download dataset Roboflow VOC, training, evaluasi, ekspor TFLite.
- `src/train.py`: logika training yang dipanggil notebook.
- `android/`: aplikasi Android Java yang melakukan inferensi dengan model TFLite terpasang.
- `requirements.txt`: paket Python.

## Training di Google Colab

1. Setelah repository tersedia di GitHub, clone repository ke Colab (`!git clone https://github.com/FebrianAlkadir/UAS-PCD.git`) atau unggah notebook bersama folder `src/`.
2. Pilih **Runtime > Change runtime type > T4 GPU** bila tersedia.
3. Jalankan cell berurutan. Saat diminta, masukkan Roboflow API key di prompt tersembunyi. Jangan menaruh key di cell, file, screenshot, atau commit.
4. Dataset diambil dari workspace `tomato-leaf-diseases-0n4pp`, project `tomato-n9beu`, version `4`, format `voc`.
5. Hasil disimpan di `artifacts/`: `best_model.keras`, `tomato_efficientnetv2b0.tflite`, label, metrik, dan `android_model_bundle.zip`.
6. Notebook menawarkan unduhan ZIP di Colab. ZIP berisi model dan label untuk pemasangan ke aplikasi.

Roboflow key yang pernah ditempel di chat tidak disalin ke source code. Jika key tersebut memang aktif, sebaiknya rotasi/revoke di akun Roboflow dan masukkan key pengganti hanya ke prompt notebook.

## Menyiapkan aplikasi Android

1. Model TFLite hasil training dan `labels.txt` sudah disertakan di `android/app/src/main/assets/`. Jika retraining, ekstrak `android_model_bundle.zip` dan ganti dua file tersebut.
2. Buka folder `android/` dengan Android Studio, sinkronkan Gradle, lalu build APK melalui **Build > Build Bundle(s) / APK(s) > Build APK(s)**.
3. Instal APK di Android. Pilih satu foto daun tomat; prediksi berjalan sepenuhnya offline.

Model terlatih yang dievaluasi berada di assets, sehingga APK dapat dibangun langsung dari clone repository. Ikon memakai ilustrasi daun generik; logo lampiran tidak disertakan.

### Build dari terminal

Dengan Android SDK, JDK 17 atau lebih baru yang didukung Android Gradle Plugin, dan Gradle 8.7:

```powershell
cd android
gradle assembleDebug
```

APK debug muncul di `android/app/build/outputs/apk/debug/app-debug.apk`. APK debug cocok untuk uji/demo; untuk distribusi rilis, buat APK release bertanda tangan dan unggah ke halaman Releases GitHub. Jangan unggah keystore atau password signing ke repository.

## Batasan & interpretasi

- Dataset VOC berisi kotak objek, sehingga training menggunakan crop dari bounding box; aplikasi mengklasifikasikan foto daun yang dipilih, bukan mendeteksi koordinat banyak daun.
- Foto yang ideal menampilkan satu daun dengan jelas dan cukup dekat.
- EfficientNetV2B0 adalah keputusan arsitektur yang sesuai untuk klasifikasi/mobile, bukan jaminan akurasi tertinggi pada dataset ini. Evaluasi test dan inspeksi confusion matrix tetap wajib.
- Bobot `.keras`, TFLite, label, dan bundle Android telah dihasilkan lokal di `artifacts/`. Artefak/dataset dikecualikan dari Git; ZIP bundle dapat digunakan untuk menyiapkan APK.
- Angka satu run ini lebih rendah dari sasaran ideal. Tinjau confusion matrix, contoh prediksi, kualitas crop, dan variasi training sebelum menyebut model siap produksi.
