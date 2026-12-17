model.tflite and labels.txt are the trained offline inference assets.

To retrain, replace these files with model.tflite and labels.txt from
artifacts/android_model_bundle.zip, then rebuild the APK. The TFLite model was
evaluated on the Roboflow version 4 test split; see the project README for the
recorded run metrics. A fresh training run also writes metrics.json to artifacts.
