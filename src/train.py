from __future__ import annotations

import json
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter
from getpass import getpass
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from roboflow import Roboflow
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight


WORKSPACE = "tomato-leaf-diseases-0n4pp"
PROJECT = "tomato-n9beu"
VERSION = 4
IMAGE_SIZE = 224
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
HEAD_EPOCHS = int(os.environ.get("HEAD_EPOCHS", "8"))
FINE_TUNE_EPOCHS = int(os.environ.get("FINE_TUNE_EPOCHS", "8"))
SEED = 42


def _find_split(dataset_root: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        candidate = dataset_root / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"VOC split not found under {dataset_root}; tried: {', '.join(names)}"
    )


def _image_for_annotation(annotation: Path, filename: str) -> Path:
    declared = annotation.parent / filename
    if declared.is_file():
        return declared
    matches = [
        path
        for suffix in (".jpg", ".jpeg", ".png", ".bmp")
        if (path := annotation.with_suffix(suffix)).is_file()
    ]
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Image '{filename}' referenced by {annotation} was not found"
    )


def _collect_classes(split_dirs: dict[str, Path]) -> list[str]:
    labels: set[str] = set()
    for split_dir in split_dirs.values():
        for xml_path in split_dir.rglob("*.xml"):
            root = ET.parse(xml_path).getroot()
            labels.update(
                node.findtext("name", "").strip()
                for node in root.findall("object")
                if node.findtext("name", "").strip()
            )
    classes = sorted(labels)
    if len(classes) < 2:
        raise ValueError(f"Expected at least two annotated classes; found {classes}")
    return classes


def _write_crops(
    split_dirs: dict[str, Path],
    classes: list[str],
    crop_root: Path,
) -> dict[str, Counter[int]]:
    class_to_id = {name: index for index, name in enumerate(classes)}
    class_dirs = [f"class_{index:03d}" for index in range(len(classes))]
    crop_counts: dict[str, Counter[int]] = {}

    for split, split_dir in split_dirs.items():
        counts: Counter[int] = Counter()
        xml_files = sorted(split_dir.rglob("*.xml"))
        if not xml_files:
            raise FileNotFoundError(f"No VOC XML annotations found in {split_dir}")

        for xml_path in xml_files:
            root = ET.parse(xml_path).getroot()
            filename = root.findtext("filename", "").strip()
            if not filename:
                filename = xml_path.stem
            image_path = _image_for_annotation(xml_path, filename)
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                width, height = image.size
                for index, obj in enumerate(root.findall("object")):
                    name = obj.findtext("name", "").strip()
                    if name not in class_to_id:
                        continue
                    box = obj.find("bndbox")
                    if box is None:
                        continue
                    try:
                        left = max(0, int(float(box.findtext("xmin", "0"))) - 1)
                        top = max(0, int(float(box.findtext("ymin", "0"))) - 1)
                        right = min(width, int(float(box.findtext("xmax", "0"))))
                        bottom = min(height, int(float(box.findtext("ymax", "0"))))
                    except ValueError:
                        continue
                    if right <= left or bottom <= top:
                        continue

                    class_id = class_to_id[name]
                    target_dir = crop_root / split / class_dirs[class_id]
                    target_dir.mkdir(parents=True, exist_ok=True)
                    crop = image.crop((left, top, right, bottom))
                    crop.save(target_dir / f"{xml_path.stem}_{index:03d}.jpg", quality=95)
                    counts[class_id] += 1
        crop_counts[split] = counts

    missing_train = [
        classes[index]
        for index in range(len(classes))
        if crop_counts["train"][index] == 0
    ]
    if missing_train:
        raise ValueError(f"Classes missing from training split: {missing_train}")
    return crop_counts


def _make_dataset(
    crop_root: Path,
    split: str,
    class_dirs: list[str],
    shuffle: bool,
) -> tf.data.Dataset:
    split_root = crop_root / split
    for class_dir in class_dirs:
        (split_root / class_dir).mkdir(parents=True, exist_ok=True)
    dataset = tf.keras.utils.image_dataset_from_directory(
        split_root,
        class_names=class_dirs,
        labels="inferred",
        label_mode="int",
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED,
    )
    return dataset.prefetch(tf.data.AUTOTUNE)


def _get_api_key() -> str:
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if api_key:
        return api_key
    return getpass("Roboflow API key (input hidden; not saved): ").strip()


def _build_model(num_classes: int) -> tuple[tf.keras.Model, tf.keras.Model]:
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )
    backbone = tf.keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_preprocessing=True,
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="image")
    x = augmentation(inputs)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="tomato_efficientnetv2b0"), backbone


def _evaluate_tflite(model_path: Path, test_ds: tf.data.Dataset) -> tuple[list[int], list[int]]:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    predictions: list[int] = []
    targets: list[int] = []
    for images, labels in test_ds:
        for image, label in zip(images, labels):
            batch = image.numpy()[np.newaxis, ...].astype(np.float32)
            interpreter.set_tensor(input_info["index"], batch)
            interpreter.invoke()
            predictions.append(int(np.argmax(interpreter.get_tensor(output_info["index"])[0])))
            targets.append(int(label.numpy()))
    return targets, predictions


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    print(f"TensorFlow: {tf.__version__}; GPU devices: {tf.config.list_physical_devices('GPU')}")

    api_key = _get_api_key()
    if not api_key:
        raise ValueError("A Roboflow API key is required to download this dataset.")

    project = Roboflow(api_key=api_key).workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(VERSION).download("voc")
    dataset_root = Path(dataset.location).resolve()
    split_dirs = {
        "train": _find_split(dataset_root, ("train",)),
        "valid": _find_split(dataset_root, ("valid", "val", "validation")),
        "test": _find_split(dataset_root, ("test",)),
    }

    classes = _collect_classes(split_dirs)
    output_root = Path(os.environ.get("OUTPUT_DIR", "artifacts")).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    crop_root = output_root / "voc_crops"
    counts = _write_crops(split_dirs, classes, crop_root)
    class_dirs = [f"class_{index:03d}" for index in range(len(classes))]

    print("Classes:", classes)
    print("Cropped object counts:", {
        split: {classes[index]: counts[split][index] for index in range(len(classes))}
        for split in counts
    })

    train_ds = _make_dataset(crop_root, "train", class_dirs, shuffle=True)
    valid_ds = _make_dataset(crop_root, "valid", class_dirs, shuffle=False)
    test_ds = _make_dataset(crop_root, "test", class_dirs, shuffle=False)

    train_labels = np.concatenate([labels.numpy() for _, labels in train_ds])
    class_ids = np.arange(len(classes))
    weights = compute_class_weight(
        class_weight="balanced",
        classes=class_ids,
        y=train_labels,
    )
    class_weights = {int(index): float(weight) for index, weight in zip(class_ids, weights)}

    model, backbone = _build_model(len(classes))
    checkpoint_path = output_root / "best_model.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            mode="max",
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.25,
            patience=2,
            min_lr=1e-7,
        ),
    ]
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=HEAD_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=FINE_TUNE_EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    best_model = tf.keras.models.load_model(checkpoint_path)
    _, test_accuracy = best_model.evaluate(test_ds, verbose=0)
    keras_targets: list[int] = []
    keras_predictions: list[int] = []
    for images, labels in test_ds:
        probabilities = best_model.predict(images, verbose=0)
        keras_predictions.extend(np.argmax(probabilities, axis=1).tolist())
        keras_targets.extend(labels.numpy().tolist())

    print("Keras test accuracy:", accuracy_score(keras_targets, keras_predictions))
    print("Keras test macro F1:", f1_score(keras_targets, keras_predictions, average="macro"))
    print(classification_report(
        keras_targets,
        keras_predictions,
        labels=class_ids.tolist(),
        target_names=classes,
        zero_division=0,
    ))

    @tf.function(input_signature=[
        tf.TensorSpec((1, IMAGE_SIZE, IMAGE_SIZE, 3), tf.float32, name="image")
    ])
    def serving(image: tf.Tensor) -> tf.Tensor:
        return best_model(image, training=False)

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [serving.get_concrete_function()],
        best_model,
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_path = output_root / "tomato_efficientnetv2b0.tflite"
    tflite_path.write_bytes(converter.convert())
    tflite_targets, tflite_predictions = _evaluate_tflite(tflite_path, test_ds)

    metrics = {
        "architecture": "EfficientNetV2B0",
        "input_size": IMAGE_SIZE,
        "class_names": classes,
        "test_accuracy_keras": float(test_accuracy),
        "test_accuracy_tflite": float(accuracy_score(tflite_targets, tflite_predictions)),
        "test_macro_f1_tflite": float(
            f1_score(tflite_targets, tflite_predictions, average="macro")
        ),
        "test_confusion_matrix_tflite": confusion_matrix(
            tflite_targets,
            tflite_predictions,
            labels=class_ids.tolist(),
        ).tolist(),
        "object_counts": {
            split: {classes[index]: counts[split][index] for index in range(len(classes))}
            for split in counts
        },
        "roboflow_version": VERSION,
    }
    (output_root / "labels.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_root / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_root / "labels.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

    import zipfile

    bundle_path = output_root / "android_model_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(tflite_path, "model.tflite")
        bundle.write(output_root / "labels.txt", "labels.txt")
        bundle.write(output_root / "labels.json", "labels.json")
        bundle.write(output_root / "metrics.json", "metrics.json")

    print(f"TFLite model: {tflite_path} ({tflite_path.stat().st_size / 1_000_000:.1f} MB)")
    print(f"Android bundle: {bundle_path}")
    print("TFLite test accuracy:", metrics["test_accuracy_tflite"])
    print("TFLite test macro F1:", metrics["test_macro_f1_tflite"])

    try:
        from google.colab import files

        files.download(str(bundle_path))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
