"""Classify a potato leaf image as early blight, late blight or healthy.

Usage:
    python predict.py path/to/leaf.jpg [more images ...]
"""
import argparse
import sys

import numpy as np
import keras
from keras.applications.mobilenet_v2 import preprocess_input  # noqa: F401  (needed by the Lambda layer)

MODEL_PATH = "model/potato_mobilenetv2_98_72.keras"
IMG_SIZE = (224, 224)
# Same order as image_dataset_from_directory (alphabetical folder names)
CLASS_NAMES = ["Early blight", "Healthy", "Late blight"]


def load_model(path=MODEL_PATH):
    # The model contains a Lambda(preprocess_input) layer, so Keras needs
    # safe_mode=False to deserialize it. Only load model files you trust.
    return keras.models.load_model(
        path,
        safe_mode=False,
        custom_objects={"preprocess_input": preprocess_input},
    )


def predict(model, image_path):
    img = keras.utils.load_img(image_path, target_size=IMG_SIZE)
    # Raw 0-255 pixels: the model does its own MobileNetV2 preprocessing.
    x = np.expand_dims(keras.utils.img_to_array(img), axis=0)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx]), probs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="+", help="Image file(s) to classify")
    parser.add_argument("--model", default=MODEL_PATH, help="Path to .keras model")
    args = parser.parse_args()

    model = load_model(args.model)
    for path in args.images:
        try:
            label, conf, probs = predict(model, path)
        except Exception as e:  # keep going on bad files
            print(f"{path}: error - {e}", file=sys.stderr)
            continue
        detail = ", ".join(f"{n}: {p:.1%}" for n, p in zip(CLASS_NAMES, probs))
        print(f"{path}: {label} ({conf:.1%})  [{detail}]")


if __name__ == "__main__":
    main()
