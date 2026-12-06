# Potato Blight Detection with MobileNetV2

A lightweight image classifier that identifies **early blight**, **late blight** and **healthy** potato leaves. Built with transfer learning on MobileNetV2, so it is small enough for edge devices such as a Raspberry Pi or Jetson Nano.

**Test accuracy: 98.72%** (232 / 235 images)

## Classes

| Class | Cause | Visual signs |
|---|---|---|
| Early blight | *Alternaria solani* (fungus) | Dark concentric "bullseye" rings |
| Late blight | *Phytophthora infestans* (oomycete) | Large, irregular water-soaked spots with pale margins |
| Healthy | — | Unblemished foliage |

## Repository structure

```
.
├── model/
│   └── potato_mobilenetv2_98_72.keras   # trained model (~9.7 MB)
├── notebooks/
│   └── potato_blight_mobilenetv2.ipynb  # training + evaluation (Google Colab)
├── images/
│   └── confusion_matrix.png
├── predict.py                           # classify your own leaf images
└── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
python predict.py path/to/leaf.jpg
```

Example output:

```
leaf.jpg: Late blight (97.4%)  [Early blight: 2.1%, Healthy: 0.5%, Late blight: 97.4%]
```

> The model includes a `Lambda(preprocess_input)` layer, so it is loaded with `safe_mode=False`. `predict.py` handles this. Feed it raw RGB images; resizing to 224×224 and MobileNetV2 preprocessing happen automatically.

## Dataset

Images were taken from the Kaggle **Plant Disease Detection** dataset and manually filtered down to potato leaves only, then upscaled to preserve fine lesion detail. The dataset is not included in this repo. To retrain, arrange the images like this:

```
Potato blight/
├── Train/            # 1,946 images
│   ├── early potato blight/
│   ├── healthy potato blight/
│   └── late potato blight/
└── Test/             # 235 images
    ├── early potato blight/
    ├── healthy potato blight/
    └── late potato blight/
```

Then update `train_dir` / `test_dir` in the notebook.

## Model

```
Input (224×224×3)
→ Data augmentation (random flip, rotation ±10%, zoom ±10%)
→ MobileNetV2 preprocess_input
→ MobileNetV2 base (ImageNet weights, frozen)
→ GlobalAveragePooling2D
→ Dropout(0.3)
→ Dense(3, softmax)
```

- Optimizer: Adam, learning rate 1e-4
- Loss: sparse categorical crossentropy
- Batch size 32, up to 50 epochs with early stopping (patience 7, best weights restored), stopped after 22 epochs

The notebook also contains an earlier baseline (MobileNetV2 without augmentation, plus fine-tuning the last 30 layers). It plateaued at 94.89% and overfit during fine-tuning, which led to the augmented model above.

## Results

![Confusion matrix](images/confusion_matrix.png)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Early blight | 0.99 | 0.98 | 0.99 | 120 |
| Healthy | 1.00 | 1.00 | 1.00 | 15 |
| Late blight | 0.98 | 0.99 | 0.99 | 100 |
| **Macro avg** | **0.99** | **0.99** | **0.99** | 235 |

Only 3 of 235 test images were misclassified: 2 early → late and 1 late → early. Healthy leaves were classified perfectly.

**Note:** the test set was also used as the validation set during training (for early stopping). A separate validation split would give a more independent accuracy estimate. Also, the healthy class is small (15 test images).

## Future work

- Quantize the model (TFLite / int8) for microcontrollers and edge devices
- Real-time field monitoring with drones or solar-powered camera stations
- Add a held-out validation split and more healthy-leaf samples
