# ResIOT FluidAI

**Automatic detection of microorganisms in microscope images of water and activated sludge, using YOLOv8.**

ResIOT FluidAI is a computer vision pipeline for the automatic monitoring of fluids. It detects and classifies microorganisms that are relevant indicators in wastewater treatment (activated sludge) and water quality monitoring, and is designed to run on low-power edge hardware.

This repository contains the dataset preparation tools, the training configuration, the trained model and the full validation results. The pipeline, the training and the model were developed by ResIOT.

<p align="center">
  <img src="docs/images/example_2.jpg" width="48%">
  <img src="docs/images/example_1.jpg" width="48%">
</p>

---

## Contents

- [Detected classes](#detected-classes)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Quick start: inference](#quick-start-inference)
- [Dataset preparation](#dataset-preparation)
- [Training](#training)
- [Edge deployment](#edge-deployment)
- [Results](#results)
- [Integration](#integration)
- [Known limitations](#known-limitations)
- [License](#license)

---

## Detected classes

| ID | Class        | Annotation code | Description                         |
|----|--------------|-----------------|-------------------------------------|
| 0  | Arcellinida  | `Ar`            | Testate amoebae                     |
| 1  | Digononta    | `Do`            | Bdelloid rotifers                   |
| 2  | Hypotrichida | `Eu`            | Hypotrich ciliates (e.g. *Euplotes*) |
| 3  | Monogononta  | `Mo`            | Monogonont rotifers                 |
| 4  | Nematoda     | `Ne`            | Nematodes                           |

An experimental sixth class, `Peritrich_colony` (`Op`), is supported by the dataset tools (see [Experiments](#experiments)).

---

## Repository structure

```
resiot-fluidai/
├── configs/
│   ├── data_5classes.yaml              # dataset definition, 5 classes
│   ├── data_6classes.yaml              # dataset definition, 5 classes + Peritrich_colony
│   └── train_args_yolov8n_5cls.yaml    # full training arguments of the released model
├── models/
│   └── fluidai_yolov8n_5cls.pt         # trained YOLOv8n weights (5 classes)
├── results/
│   └── yolov8n_5cls/                   # curves, confusion matrices, per-epoch metrics
├── scripts/
│   ├── convert_voc_to_yolo.py          # Pascal VOC -> YOLO, train/valid/test split
│   ├── count_voc_classes.py            # object count per class in VOC annotations
│   ├── extract_class_subset.py         # copy all images containing a given class
│   └── dataset_stats.py                # class distribution per split of a YOLO dataset
├── docs/images/                        # example predictions
├── requirements.txt
└── LICENSE
```

---

## Installation

Tested with Python 3.9, PyTorch 2.8 (CPU) and Ultralytics 8.4 on Windows; Linux is supported as well.

```bash
git clone https://github.com/resiot/resiot-fluidai.git
cd resiot-fluidai

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

`ultralytics` installs PyTorch, OpenCV and the other required dependencies.

---

## Quick start: inference

Command line:

```bash
yolo detect predict model=models/fluidai_yolov8n_5cls.pt source=path/to/images conf=0.46 save=True
```

Annotated images are saved under `runs/detect/predict*/`.

Python:

```python
from ultralytics import YOLO

model = YOLO("models/fluidai_yolov8n_5cls.pt")
results = model.predict("path/to/images", conf=0.46)

for r in results:
    counts = {}
    for cls_id in r.boxes.cls.tolist():
        name = model.names[int(cls_id)]
        counts[name] = counts.get(name, 0) + 1
    print(r.path, counts)
```

A confidence threshold of **0.46** maximizes the overall F1 score on the validation set (see [Results](#results)). Lower it to favour recall, raise it to favour precision.

---

## Dataset preparation

The dataset used for training is **not included** in this repository. The tools below work with any image set annotated in **Pascal VOC** format (one `.xml` file per `.jpg` image, as produced by LabelImg, CVAT and similar tools), using the annotation codes listed in [Detected classes](#detected-classes).

Expected input layout:

```
my_dataset/
├── images/   # *.jpg
└── labels/   # *.xml (same file name as the image)
```

**1. Inspect the annotations**

```bash
python scripts/count_voc_classes.py --labels my_dataset/labels
```

**2. Convert to YOLO format and split into train / valid / test**

```bash
python scripts/convert_voc_to_yolo.py \
    --images my_dataset/images \
    --labels my_dataset/labels \
    --output dataset \
    --train 0.7 --val 0.2 --seed 42
```

This creates `dataset/{train,valid,test}/{images,labels}` and `dataset/data.yaml`. The remaining fraction (here 10%) goes to the test split. Add `--with-peritrich` to include the `Peritrich_colony` class.

**3. Check the class distribution of each split**

```bash
python scripts/dataset_stats.py --dataset dataset
```

**Optional: build a subset focused on one class**

```bash
python scripts/extract_class_subset.py \
    --images my_dataset/images --labels my_dataset/labels \
    --output op_subset --class-code Op
```

### Dataset used for the released model

The split below was generated with `convert_voc_to_yolo.py` (seed 42).

For the 6-class experiments, 188 images were re-annotated with LabelImg: 156 new `Peritrich_colony` (`Op`) boxes and 42 additional boxes for the existing classes.

| Split | Images |
|-------|-------:|
| Train | 2800   |
| Valid | 800    |
| Test  | 400    |
| **Total** | **4000** |

Annotated instances in the training set:

| Class        | Instances |
|--------------|----------:|
| Arcellinida  | 1966      |
| Digononta    | 968       |
| Monogononta  | 502       |
| Nematoda     | 384       |
| Hypotrichida | 302       |

The objects are spread uniformly across the image frame. Most bounding boxes are small (typically 5–10% of the image side).

<p align="center"><img src="results/yolov8n_5cls/labels.jpg" width="60%"></p>

---

## Training

The released model was trained from the COCO-pretrained `yolov8n.pt` checkpoint, CPU only:

```bash
yolo detect train model=yolov8n.pt data=dataset/data.yaml epochs=30 imgsz=640 batch=16 device=cpu project=runs name=yolov8n_5cls
```

| Parameter      | Value                        |
|----------------|------------------------------|
| Architecture   | YOLOv8n (3.0 M parameters, 8.1 GFLOPs) |
| Input size     | 640 × 640                    |
| Epochs         | 30                           |
| Batch size     | 16                           |
| Optimizer      | auto (Ultralytics default)   |
| Augmentation   | Ultralytics defaults (mosaic, HSV, flip LR, translate, scale, RandAugment, erasing) |
| Device         | CPU (Intel Core i7-8700)     |
| Training time  | about 8.6 h                  |

All arguments are listed in [`configs/train_args_yolov8n_5cls.yaml`](configs/train_args_yolov8n_5cls.yaml). The lightest YOLOv8 variant (`n`) was chosen to keep training feasible without a GPU and to fit edge hardware.

On a GPU, set `device=0` and consider more epochs: the validation metrics were still improving at epoch 30.

---

## Edge deployment

The model is small enough to run on-device, without sending images to a remote server. The reference target, on which the model was tested, is the **Coral Dev Board Mini** (Google Edge TPU coprocessor).

Export to an INT8 Edge TPU model (requires Linux and the Edge TPU compiler):

```bash
yolo export model=models/fluidai_yolov8n_5cls.pt format=edgetpu imgsz=640
```

Other targets supported by Ultralytics are available with the same command, for example `format=onnx`, `format=tflite` or `format=openvino`.

On a desktop CPU (Intel Core i7-8700) with PyTorch, inference takes about **58 ms per image** at 640 px.

---

## Results

Metrics computed on the validation split (800 images) with the best checkpoint.

### Overall

| Metric        | Value |
|---------------|------:|
| mAP@0.5       | **0.841** |
| Best F1       | 0.80 at confidence 0.462 |
| Recall at confidence 0 | 0.94 (theoretical upper bound, no false-positive filtering) |
| Precision     | 1.00 at confidence 0.962 (computed on few remaining detections) |

### Per class

| Class        | AP@0.5 | Correct detection rate* |
|--------------|-------:|------------------------:|
| Hypotrichida | 0.971  | 96% |
| Arcellinida  | 0.963  | 93% |
| Digononta    | 0.872  | 81% |
| Monogononta  | 0.725  | 70% |
| Nematoda     | 0.676  | 71% |

\* Diagonal of the normalized confusion matrix.

### Curves

| Precision–Recall | F1–Confidence |
|---|---|
| ![PR curve](results/yolov8n_5cls/BoxPR_curve.png) | ![F1 curve](results/yolov8n_5cls/BoxF1_curve.png) |

| Precision–Confidence | Recall–Confidence |
|---|---|
| ![P curve](results/yolov8n_5cls/BoxP_curve.png) | ![R curve](results/yolov8n_5cls/BoxR_curve.png) |

### Confusion matrix

| Absolute | Normalized |
|---|---|
| ![Confusion matrix](results/yolov8n_5cls/confusion_matrix.png) | ![Normalized confusion matrix](results/yolov8n_5cls/confusion_matrix_normalized.png) |

Confusion between different microorganisms is rare. Most errors are between an organism and the **background**: missed detections and false positives on sludge flocs. This is most visible for Monogononta and Nematoda.

### Training curves

![Training curves](results/yolov8n_5cls/results.png)

Training and validation losses decrease together throughout the 30 epochs, with no sign of overfitting. Per-epoch values are in [`results/yolov8n_5cls/results.csv`](results/yolov8n_5cls/results.csv).

### Example predictions

| | |
|---|---|
| ![](docs/images/example_1.jpg) | ![](docs/images/example_2.jpg) |
| ![](docs/images/example_3.jpg) | ![](docs/images/example_4.jpg) |

Validation batch, ground truth vs. prediction:

| Ground truth | Prediction |
|---|---|
| ![](results/yolov8n_5cls/val_batch0_labels.jpg) | ![](results/yolov8n_5cls/val_batch0_pred.jpg) |

### Experiments

Two additional YOLOv8n runs (30 epochs, 640 px, CPU) tested the experimental `Peritrich_colony` class:

| Run | Data | Classes | mAP@0.5 |
|-----|------|--------:|--------:|
| **Released model** | full dataset | 5 | **0.841** |
| 6-class | full dataset, extended annotations | 6 | 0.758 |
| 6-class, subset | only images containing `Op` (177 images) | 6 | 0.680 |

Adding the colony class lowered overall accuracy, so the released model uses 5 classes.

---

## Integration

In the complete ResIOT FluidAI system, the per-class counts produced by this model are sent to the [ResIOT platform](https://www.resiot.io), which handles data logging, moving-average alarm thresholds, prevalent-species detection and time-series forecasting. These analytics modules are part of the commercial platform and are not included in this repository.

---

## Known limitations

- **Class imbalance**: Arcellinida has about 6× more instances than Hypotrichida. The less represented and visually harder classes (Monogononta, Nematoda) have the lowest AP.
- **Object vs. background**: the main error source is separating organisms from dense flocs. More annotated examples of these classes, and hard negative examples, are the most direct improvement.
- **Domain**: the model was trained on bright-field microscope images of activated sludge. Other magnifications, stains or optics may need fine-tuning.
- **Short training**: 30 epochs on CPU. Longer training or a larger variant (`yolov8s`) is expected to improve results.

---

## License

This project is released under the **GNU Affero General Public License v3.0** (AGPL-3.0), see [LICENSE](LICENSE).

It is built on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is itself distributed under AGPL-3.0. The trained weights in `models/` are derived from Ultralytics pretrained weights and are distributed under the same license.

## Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [PyTorch](https://pytorch.org/) and [OpenCV](https://opencv.org/)

---

Developed by [ResIOT](https://www.resiot.io).

<p align="center"><img src="docs/images/funding_logos.png" width="80%" alt="Coesione Italia 21-27 Lombardia, Co-funded by the European Union, Repubblica Italiana, Regione Lombardia"></p>

<p align="center"><sub>Project co-funded by the European Union under the Regione Lombardia Regional Programme ERDF (PR FESR) 2021-2027.</sub></p>

<sub>Training data: MD-AS-2025, Pang et al., Sci Data 12, 1972 (2025), [doi:10.5281/zenodo.15210103](https://doi.org/10.5281/zenodo.15210103), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images shown in this repository are resized and include detection overlays.</sub>
