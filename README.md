# Faster R-CNN Object Detection

A deep learning object detection project built using **PyTorch** and **Torchvision**, implementing Faster R-CNN with a ResNet50-FPN backbone and fine-tuned on the Pascal VOC 2010 dataset.

## 1. Introduction

The evolution of the R-CNN family aimed to improve both detection accuracy and computational efficiency.

The original **R-CNN (Region-based Convolutional Neural Network)** relied heavily on Selective Search to generate region proposals. Each proposed region was then processed independently by a CNN, resulting in significant computational overhead.

**Fast R-CNN** improved this process by extracting shared convolutional feature maps for the entire image and processing region proposals through RoI Pooling. This made detection considerably faster. However, it still relied on Selective Search, leaving region proposal generation as a major computational bottleneck.

To address this limitation, **Faster R-CNN** introduced the Region Proposal Network (RPN), replacing the external Selective Search algorithm with a trainable network that generates region proposals directly from shared feature maps.

This project implements Faster R-CNN using a ResNet50-FPN backbone and fine-tunes a COCO-pretrained model for 20 Pascal VOC object classes.

## 2. Faster R-CNN Architecture

The architecture consists of two main components:

- **Region Proposal Network (RPN):** Generates candidate object regions using anchors and predicts objectness scores and bounding-box offsets.
- **Fast R-CNN Detection Head:** Processes the proposed regions using RoI Align, then performs classification and bounding-box regression.

### Architecture Overview

```mermaid
flowchart TD
    A["Input Image"] --> B["ResNet50 Backbone"]
    B --> C["Feature Pyramid Network (FPN)"]
    C --> D["Shared Feature Maps"]

    D --> E["Region Proposal Network (RPN)"]
    E --> F["Anchors + Objectness + Box Regression"]
    F --> G["Proposal Filtering and NMS"]

    D --> H["RoI Align"]
    G --> H

    H --> I["RoI Features"]
    I --> J["Fast R-CNN Detection Head"]

    J --> K["Classification"]
    J --> L["Bounding Box Regression"]

    K --> M["Final Detections"]
    L --> M
    M --> N["Final NMS"]
    N --> O["Bounding Boxes + Classes + Confidence Scores"]
```

## 3. Project Implementation

### Model Configuration

| Component | Configuration |
|---|---|
| Architecture | Faster R-CNN |
| Backbone | ResNet50-FPN |
| Framework | PyTorch |
| Pretrained Weights | COCO |
| Dataset | Pascal VOC 2010 |
| Number of Classes | 20 + Background |
| Training | Fine-tuning |
| Completed Epochs | 3 |

The original COCO detection head was replaced with a new `FastRCNNPredictor` configured for 21 classes, including the background class.

### Training Results

The model was fine-tuned for 3 epochs. The training loss decreased throughout the completed epochs.

| Epoch | Average Training Loss |
|---|---:|
| 1 | 0.3890 |
| 2 | 0.2782 |
| 3 | 0.2465 |

Training was stopped after the third epoch due to computational time constraints.

### Evaluation Results

The model was evaluated on the validation set using Mean Average Precision (mAP).

| Metric | Result |
|---|---:|
| mAP@0.50 | **0.6895** |
| mAP@0.75 | **0.4363** |
| mAP@0.50:0.95 | **0.4108** |

### Per-Class Average Precision

| Class ID | AP | Class ID | AP |
|---:|---:|---:|---:|
| 01 | 0.4839 | 11 | 0.3100 |
| 02 | 0.4365 | 12 | 0.4597 |
| 03 | 0.3046 | 13 | 0.4349 |
| 04 | 0.3007 | 14 | 0.4617 |
| 05 | 0.3539 | 15 | 0.5066 |
| 06 | 0.5607 | 16 | 0.2650 |
| 07 | 0.5134 | 17 | 0.4538 |
| 08 | 0.5190 | 18 | 0.3216 |
| 09 | 0.2829 | 19 | 0.4534 |
| 10 | 0.3542 | 20 | 0.4396 |

## 4. Inference Results

The following examples demonstrate the model's predictions on different images, including detected object classes, confidence scores, and bounding boxes.

![Faster R-CNN Inference Results](outputs/test_predictions.png)

These examples provide a qualitative view of the model's detection behavior across different scenes and object categories.

## 5. Software Architecture

The project is organized into separate modules to keep data handling, model construction, training, evaluation, and inference independent.

```mermaid
flowchart TD
    A["Pascal VOC Dataset"] --> B["Data Module"]
    B --> C["DataReader and Transforms"]
    C --> D["DataLoaders"]

    E["Model Loader"] --> F["Faster R-CNN Model"]
    D --> G["Training Engine"]
    F --> G

    G --> H["Trained Model Checkpoint"]

    H --> I["Evaluation Engine"]
    H --> J["Inference Pipeline"]

    J --> K["Gradio Web Interface"]
    I --> L["Evaluation Metrics"]
```

### Project Structure

```text
faster-rcnn/
│
├── configs/
│   └── config.py
│
├── data/
│   ├── datareader.py
│   ├── datamodule.py
│   └── DataExploring.py
│
├── models/
│   ├── faster_rcnn.py
│   ├── model_loader.py
│   └── faster_rcnn_model.pth
│
├── engine/
│   ├── trainer.py
│   ├── evaluator.py
│   └── metrics.py
│
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
│
├── outputs/
│   └── test_predictions.png
|
├── app.py
├── requirements.txt
└── README.md
```

## 6. Interactive Web Application

The project includes a **Gradio-based interactive dashboard** for testing the trained model.

The interface provides:

- Image upload and object detection.
- Adjustable confidence threshold.
- Visualization of predicted bounding boxes and class labels.
- Total detected objects and unique detected classes.
- Per-class detection statistics.
- Individual detection details and confidence scores.
- Model evaluation metrics.

The application currently runs locally. Public deployment will be added in a future update.

## 7. Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/Salah-Mostafa/faster-rcnn.git
cd faster-rcnn
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

Install a compatible PyTorch and Torchvision build for your hardware if needed.

### Run the Application

```bash
python -m app
```

The Gradio interface will be available locally at:

```text
http://127.0.0.1:7860
```

### Model Checkpoint

The trained model checkpoint is stored in:

```text
models/faster_rcnn_model.pth
```

The Pascal VOC 2010 dataset must be downloaded separately and configured using `configs/config.py`.

## 8. Future Improvements

- Further fine-tuning and hyperparameter experiments.
- Model performance optimization and inference benchmarking.
- Public deployment of the interactive dashboard.
- Additional evaluation and error analysis.

## 👨‍💻 Author

***Salah Mostafa***  
*Machine Learning & Vision Engineer*

[GitHub](https://github.com/Salah-Mostafa)
