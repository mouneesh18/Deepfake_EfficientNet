# Deepfake Detection using EfficientNet-B3 with Attention

## 📌 Project Overview

This project presents a deep learning-based system for detecting deepfake images.

The proposed approach uses an EfficientNet-B3 convolutional neural network backbone combined with attention mechanisms to identify visual patterns associated with real and manipulated images.

The system also incorporates Grad-CAM based Explainable AI (XAI) to visualize the regions of an image that influence the model's prediction.

---

## 🎯 Objectives

- Detect whether an image is Real or Fake.
- Use EfficientNet-B3 for effective visual feature extraction.
- Improve feature representation using attention mechanisms.
- Evaluate the model using standard classification metrics.
- Provide visual explanations using Grad-CAM.
- Compare the initial model with the fine-tuned model.

---

## 🧠 Model Architecture

The system consists of:

1. EfficientNet-B3 backbone
2. Channel Attention
3. Spatial Attention
4. Global Average Pooling
5. Fully Connected Classification Layer

During the initial training stage, the EfficientNet-B3 backbone was frozen and the attention and classification layers were trained.

A fine-tuning stage was subsequently performed to improve model performance.

---

## 📊 Dataset

The project uses extracted frames from deepfake videos.

### Dataset split

| Dataset | Images |
|---|---:|
| Training | 2,000 |
| Validation | 500 |
| Testing | 2,590 |

### Training classes

| Class | Images |
|---|---:|
| Real | 1,000 |
| Fake | 1,000 |

The test set contains:

- Real: 890 images
- Fake: 1,700 images

---

## ⚙️ Technologies Used

- Python
- PyTorch
- Torchvision
- EfficientNet-B3
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Grad-CAM
- Explainable AI (XAI)

---

## 📈 Final Model Results

The fine-tuned model achieved the following results on the test set:

| Metric | Score |
|---|---:|
| Accuracy | 65.21% |
| Precision | 64.30% |
| Recall | 65.21% |
| F1-Score | 63.95% |
| ROC-AUC | 72.12% |

### Initial vs Fine-Tuned Model

| Metric | Initial | Fine-Tuned |
|---|---:|---:|
| Accuracy | 59.92% | 65.21% |
| Precision | 74.89% | 64.30% |
| Recall | 58.59% | 65.21% |
| F1-Score | 65.74% | 63.95% |
| ROC-AUC | 65.46% | 72.12% |

Fine-tuning improved accuracy, recall and ROC-AUC, while precision and F1-score changed compared with the initial model.

---

## 🔍 Explainable AI

Grad-CAM is used to visualize the regions of an input image that contribute to the model's prediction.

The generated explanations include:

- Original image
- Grad-CAM heatmap
- Grad-CAM overlay

This provides interpretability and helps understand which visual regions influenced the prediction.

---

## 📁 Project Structure

```text
Deepfake_EfficientNet/
│
├── models/
│   └── efficientnet_attention.py
│
├── outputs/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── model_comparison.png
│   ├── evaluation_results.txt
│   └── xai_examples/
│
├── src/
│   ├── dataset_loader.py
│   ├── extract_dataset.py
│   ├── extract_frames.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── train_finetune.py
│   ├── evaluate.py
│   ├── gradcam.py
│   ├── generate_xai_examples.py
│   ├── roc_curve.py
│   ├── compare_results.py
│   └── plot_results.py
│
├── .gitignore
└── README.md