# Stress-Testing Convolutional Neural Networks (CSL7590)

This repository contains the implementation and critical analysis of Convolutional Neural Networks (CNNs) as part of the **CSL7590: Deep Learning** course assignment-1. Instead of focusing solely on high accuracy, this project emphasizes identifying model failure modes and understanding decision-making through visualization.

## 👥 Contributors
* **Ayush Pekamwar** (B22EE084)
* **Raj Nandan Singh** (B22EE052)

---

## 📌 Project Overview
The objective of this assignment is to look beyond simple accuracy metrics and critically analyze the behavior of Convolutional Neural Networks (CNNs). We established a lightweight baseline model trained from scratch on the **Fashion-MNIST** dataset and performed systematic stress testing to identify failure modes. 

Using **Grad-CAM (Gradient-weighted Class Activation Mapping)**, we visualized the decision-making process of the network to understand why failures occurred. Finally, we implemented a constrained improvement (Data Augmentation) to address these specific weaknesses. 

## 📊 Dataset: Fashion-MNIST
* **Content:** 60,000 Training images / 10,000 Test images 
* **Format:** 28×28 Grayscale images 
* **Classes:** 10 categories (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot) 

---

## 🏗️ Methodology

### 1. Baseline Architecture
We designed a custom, lightweight CNN to ensure interpretability and computational efficiency.
* **Structure:** 2 Convolutional Blocks (`Conv2d` → `BatchNorm` → `ReLU` → `MaxPool`) followed by 2 Fully Connected layers. 
* **Parameters:** 32 filters (Block 1) → 64 filters (Block 2). 
* **Performance:** Achieved **91.19%** test accuracy. 

### 2. Failure Analysis & Grad-CAM
We analyzed specific misclassifications to understand the model's "logic":
* **Trouser → Dress:** The model failed to see the leg separation due to pooling operations reducing resolution, interpreting the silhouette as a continuous dress. 
* **Sneaker → Ankle Boot:** The model over-relied on the "elevated rear contour" (high-top) shortcut rather than looking at the whole shoe structure. 
* **Pullover → Shirt:** Confusion caused by reliance on central torso texture rather than structural details like necklines. 

### 3. Constrained Improvement: Data Augmentation
To mitigate these failures, we applied Data Augmentation (Random Horizontal Flip & Random Rotation).
* **Goal:** To break "spurious shortcuts" (like vertical silhouettes) and force the model to learn more robust, distributed features.
* **Result:** Improved robustness on rotation-sensitive classes (Sneaker/Ankle Boot) and reduced overconfidence in wrong predictions.

---

## 🚀 Installation & Usage

### 1. Setup
```bash
# Clone the repository
git clone [https://github.com/Ayush-Pekamwar/CSL7590-Assignment-1.git](https://github.com/Ayush-Pekamwar/CSL7590-Assignment-1.git)
cd CSL7590-Assignment-1

# Install Dependencies
pip install torch torchvision matplotlib seaborn scikit-learn opencv-python
```

### 2. Execution
Base Model: Use the baseline_model.ipynb notebook to explore the initial architecture.

Reproduction: To reproduce the full experimentation results and improvements, use the experimentation.ipynb notebook.

Model Weights: Both the baseline and improved models are stored as .pth files in this repository for direct use or inference.
