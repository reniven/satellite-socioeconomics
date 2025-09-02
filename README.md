# Socioeconomic Status Prediction using Deep Learning

## Overview
This project explores the use of **deep learning and transfer learning** to predict socioeconomic status (SES) by leveraging three key data sources:
- **Household surveys (LSMS)**
- **Daytime satellite imagery**
- **Nighttime light intensity imagery**

The main objective is to extract meaningful features from these data sources and train a predictive machine learning model to estimate socioeconomic status. We use **ridge regression** as the evaluation model after feature extraction.

---

## Inspiration
This work is inspired by **Neal Jean et al. (2016)**, *“Combining satellite imagery and machine learning to predict poverty”* published in *Science* (Vol. 353, Issue 6301, pp. 790–794).  
The study demonstrated the power of combining **nighttime lights, daytime satellite imagery, and transfer learning** to estimate poverty in data-scarce regions.  
Our project builds on this foundation by experimenting with **AlexNet and VGG16** feature extraction, extending the approach to survey data (LSMS), and applying ridge regression for socioeconomic prediction.  

📄 Reference:  
Jean, Neal, et al. "Combining satellite imagery and machine learning to predict poverty." *Science* 353.6301 (2016): 790–794.  
DOI: [10.1126/science.aaf7894](https://doi.org/10.1126/science.aaf7894)  
[Full Text PDF](https://science.sciencemag.org/content/353/6301/790.full.pdf)  

---

## Methodology

1. **Data Preprocessing**
   - Clean and process household survey (LSMS) data.
   - Align and preprocess daytime satellite images and nighttime light intensity images.
   - Ensure consistency across Malawi, Nigeria, and Ethiopia datasets.

2. **Feature Extraction via Transfer Learning**
   - Use **pre-trained CNNs (AlexNet, VGG16)** as feature extractors on daytime satellite images.
   - Remove the final classification layer to obtain feature vectors.
   - Combine extracted features with processed LSMS data.

3. **Model Training & Evaluation**
   - Train a **ridge regression model** using the extracted features and nighttime light density as labels.
   - Evaluate performance using **R² score**.

---

## Results

### AlexNet
- Malawi: **R² = 0.21**
- Nigeria: **R² = 0.31**
- Ethiopia: **R² = 0.23**

### VGG16
- Malawi: **R² = 0.25**
- Nigeria: **R² = 0.34**
- Ethiopia: **R² = 0.28**

---

## Key Insights
- Transfer learning provides strong feature representations for socioeconomic prediction tasks.
- VGG16 consistently outperformed AlexNet across all three countries.
- Combining **survey data** and **satellite-derived features** provides a richer understanding of socioeconomic conditions.

---

## Tech Stack
- **Python**
- **PyTorch / TensorFlow** (for deep learning models)
- **Scikit-learn** (for ridge regression and evaluation)
- **NumPy, Pandas** (for data processing)

---

## Future Work
- Explore additional pre-trained models (ResNet, EfficientNet).
- Experiment with multimodal feature fusion strategies.
- Extend evaluation to more regions and datasets.
- Investigate non-linear models beyond ridge regression for improved performance.

---

## Project Structure
