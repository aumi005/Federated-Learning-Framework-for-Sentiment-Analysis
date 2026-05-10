# Privacy-Preserving Federated Sentiment Analysis using Logistic Regression

A beginner-friendly Machine Learning and Federated Learning project for sentiment analysis using the IMDb Movie Review Dataset and Logistic Regression.

This project demonstrates how multiple clients can collaboratively train a Machine Learning model without sharing raw data by using Federated Learning and Federated Averaging (FedAvg).

---

# 📌 Project Overview

Traditional Machine Learning systems require centralized data collection, which may create privacy risks.

Federated Learning solves this problem by:
- Keeping data on local clients
- Training models locally
- Sharing only model parameters
- Aggregating updates using FedAvg

This project compares:
- Centralized Learning
- Federated Learning

using:
- Logistic Regression
- TF-IDF Vectorization
- IMDb Sentiment Dataset

---

# 🎯 Objectives

- Understand Federated Learning concepts
- Implement sentiment analysis using Logistic Regression
- Compare centralized and federated training
- Evaluate privacy-preserving machine learning
- Simulate distributed client training

---

# 🧠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

---

# 📂 Dataset

Dataset Used:
IMDb Movie Review Dataset

Dataset Link:
https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Dataset Features:
- 50,000 movie reviews
- Positive and Negative sentiments

For this project:
- First 5000 samples were used

---

# 🏗️ System Architecture

```text
                Central Server
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
      Client 1     Client 2     Client 3

   Local Training on Private Datasets

          ▲            ▲            ▲
          └────────────┼────────────┘
                       │
              Federated Averaging
```

---

# 🔄 Workflow

1. Load IMDb dataset
2. Preprocess text data
3. Convert text using TF-IDF
4. Split dataset into training and testing
5. Simulate federated clients
6. Train local Logistic Regression models
7. Perform Federated Averaging (FedAvg)
8. Build global federated model
9. Compare centralized vs federated learning
10. Evaluate model performance

---

# 🤖 Machine Learning Algorithm

## Logistic Regression

Logistic Regression is used for binary classification:
- Positive Review
- Negative Review

Why Logistic Regression?
- Beginner-friendly
- Fast training
- Effective for text classification
- Easy mathematical interpretation

---

# 🔐 Federated Learning Concept

Federated Learning enables multiple clients to train models collaboratively without sharing raw data.

In this project:
- Each client trains locally
- Only model parameters are shared
- FedAvg combines local model weights

This preserves user privacy while still improving the global model.

---

# 🧮 Federated Averaging (FedAvg)

FedAvg combines local client model parameters using averaging.

Formula:

```math
w_global = (w_1 + w_2 + w_3) / 3
```

Where:
- `w_1`, `w_2`, `w_3` are local client weights
- `w_global` is the global federated model

---

# 📊 Evaluation Metrics

The following metrics are used:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

# 📈 Centralized vs Federated Learning

| Feature | Centralized Learning | Federated Learning |
|---|---|---|
| Data Sharing | Required | Not Required |
| Privacy | Low | High |
| Training Location | Central Server | Local Clients |
| Raw Data Exposure | High | Low |

---

# 📦 Installation

Install required libraries:

```bash
pip install pandas scikit-learn matplotlib seaborn
```

---

# 🚀 Running the Project

## Step 1: Download Dataset

Download:
`IMDB Dataset.csv`

from Kaggle.

---

## Step 2: Upload Dataset

Upload the dataset into Google Colab or place it in the project directory.

---

## Step 3: Run the Python Script

```bash
python federated_sentiment.py
```

---

# 📊 Example Output

```text
Loading IMDb Dataset...

Training Client 1...
Training Client 2...
Training Client 3...

Federated Learning Results

Accuracy : 0.88
Precision: 0.87
Recall   : 0.89
F1-Score : 0.88
```

---

# 🧪 Example Prediction

Input:

```text
This movie was absolutely fantastic
```

Output:

```text
Prediction: Positive Review
```

---

# 📉 Confusion Matrix

The project visualizes:
- True Positives
- True Negatives
- False Positives
- False Negatives

using a confusion matrix heatmap.

---

# 🔒 Privacy Advantages

- Raw user data never leaves local clients
- Reduces privacy risks
- Supports decentralized machine learning
- Suitable for sensitive applications

Examples:
- Healthcare
- Finance
- Social Media
- Mobile Devices

---

# ⚠️ Limitations

- Simulated federated environment
- Small number of clients
- No real distributed communication
- Uses a simple ML algorithm

---

# 📈 Future Improvements

- Use Deep Learning models
- Add Differential Privacy
- Implement Flower framework
- Increase number of federated clients
- Use real distributed systems

---

# 📚 Educational Purpose

This project was developed as a beginner-level MSc coursework project to understand:
- Federated Learning
- Sentiment Analysis
- Logistic Regression
- TF-IDF Vectorization
- FedAvg aggregation

---

# 👨‍💻 Author

Azmanul Abedin Aumi

MSc in CSE (Data Science)  
BRAC University

---

# 📜 License

This project is intended for educational and research purposes.
