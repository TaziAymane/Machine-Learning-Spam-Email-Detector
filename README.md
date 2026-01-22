# 📧 Spam Email Detection using Machine Learning

A machine learning project that detects whether a given email or message
is **Spam** or **Ham (Not Spam)** using Natural Language Processing
(NLP) and supervised learning techniques.

This project demonstrates a complete **end-to-end Machine Learning
pipeline**, from data preprocessing to real-time prediction.

------------------------------------------------------------------------

## 🚀 Project Overview

Spam emails are a major issue in modern communication systems.\
This project builds an automated spam detection system using **TF-IDF
text vectorization** and a **Logistic Regression** classifier.

The model is trained on labeled text data and can accurately classify
new, unseen messages.

------------------------------------------------------------------------

## 🧠 Machine Learning Pipeline

1.  Load and inspect dataset
2.  Clean and preprocess text data
3.  Split data into training and testing sets
4.  Convert text into numerical features using TF-IDF
5.  Train a Logistic Regression classifier
6.  Evaluate model performance
7.  Save trained model and vectorizer
8.  Predict spam/ham for new messages

------------------------------------------------------------------------

## 📂 Project Structure

    Spam Email Detector/
    │
    ├── data/
    │   └── spam_ham_dataset.csv
    │
    ├── TrainModel/
    │   ├── models/
    │   │   ├── spam_model.joblib
    │   │   └── tfidf_vectorizer.joblib
    │   │
    │   ├── train_spam_detector.py
    │   └── predict.py
    │
    ├── README.md
    └── requirements.txt

------------------------------------------------------------------------

## 🛠 Technologies Used

-   Python 3
-   pandas
-   scikit-learn
-   TF-IDF Vectorizer
-   Logistic Regression
-   joblib

------------------------------------------------------------------------

## 📊 Model Performance

The model achieves **high accuracy (\~99%)** on the test dataset.

Evaluation metrics: - Accuracy - Precision - Recall - F1-score -
Confusion Matrix

------------------------------------------------------------------------

## ⚙️ Installation & Setup

1.  Clone the repository:

``` bash
git clone https://github.com/TaziAymane/Machine-Learning-Spam-Email-Detector
cd spam-email-detector
```

2.  Install dependencies:

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## 🏋️ Train the Model

``` bash
cd TrainModel
python train_spam_detector.py
```

This will train the model and save it in the `models/` folder.

------------------------------------------------------------------------

## 🔍 Make Predictions

``` bash
python predict.py
```

Paste an email or message and receive: - Spam/Ham classification - Spam
probability score

Type `quit` to exit.

------------------------------------------------------------------------

## 📌 Example

    Paste email/text: Congratulations! You won $1000. Click now!
    Prediction: SPAM | spam probability = 0.97

------------------------------------------------------------------------

## 🔮 Future Improvements

-   Hyperparameter tuning
-   Model explainability
-   Web interface (Streamlit / Flask)
-   Support for email subject + body
-   Larger datasets

------------------------------------------------------------------------

## 👤 Author

Tazi Aymane
Machine Learning Student / AI Enthusiast

------------------------------------------------------------------------

## 📜 License

This project is licensed under the MIT License.
