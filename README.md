# SMS Spam Detection Using Machine Learning

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify SMS messages as **Spam** or **Ham (Not Spam)**.

Two machine learning algorithms, Multinomial Naive Bayes and Logistic Regression, were trained and evaluated to identify the better-performing model.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Joblib
- NLP
- TF-IDF Vectorization

## Dataset Information

- Dataset: SMS Spam Collection
- Total messages: 5,572
- Ham messages: 4,825
- Spam messages: 747
- Training samples: 4,457
- Testing samples: 1,115

## Project Structure

```text
Spam-Detection/
│
├── data/
│   └── SMSSpamCollection
│
├── models/
│   ├── spam_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── src/
│   ├── data_loading.py
│   ├── preprocessing.py
│   ├── vectorization.py
│   ├── model_training.py
│   └── prediction.py
│
├── .gitignore
└── README.md
```

## NLP Techniques

The following NLP concepts were explored:

1. Lowercasing
2. Punctuation Removal
3. Tokenization
4. Stopword Removal
5. Stemming
6. Lemmatization
7. Count Vectorization
8. TF-IDF Vectorization

**Note:** The final model uses Scikit-learn's TF-IDF vectorizer directly on the original SMS messages. The other preprocessing techniques were explored separately for learning purposes.

## Machine Learning Algorithms

Two classification algorithms were implemented:

1. Multinomial Naive Bayes
2. Logistic Regression

## Model Performance

### Multinomial Naive Bayes

- Accuracy: 96%
- Spam Precision: 1.00
- Spam Recall: 0.70
- Spam F1-score: 0.82

### Logistic Regression

- Accuracy: 97%
- Spam Precision: 1.00
- Spam Recall: 0.80
- Spam F1-score: 0.89

### Confusion Matrix — Logistic Regression

```text
[[966   0]
 [ 30 119]]
```

Logistic Regression achieved better overall performance on the test dataset.

## Model Saving

The trained Logistic Regression model and TF-IDF vectorizer are saved using Joblib.

- `spam_model.pkl`
- `tfidf_vectorizer.pkl`

These files allow predictions without retraining the model every time.

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies

```bash
pip install pandas scikit-learn nltk matplotlib seaborn joblib
```

### 3. Train the model

```bash
python src/model_training.py
```

### 4. Predict SMS messages

```bash
python src/prediction.py
```

Enter an SMS message when prompted.

The model predicts whether the message is Spam or Ham.

## Sample Predictions

**Input:**
```text
Congratulations! You have won a free prize. Claim now!
```

**Output:**
```text
Prediction: Spam
```

**Input:**
```text
Hey, are we meeting tomorrow at 10 AM?
```

**Output:**
```text
Prediction: Ham
```

## Future Improvements

- Improve spam detection recall.
- Experiment with additional machine learning algorithms.
- Build a web interface using Flask or Streamlit.
- Test the model on more real-world SMS messages.

## Author

Prasanna Gummalla

GitHub: https://github.com/Prasanna-oss-ai