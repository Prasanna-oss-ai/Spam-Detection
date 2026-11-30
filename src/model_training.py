
import pandas as pd
import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Convert labels into numbers
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Separate input and output
X = df["message"]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Fit only on training messages
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing messages
X_test_tfidf = vectorizer.transform(X_test)

print("Training data shape:", X_train_tfidf.shape)
print("Testing data shape:", X_test_tfidf.shape)

from sklearn.naive_bayes import MultinomialNB
model=MultinomialNB()
model.fit(X_train_tfidf,y_train)
print("Model trained successfully!")
y_pred=model.predict(X_test_tfidf)
print("Prediction:",y_pred[:10])
print("Actual labels:",y_test[:10].values)
from sklearn.metrics import accuracy_score
accuracy=accuracy_score(y_test,y_pred)
print("Model Accuracy:",accuracy)
from sklearn.metrics import classification_report
print(classification_report(
    y_test,
    y_pred,
    target_names=["Ham","Spam"]
))
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred)
print("Confusion Matrix")
print(cm)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create Logistic Regression model
lr_model = LogisticRegression(max_iter=1000)

# Train the model
lr_model.fit(X_train_tfidf, y_train)

# Make predictions
lr_pred = lr_model.predict(X_test_tfidf)

# Calculate accuracy
lr_accuracy = accuracy_score(y_test, lr_pred)

print("\nLogistic Regression Accuracy:", lr_accuracy)

# Classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    lr_pred,
    target_names=["Ham", "Spam"]
))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_pred))

train_accuracy=lr_model.score(X_train_tfidf,y_train)
test_accuracy=lr_model.score(X_test_tfidf,y_test)
print("Training Accuracy:",train_accuracy)
print("Testing Accuracy:",test_accuracy)
# Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# Save model
joblib.dump(lr_model, "models/spam_model.pkl")

# Save TF-IDF vectorizer
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")
