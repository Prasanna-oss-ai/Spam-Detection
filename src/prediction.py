
import joblib

# Load saved model and vectorizer
model = joblib.load("models/spam_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Prediction function
def predict_message(message):
    message_tfidf = vectorizer.transform([message])

    prediction = model.predict(message_tfidf)

    if prediction[0] == 1:
        return "Spam"
    else:
        return "Ham"

# Get user input
message = input("Enter your SMS message: ")

result = predict_message(message)

print("Prediction:", result)
