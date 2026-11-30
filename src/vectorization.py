
from sklearn.feature_extraction.text import TfidfVectorizer

messages = [
    "I love Python",
    "I love Machine Learning",
    "Python is interesting",
    "Python Python is interesting"
]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert text into numerical values
X = vectorizer.fit_transform(messages)

# Display vocabulary
print("Vocabulary:")
print(vectorizer.get_feature_names_out())

# Display TF-IDF matrix
print("\nTF-IDF Matrix:")
print(X.toarray())
