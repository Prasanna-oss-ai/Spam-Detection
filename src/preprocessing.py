import pandas as pd
df=pd.read_csv("data/SMSSpamCollection",
               sep="\t",
               header=None,
               names=["label","message"])
df["cleaned_message"]=df["message"].str.lower()        #converting into lowercase
print(df[["message","cleaned_message"]].head())

import string                                          #removing the punctuations
df["cleaned_message"]=df["cleaned_message"].apply(
    lambda text:text.translate(str.maketrans("","",string.punctuation))
)
print(df[["message","cleaned_message"]].head())

df["tokens"]=df["cleaned_message"].apply(lambda text:text.split())   #tokenization
print(df[["cleaned_message","tokens"]].head())


import nltk 
from nltk.corpus import stopwords
nltk.download('stopwords')
stop_words=set(stopwords.words('english'))
df["tokens"]=df["tokens"].apply(                               #removal of stopwords
    lambda words:[word for word in words if word not in stop_words]
    )
print(df[["cleaned_message","tokens"]].head())

from nltk.stem import PorterStemmer
stemmer=PorterStemmer()
df["stemmed_tokens"]=df["tokens"].apply(                  #applying stemming
    lambda words:[stemmer.stem(word) for word in words]
)
print(df[["tokens","stemmed_tokens"]].head())

nltk.download('wordnet')
nltk.download('omw-1.4')

from nltk.stem import WordNetLemmatizer
lemmatizer=WordNetLemmatizer()
df["lemmatized_tokens"]=df["tokens"].apply(lambda words:[lemmatizer.lemmatize(word)
 for word in words]                                       #applying lemmatization
)
print(df[["tokens","lemmatized_tokens"]].head())