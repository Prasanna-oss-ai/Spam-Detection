import pandas as pd
#Load dataset
df=pd.read_csv("data/SMSSpamCollection",
               sep="\t",
               header=None,
               names=["label","message"]
               )
print(df.head())                              #checking top five rows
print("\nDataset Shape:")
print(df.shape)
print("\nCoulmn Information:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nMessage Distribution:")             #count spam and ham message
print(df["label"].value_counts())

import matplotlib.pyplot as plt
import seaborn as sns

sns.countplot(data=df,x="label")

plt.title("Spam vs Ham Messages")           #graph
plt.xlabel("Message Type")
plt.ylabel("Count")
plt.show()