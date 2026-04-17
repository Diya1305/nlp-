import nltk
import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

nltk.download("punkt")
nltk.download("stopwords")
corpus=[
    "NLP is amazing","Bag of words are working great",
    "It's easy to learn nlp"
]
def preprocess_text(text):
    text=text.lower()
    text=re.sub(r'[^a-z\s]',"",text)
    tokens=word_tokenize(text)
    filtered_tokens=[word for word in tokens if word not  in stopwords.words('english')]
    return " "+join(filtered_tokens)

clean_corpus=[preprocess_text(doc) for doc in corpus]
vectorizer=CountVectorizer()
X=vectorizer.fit_transform(clean_corpus)

bow_df=pd.DataFrame(X.toarray(),colums=vectorizer.get_feature_names_out())

print(clean_corpus)
print(bow_df)