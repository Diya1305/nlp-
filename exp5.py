import nltk
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('stopwords')
nltk.download('punkt')
corpus=[
    "Natural Language Processing is Amazing!",
    "Bag of Words model is a simple feature Extraction method in NLP.","Machine learing techniques use Bag of Words for text classification."
    ]
def preprocess_text(text):
    text=text.lower()
    text=re.sub(r'[^a-z\s]',"",text)
    tokens = word_tokenize(text)
    
    filtered_tokens=[word for word in tokens if word not in stopwords.words('english')]
    return " ".join(filtered_tokens) 

clean_corpus = [preprocess_text(doc) for doc in corpus]
vectorizer=CountVectorizer()
X= vectorizer.fit_transform(clean_corpus)

bow_df = pd.DataFrame(X.toarray(),columns=vectorizer.get_feature_names_out())

print("\nCleanes Corpus:\n",clean_corpus)
print("\nBag of Words Representation:\n",bow_df)
