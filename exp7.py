from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

documents=[
    "Every thing is amazing.",
    "Have a wonderful day."
]
Vectorizer=TfidfVectorizer()

Tfidf_matrix=Vectorizer.fit_transform(documents)
feature_names=Vectorizer.get_feature_names_out()

df=pd.DataFrame(Tfidf_matrix.toarray(), columns=feature_names)
print(df)