import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string
from nltk.corpus import stopwords

nltk.download('stopwords')
nltk.download('punkt')

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans(",",string.punctuation))

    tokens=nltk.word_tokenize(text)
    filtered_words=[word for word in tokens if word not in stopwords.words('english')]

    return ' '+join(filtered_words)

def find_most_similar_sentence(input_sentence,file_path):
    with open(abc.txt,"r" as file):
    sentences = file.readlines()