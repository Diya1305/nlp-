import nltk
nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

nltk.download('punkt')
nltk.download('stopwords')

responses={
    "hello":"Hi there! How can I assist you?",
    "weather":"The weather is great today!",
    "name":"I'm ChatGPT's cousin",
    "bye":"Goodbye!"
}

def nltk_chatbot():
    print("NLTK ChatBot")

while True:
    user_input=input("You: ").lower()

    if user_input == "bye":
        print("NLTK ChatBot: ",responses["bye"])
        break
    tokens = word_tokenize(user_input)
    filtered_words = [word for word in tokens if word not in stopwords.words('english')]
    found =False 
    for word in filtered_words:
        if word in responses:
            print("NLTK Chatbot:",responses[word])
            found = True 
            break
    if not found:
        print("NLTK Chatbot: Sorry, I didnt understand.try again")

nltk_chatbot()
    