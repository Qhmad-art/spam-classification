
import streamlit as st
import nltk
import pickle
import string

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK resources once
@st.cache_resource
def download_nltk_resources():
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)

    return set(stopwords.words('english'))

stop_words = download_nltk_resources()

ps = PorterStemmer()

# Text preprocessing
def transform_text(text):

    text = text.lower()

    # Tokenization
    text = nltk.word_tokenize(text)

    # Remove special characters and punctuation
    y = []

    for i in text:
        if i.isalnum():
            y.append(i)

    # Remove stopwords
    y = [
        i for i in y
        if i not in stop_words
    ]

    # Stemming
    y = [ps.stem(i) for i in y]

    return " ".join(y)


# Load saved models
@st.cache_resource
def load_models():

    tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))

    return tfidf, model


tfidf, model = load_models()


# Streamlit UI
st.title("Email/SMS Spam Classifier")

input_sms = st.text_area("Enter the message")


if st.button('Predict'):

    if not input_sms.strip():

        st.warning("Please enter a message first.")

    else:

        # 1. Preprocessing
        transformed_sms = transform_text(input_sms)

        # 2. Vectorization
        vector_input = tfidf.transform([transformed_sms])

        # 3. Prediction
        result = model.predict(vector_input)[0]

        # 4. Display result
        if result == 1:
            st.error("Spam")

        else:
            st.success("Not Spam")
