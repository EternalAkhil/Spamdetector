import streamlit as st
import pickle
from nltk.tokenize import word_tokenize
import nltk
nltk.download('stopwords')
nltk.download('punkt_tab')
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import string

stopwords = set(stopwords.words('english'))
stem = PorterStemmer()

def transformtext(text):
    text = text.lower()
    words = word_tokenize(text)
    words = [word for word in words if word not in stopwords]
    words = [word for word in words if word not in string.punctuation]
    words = [stem.stem(word) for word in words]
    return " ".join(words)

tfidf = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))

# Sidebar
st.sidebar.title("About")
st.sidebar.info(
    "This app classifies emails as **Spam** or **Ham** using a machine learning model. "
    "Enter your email text below and click 'Verify'."
)

st.title("📧 Email Spam Classifier")
st.write("Paste your email content below and click **Verify** to check if it's spam.")

# Layout
col1, col2 = st.columns([3, 1])
with col1:
    input_text = st.text_area(
        label="Email Content",
        placeholder="Type or paste your email here...",
        height=200
    )


but = st.button("Verify")

if but and input_text:
    with st.spinner("Analyzing..."):
        transformed_input = transformtext(input_text)
        vector = tfidf.transform([transformed_input])
        ans = model.predict(vector)
        if ans == 0:
            st.success("✅ This email is **Ham** (Not Spam).")
        else:
            st.error("🚨 This email is **Spam**!")




