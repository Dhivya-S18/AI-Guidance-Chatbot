import json
import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Page config
st.set_page_config(page_title="AI Internship & Placement Chatbot", layout="centered")

st.title("🤖 AI Internship & Placement Guidance Chatbot")
st.write("Ask questions about internships, placements, resumes, skills, and interviews.")

# Load data
with open("guidance_data.json", "r") as file:
    data = json.load(file)["data"]

texts = [item["text"] for item in data]
responses = [item["response"] for item in data]

# Clean text
def clean_text(text):
    return re.sub(r'[^a-zA-Z ]', '', text.lower())

# TF-IDF setup
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(texts)

# Chat history
if "chat" not in st.session_state:
    st.session_state.chat = []

# User input
user_input = st.text_input("You:", placeholder="Type your question here...")

if st.button("Send"):
    if user_input.strip() != "":
        st.session_state.chat.append(("You", user_input))

        user_clean = clean_text(user_input)
        user_vector = vectorizer.transform([user_clean])
        similarity = cosine_similarity(user_vector, tfidf_matrix)
        best_match = similarity.argmax()

        if similarity[0][best_match] > 0.3:
            bot_reply = responses[best_match]
        else:
            bot_reply = "Please ask about internships, placements, resumes, skills, or interviews."

        st.session_state.chat.append(("Bot", bot_reply))

# Display chat
for sender, message in st.session_state.chat:
    if sender == "You":
        st.markdown(f"**🧑 You:** {message}")
    else:
        st.markdown(f"**🤖 Bot:** {message}")
