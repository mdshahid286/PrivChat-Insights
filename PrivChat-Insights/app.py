import streamlit as st

from preprocessing import *
from sentiment import *
from topic_model import *
from visualization import *

from chat_statistics import *

# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="PrivChat Insights",
    layout="wide"
)

# -----------------------------
# Styling
# -----------------------------

st.markdown("""
<style>

.main {
background-color:#f8fafc;
}

h1 {
color:#2563eb;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------
# Title
# -----------------------------

st.title("📊 PrivChat Insights Dashboard")

uploaded_file = st.file_uploader("Upload WhatsApp Chat (.txt)")


# -----------------------------
# Processing Chat
# -----------------------------

if uploaded_file:

    df = parse_chat(uploaded_file)
    df = anonymize_users(df)
    df = preprocess_messages(df)
    df = sentiment_analysis(df)

    # -----------------------------
    # Top Overview Metrics
    # -----------------------------

    stats = message_stats(df)

    links = link_count(df)
    media = media_count(df)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Messages", stats["total_messages"])
    col2.metric("Users", stats["unique_users"])
    col3.metric("Links Shared", links)
    col4.metric("Media Messages", media)

    st.divider()

    # -----------------------------
    # User Analytics
    # -----------------------------

    st.subheader("👥 User Activity")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Most Talkative Users")
        st.bar_chart(top_users(df))

    with col2:
        st.write("Reply Interaction Patterns")
        st.table(reply_patterns(df))

    st.divider()

    # -----------------------------
    # Time Analytics
    # -----------------------------

    st.subheader("⏰ Time-based Activity")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("Hourly Activity")
        st.bar_chart(hourly_activity(df))

    with col2:
        st.write("Daily Activity")
        st.bar_chart(daily_activity(df))

    with col3:
        st.write("Monthly Activity")
        st.bar_chart(monthly_activity(df))

    st.divider()

    # -----------------------------
    # Sentiment Analysis
    # -----------------------------

    st.subheader("😊 Sentiment Distribution")

    st.bar_chart(df["Sentiment"].value_counts())

    st.divider()

    # -----------------------------
    # Message Length Stats
    # -----------------------------

    length_stats = message_length_stats(df)

    col1, col2, col3 = st.columns(3)

    col1.metric("Avg Message Length", round(length_stats["avg_length"],2))
    col2.metric("Longest Message", length_stats["max_length"])
    col3.metric("Shortest Message", length_stats["min_length"])

    st.divider()

    # -----------------------------
    # Emoji Usage
    # -----------------------------

    st.subheader("😀 Emoji Usage")

    st.table(emoji_stats(df))

    st.divider()

    # -----------------------------
    # Common Words
    # -----------------------------

    st.subheader("🔤 Most Common Words")

    st.table(common_words(df))

    st.divider()

    # -----------------------------
    # Bigram Phrases
    # -----------------------------

    st.subheader("🧠 Common Phrases (Bigrams)")

    st.table(bigrams(df))

    st.divider()

    # -----------------------------
    # Word Cloud
    # -----------------------------

    st.subheader("☁️ Word Cloud")

    wc_fig = create_wordcloud(" ".join(df["Cleaned"]))

    st.pyplot(wc_fig)

    st.divider()

    # -----------------------------
    # Topic Extraction
    # -----------------------------

    st.subheader("🧩 Conversation Topics")

    topics = topic_extraction(df["Cleaned"])

    for i, t in enumerate(topics):
        st.write(f"Topic {i+1}: {', '.join(t)}")