import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def parse_chat(file):

    data = file.read().decode("utf-8")
    lines = data.split("\n")

    dates = []
    times = []
    users = []
    messages = []

    pattern = r"(\d{1,2}/\d{1,2}/\d{2,4}),\s(\d{1,2}:\d{2}(?:\s[APMapm]{2})?)\s-\s([^:]+):\s(.+)"

    for line in lines:

        match = re.match(pattern, line)

        if match:
            dates.append(match.group(1))
            times.append(match.group(2))
            users.append(match.group(3))
            messages.append(match.group(4))

    df = pd.DataFrame({
        "Date": dates,
        "Time": times,
        "User": users,
        "Message": messages
    })

    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], errors="coerce")

    df["Hour"] = df["Datetime"].dt.hour
    df["Day"] = df["Datetime"].dt.day_name()
    df["Month"] = df["Datetime"].dt.month_name()
    df["Year"] = df["Datetime"].dt.year

    return df


def anonymize_users(df):

    unique_users = df['User'].unique()

    mapping = {}

    for i, user in enumerate(unique_users):
        mapping[user] = f"User{i+1} ({user})"

    df['User'] = df['User'].map(mapping)

    return df


def clean_text(text):

    text = re.sub(r"http\S+", "", text)  # remove links only
    text = text.lower()

    tokens = word_tokenize(text)

    tokens = [
        lemmatizer.lemmatize(w)
        for w in tokens
        if w not in stop_words
    ]

    return " ".join(tokens)


def preprocess_messages(df):

    df["Cleaned"] = df["Message"].apply(clean_text)

    df = df[df["Cleaned"].str.strip() != ""]

    df["Message_Length"] = df["Message"].str.len()

    return df