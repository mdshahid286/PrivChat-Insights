from collections import Counter
import emoji
from sklearn.feature_extraction.text import CountVectorizer


# -----------------------------
# Basic Message Statistics
# -----------------------------

def message_stats(df):

    return {
        "total_messages": len(df),
        "unique_users": df["User"].nunique(),
        "avg_messages_per_user": round(len(df) / df["User"].nunique(), 2)
    }


# -----------------------------
# Time-based Activity
# -----------------------------

def hourly_activity(df):
    return df.groupby("Hour").size()


def daily_activity(df):
    return df.groupby("Day").size()


def monthly_activity(df):
    return df.groupby("Month").size()


# -----------------------------
# Message Length Statistics
# -----------------------------

def message_length_stats(df):

    df["length"] = df["Message"].apply(len)

    return {
        "avg_length": round(df["length"].mean(), 2),
        "max_length": df["length"].max(),
        "min_length": df["length"].min()
    }


# -----------------------------
# Emoji Usage
# -----------------------------

def emoji_stats(df):

    emojis = []

    for msg in df["Message"]:
        emojis += [c for c in msg if c in emoji.EMOJI_DATA]

    return Counter(emojis).most_common(10)


# -----------------------------
# Links Shared
# -----------------------------

def link_count(df):
    return df["Message"].str.contains("http").sum()


# -----------------------------
# Media Messages
# -----------------------------

def media_count(df):
    return df["Message"].str.contains("media", case=False).sum()


# -----------------------------
# Most Active Users
# -----------------------------

def top_users(df):
    return df["User"].value_counts()


# -----------------------------
# Reply Interaction Patterns
# -----------------------------

def reply_patterns(df):

    pairs = []
    users = df["User"].tolist()

    for i in range(len(users) - 1):
        pairs.append((users[i], users[i + 1]))

    return Counter(pairs).most_common(10)


# -----------------------------
# Most Common Words
# -----------------------------

def common_words(df):

    words = " ".join(df["Cleaned"]).split()

    return Counter(words).most_common(20)


# -----------------------------
# Bigram Phrases
# -----------------------------

def bigrams(df):

    vec = CountVectorizer(ngram_range=(2, 2))

    X = vec.fit_transform(df["Cleaned"])

    counts = X.sum(axis=0)

    words = vec.get_feature_names_out()

    return sorted(
        zip(words, counts.tolist()[0]),
        key=lambda x: x[1],
        reverse=True
    )[:10]