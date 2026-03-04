import pandas as pd
from collections import Counter

def basic_stats(df):

    total_messages = len(df)

    most_active = df['User'].value_counts().idxmax()

    positive_user = df[df['Sentiment']=="Positive"]['User'].value_counts().idxmax()

    negative_user = df[df['Sentiment']=="Negative"]['User'].value_counts().idxmax()

    return total_messages, most_active, positive_user, negative_user


def most_common_words(df):

    words = " ".join(df['Cleaned']).split()

    counter = Counter(words)

    return counter.most_common(10)