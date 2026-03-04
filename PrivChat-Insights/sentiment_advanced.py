from nltk.sentiment.vader import SentimentIntensityAnalyzer

sia = SentimentIntensityAnalyzer()

hinglish_positive = [
"mast","badiya","acha","accha","awesome","sahi","super","love","great"
]

hinglish_negative = [
"bekar","bakwas","worst","faltu","bura","sad","hate","problem"
]

emoji_positive = ["😂","😍","😊","🔥","👍","❤️"]
emoji_negative = ["😡","😭","😞","👎"]

def detect_custom_sentiment(text):

    text_lower = text.lower()

    score = sia.polarity_scores(text_lower)["compound"]

    for w in hinglish_positive:
        if w in text_lower:
            score += 0.3

    for w in hinglish_negative:
        if w in text_lower:
            score -= 0.3

    for e in emoji_positive:
        if e in text:
            score += 0.2

    for e in emoji_negative:
        if e in text:
            score -= 0.2

    if score > 0.2:
        return "Positive"
    elif score < -0.2:
        return "Negative"
    else:
        return "Neutral"