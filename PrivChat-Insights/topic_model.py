from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

def topic_extraction(texts, num_topics=3):

    # remove empty messages
    texts = [t for t in texts if t.strip() != ""]

    if len(texts) == 0:
        return [["No meaningful text found"]]

    vectorizer = TfidfVectorizer(max_features=500)
    X = vectorizer.fit_transform(texts)

    model = KMeans(n_clusters=num_topics, n_init=10)
    model.fit(X)

    terms = vectorizer.get_feature_names_out()
    clusters = model.cluster_centers_.argsort()[:, ::-1]

    topic_keywords = []

    for i in range(num_topics):
        keywords = [terms[ind] for ind in clusters[i, :5]]
        topic_keywords.append(keywords)

    return topic_keywords