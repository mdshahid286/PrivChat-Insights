<div align="center">

# PrivChat Insights

### WhatsApp Conversation Analytics & Natural Language Processing

**Transform unstructured chat exports into meaningful, interactive insights.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-NLP-386641?style=for-the-badge)

[Overview](#overview) · [Architecture](#system-architecture) · [Methodology](#technical-methodology) · [Installation](#getting-started) · [Limitations](#limitations-and-roadmap)

</div>

## Overview

PrivChat Insights is a Python-based text mining and conversation analytics application that converts exported WhatsApp conversations into structured data and visual summaries. It combines natural language processing (NLP), descriptive statistics, unsupervised machine learning and interactive visualization to explore communication activity, sentiment categories, recurring vocabulary and conversation themes.

The application accepts a UTF-8 WhatsApp text export and processes it through a modular pipeline built with Pandas, NLTK and scikit-learn. Streamlit presents the results in a browser-based dashboard. No external LLM API is required by the current analysis pipeline.

> **Project status:** Educational analytics prototype. Use synthetic or consented conversations only. The existing user-labeling function retains original participant names; it does not provide true anonymization.

## Problem statement

Chat exports are unstructured logs rather than analysis-ready datasets. Manually reviewing long conversations makes it difficult to identify aggregate activity patterns, common themes and frequently used expressions. PrivChat Insights demonstrates how a reproducible text-mining workflow can convert such logs into interpretable statistics without requiring a trained supervised classifier or a commercial analytics service.

## Key features

| Module | Functionality |
|---|---|
| Chat ingestion | Upload a WhatsApp `.txt` export and extract date, time, participant and message fields |
| Text preprocessing | URL removal, lowercasing, tokenization, English stop-word filtering and lemmatization |
| Overview | Parsed message count, participant count, link-containing messages and media-keyword matches |
| Participation | Message counts grouped by participant |
| Interaction patterns | Frequencies of consecutive sender pairs |
| Temporal analytics | Hour-of-day, weekday and calendar-month message distributions |
| Sentiment analysis | Positive, neutral and negative classifications using VADER |
| Message length | Mean, maximum and minimum character count |
| Emoji analytics | Top ten detected individual emoji characters |
| Vocabulary mining | Top twenty cleaned words and top ten bigrams |
| Word cloud | Visual representation of frequent cleaned terms |
| Topic discovery | TF-IDF vectorization and K-Means clustering with representative keywords |

An additional experimental sentiment module combines VADER with hand-written Hinglish and emoji rules. It is present in the repository but not connected to the current dashboard.

## System architecture

```mermaid
flowchart TD
    A[Consented or synthetic WhatsApp TXT export] --> B[Streamlit upload]
    B --> C[Regex parsing and Pandas DataFrame]
    C --> D[Participant labeling and datetime features]
    D --> E[NLTK text preprocessing]
    E --> F[VADER sentiment classification]
    F --> G[Descriptive and temporal statistics]
    F --> H[Word counts and bigrams]
    F --> I[TF-IDF and K-Means]
    F --> J[Word cloud generation]
    G --> K[Streamlit dashboard]
    H --> K
    I --> K
    J --> K
```

The application follows a modular, single-process architecture: Streamlit coordinates ingestion and display, while separate Python modules implement text transformation, statistical aggregation, sentiment classification and visualization. There is no database or separately deployed REST backend in the current source.

## Technology stack

| Technology | Role |
|---|---|
| Python | Core programming language and orchestration |
| Streamlit | File upload, dashboard layout, metrics, charts and tables |
| Pandas | Tabular data representation, datetime conversion and group-by aggregation |
| NLTK | Tokenization, English stop words, WordNet lemmatization and VADER |
| scikit-learn | CountVectorizer, TfidfVectorizer and KMeans |
| Python `re` | Pattern-based parsing and URL removal |
| `collections.Counter` | Frequency analysis |
| Matplotlib | Rendering the word cloud figure |
| WordCloud | Frequency-based word cloud visualization |
| emoji | Emoji character recognition |

NumPy, Seaborn, TextBlob and Plotly are also listed in `requirements.txt`; they are not directly used by the main dashboard pipeline reviewed here.

## Technical methodology

### 1. Parsing and structured data extraction

`preprocessing.py` reads the uploaded file as UTF-8 and examines each line with a regular expression. Matching records are converted into a Pandas DataFrame. The accepted pattern resembles this fictional example:

```text
12/01/2025, 09:30 - Participant A: The project meeting is tomorrow.
12/01/2025, 09:31 - Participant B: Great, I will prepare the slides.
```

The parser recognizes slash-separated dates, a time with optional AM/PM, a hyphen separator and a sender followed by a colon. Unmatched lines are skipped. It combines date and time with `pd.to_datetime(..., errors="coerce")`, then derives hour, weekday, month and year.

| Column | Meaning |
|---|---|
| `Date`, `Time` | Original parsed date and time strings |
| `User` | Participant label (currently includes original name) |
| `Message` | Original message text |
| `Datetime` | Converted timestamp; invalid values become NaT |
| `Hour`, `Day`, `Month`, `Year` | Derived temporal features |
| `Cleaned` | NLP-preprocessed text |
| `Message_Length` | Character length of the original message |
| `Sentiment` | VADER-based categorical label |

### 2. NLP preprocessing

The cleaning pipeline removes URLs matching `http\S+`, converts text to lowercase, tokenizes with NLTK, removes English stop words and applies the WordNet lemmatizer. Tokens are joined into cleaned text. Rows whose cleaned text is empty are filtered out.

This reduces vocabulary variation for word-frequency analysis and clustering. However, punctuation is not explicitly removed and the same preprocessing is used for VADER, which may lose useful sentiment signals such as capitalization or negation. A future version should preserve a separate raw-text sentiment pipeline.

### 3. Lexicon-based sentiment analysis (VADER)

VADER (Valence Aware Dictionary and sEntiment Reasoner) calculates a compound polarity score from text using a predefined sentiment lexicon and linguistic heuristics. The current implementation applies it to the `Cleaned` column.

| Compound score `c` | Label |
|---|---|
| `c > 0.05` | Positive |
| `c < -0.05` | Negative |
| Otherwise | Neutral |

The boundary values ±0.05 are neutral in this implementation. VADER is a lexicon-based method, not a custom-trained deep learning model. These labels describe estimated textual tone, not a person's emotional state, mental health, personality or intentions.

`sentiment_advanced.py` experiments with additional lexical and emoji adjustments for Hinglish text. The experimental module is not used by `app.py`, and its accuracy has not been benchmarked.

### 4. Word and bigram frequency analysis

Unigram frequency is obtained by splitting cleaned text and counting occurrences with `Counter`. The dashboard returns the twenty most common terms.

For phrase analysis, `CountVectorizer(ngram_range=(2, 2))` creates a sparse document-term matrix containing consecutive two-token phrases. Summing the columns yields corpus-level bigram counts, which are sorted to obtain the ten most frequent phrases. This reveals repeated expressions rather than only individual keywords.

### 5. TF-IDF feature representation

Topic discovery converts cleaned messages into sparse numerical vectors using `TfidfVectorizer(max_features=500)`. TF-IDF increases the relative influence of terms that are frequent in a document but uncommon across the corpus.

With the default scikit-learn smoothing, the inverse document frequency is:

$$
\operatorname{idf}(t)=\log\left(\frac{1+N}{1+\operatorname{df}(t)}\right)+1
$$

The raw term frequency is multiplied by IDF and vectors are L2-normalized by default. Here, $N$ is the number of messages and $\operatorname{df}(t)$ counts messages containing term $t$.

### 6. Unsupervised topic discovery using K-Means

K-Means groups message vectors by minimizing within-cluster squared Euclidean distances:

$$
J=\sum_{j=1}^{k}\sum_{x_i\in C_j}\|x_i-\mu_j\|_2^2
$$

The current configuration uses three clusters by default and `n_init=10`. After fitting, the implementation sorts each centroid's feature weights and returns up to five leading keywords per cluster. This is keyword-based topic discovery, not LDA, neural topic modeling or semantic embedding retrieval. Cluster numbers are arbitrary, and the absence of a fixed random seed means outputs may vary between runs.

### 7. Descriptive and temporal analytics

Pandas `groupby` and `value_counts` aggregate message frequency by sender, hour, weekday and month. Counts are calculated after preprocessing filters, so they need not match the total number of lines in the original export. Month names pool matching months across years.

Message lengths are character counts, not word counts. Link and media counters count messages containing the corresponding substring, rather than individual links or verified attachments.

The interaction module counts consecutive pairs of senders in file order, including repeated senders. These are adjacency statistics, not confirmed replies or evidence of personal relationships.

### 8. Visualization

Streamlit displays KPI cards, bar charts, tables and extracted topics. WordCloud renders frequent cleaned tokens into an 800 × 400 visual, which is displayed with Matplotlib. The charts support exploratory interpretation but do not establish causal or psychological conclusions.

## Repository structure

```text
PrivChat-Insights/                 # Repository root
└── PrivChat-Insights/             # Application directory
    ├── app.py                     # Streamlit dashboard
    ├── preprocessing.py           # Parsing and text transformation
    ├── sentiment.py               # Active VADER classifier
    ├── sentiment_advanced.py      # Experimental Hinglish/emoji rules
    ├── topic_model.py             # TF-IDF and K-Means
    ├── chat_statistics.py         # Activity and frequency analytics
    ├── analytics.py               # Additional statistics helpers
    ├── participation.py           # Participation helper
    ├── visualization.py           # Word cloud generation
    ├── setup.py                   # NLTK resource downloader
    └── requirements.txt           # Python dependencies
```

## Getting started

### Prerequisites

- Python 3.10+ recommended (a minimum version is not declared in the repository).
- Git and pip.
- Internet access for the initial dependency and NLTK resource downloads.
- A synthetic or consented WhatsApp `.txt` export matching the parser format.

### 1. Clone and enter the application directory

```bash
git clone https://github.com/mdshahid286/PrivChat-Insights.git
cd PrivChat-Insights/PrivChat-Insights
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies and NLTK resources

```bash
python -m pip install -r requirements.txt
python setup.py
```

`setup.py` downloads `punkt`, `stopwords`, `wordnet` and `vader_lexicon`. If a newer NLTK release reports a missing `punkt_tab` resource, run:

```bash
python -m nltk.downloader punkt_tab
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`). Upload a compatible `.txt` file, then explore the dashboard sections. No API keys are required. Do not commit private chat exports to GitHub.

## Privacy and responsible use

The current pipeline runs on the machine hosting Streamlit. When run locally, it does not explicitly transmit chat messages to an external AI inference API. A remotely hosted Streamlit instance, however, receives the uploaded file on its server.

The function named `anonymize_users` currently produces labels in the format `User1 (original name)`. This is not anonymization or effective de-identification. Message content remains available and may itself contain personal information. The repository does not establish encryption, access control, retention guarantees or a formal privacy audit.

Use synthetic data or obtain informed permission from all relevant participants before analyzing a conversation. Avoid publishing individual-level statistics or drawing conclusions about people from estimated sentiment or message frequency. For public demos, use fictional content and remove identifiers before upload.

## Verification checklist

No automated test suite was found in the reviewed repository. Before sharing a deployment, verify with synthetic fixtures that:

- A supported chat format produces the expected number of parsed records.
- Both 12-hour and 24-hour timestamps are interpreted correctly, including ambiguous dates.
- Invalid, empty and multiline inputs are handled without crashing.
- NLTK resources load successfully and sentiment thresholds match the documented rules.
- Bigram and topic extraction handle small or empty vocabularies.
- Participant identities and sensitive text do not appear in public outputs.

These are suggested checks, not a claim that the project has passed them. No classification accuracy or clustering benchmark is supplied in the repository.

## Limitations and roadmap

| Current limitation | Proposed improvement |
|---|---|
| Original names retained in participant labels | Replace labels with non-identifying aliases; redact sensitive message content |
| Single-line regex parsing | Support multiline messages, additional export formats and explicit locale/date handling |
| Counts calculated after text filtering | Preserve separate raw and cleaned data views |
| English stop words and basic VADER | Evaluate multilingual sentiment on labeled, consented datasets |
| Three fixed clusters and no random seed | Adaptive cluster count, deterministic configuration and clustering evaluation |
| Short or empty datasets may cause failures | Validate input and guard empty vocabularies and insufficient samples |
| Adjacent senders treated as reply patterns | Rename metric and avoid unsupported reply inference |
| Unpinned dependencies and committed cache files | Pin compatible versions and add cache exclusions to `.gitignore` |
| No formal privacy or performance evaluation | Add synthetic fixtures, automated tests and documented privacy threat assessment |

## Author and contributions

Maintained by [mdshahid286](https://github.com/mdshahid286).

For contributions, use synthetic test data, describe changes in a pull request and avoid including private conversation exports. No root license file was established by this review; consult the repository owner before redistribution.

---

<div align="center">

**PrivChat Insights — Text Mining · NLP · Unsupervised Learning · Data Visualization**

</div>
