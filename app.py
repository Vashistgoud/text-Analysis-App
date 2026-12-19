
from pathlib import Path
import string

import joblib
import nltk
import numpy as np
import pandas as pd
import streamlit as st

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Complete Text Analysis",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

DATASETS = {
    "spam": "Spam Detection.csv",
    "sentiment": "Sentiment Analysis.csv",
    "stress": "Stress Detection.csv",
    "hate": "Hate Content Detection.csv",
    "sarcasm": "Sarcasm Detection.csv"
}


# ==================================================
# 2. NLTK RESOURCE MANAGEMENT
# ==================================================

@st.cache_resource
def initialize_nltk():

    nltk_path = BASE_DIR / "nltk_data"
    nltk_path.mkdir(exist_ok=True)

    nltk.data.path.insert(0, str(nltk_path))

    for resource, package in [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords")
    ]:

        try:
            nltk.data.find(resource)

        except LookupError:

            if not nltk.download(
                package,
                download_dir=str(nltk_path),
                quiet=True
            ):
                raise RuntimeError(
                    f"Could not download {package}"
                )

    return set(stopwords.words("english"))


STOP_WORDS = initialize_nltk()
STEMMER = PorterStemmer()


# ==================================================
# 3. TEXT PREPROCESSING
# ==================================================

def transform_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    tokens = nltk.word_tokenize(text)

    cleaned = []

    for word in tokens:

        if (
            word.isalnum()
            and word not in STOP_WORDS
            and word not in string.punctuation
        ):

            cleaned.append(STEMMER.stem(word))

    return " ".join(cleaned)


# ==================================================
# 4. DATASET LOADING
# ==================================================

def read_dataset(filename):

    file_path = BASE_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {filename}"
        )

    df = pd.read_csv(
        file_path,
        encoding="ISO-8859-1"
    )

    if df.empty:
        raise ValueError(
            f"{filename} contains no records."
        )

    return df


def get_dataset_columns(task, df):

    if task == "spam":

        if df.shape[1] < 2:
            raise ValueError("Spam dataset needs two columns.")

        return df.iloc[:, 1], df.iloc[:, 0]

    elif task == "sentiment":

        if df.shape[1] < 2:
            raise ValueError("Sentiment dataset needs two columns.")

        return df.iloc[:, 0], df.iloc[:, 1]

    elif task == "stress":

        if df.shape[1] < 2:
            raise ValueError("Stress dataset needs text and target columns.")

        return df.iloc[:, 0], df.iloc[:, -1]

    elif task == "hate":

        if df.shape[1] < 4:
            raise ValueError("Hate dataset needs at least four columns.")

        return df.iloc[:, -1], df.iloc[:, 2]

    elif task == "sarcasm":

        if df.shape[1] < 2:
            raise ValueError("Sarcasm dataset needs two columns.")

        return df.iloc[:, 0], df.iloc[:, 1]


# ==================================================
# 5. MODEL TRAINING
# ==================================================

@st.cache_resource
def train_model(task, filename):

    df = read_dataset(filename)

    texts, labels = get_dataset_columns(task, df)

    dataset = pd.DataFrame({
        "text": texts,
        "label": labels
    })

    dataset = dataset.dropna()

    dataset["text"] = dataset["text"].astype(str)

    dataset = dataset[
        dataset["text"].str.strip() != ""
    ]

    dataset["processed_text"] = dataset["text"].apply(
        transform_text
    )

    dataset = dataset[
        dataset["processed_text"].str.strip() != ""
    ]

    if len(dataset) < 10:
        raise ValueError(
            "Not enough valid records to train this model."
        )

    X = dataset["processed_text"]
    y = dataset["label"]

    if task == "stress":

        y = pd.to_numeric(y, errors="coerce")

        valid = y.notna()

        X = X[valid]
        y = y[valid]

        if len(X) < 10:
            raise ValueError(
                "Not enough numeric stress labels."
            )

    else:

        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two classes."
            )

        counts = y.value_counts()

        stratify = (
            y if counts.min() >= 2 else None
        )

    # Split before fitting the vectorizer to prevent data leakage.

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        **(
            {"stratify": stratify}
            if task != "stress"
            else {}
        )
    )

    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    X_train_vector = vectorizer.fit_transform(X_train)

    X_test_vector = vectorizer.transform(X_test)

    if task == "stress":

        model = DecisionTreeRegressor(
            max_depth=20,
            min_samples_leaf=2,
            random_state=42
        )

        model.fit(X_train_vector, y_train)

        predictions = model.predict(X_test_vector)

        metric = mean_absolute_error(
            y_test,
            predictions
        )

        metric_name = "Mean Absolute Error"

    else:

        if task == "hate":

            model = RandomForestClassifier(
                n_estimators=200,
                max_depth=30,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )

        else:

            model = LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )

        model.fit(X_train_vector, y_train)

        predictions = model.predict(X_test_vector)

        metric = accuracy_score(
            y_test,
            predictions
        )

        metric_name = "Test Accuracy"

    return {
        "model": model,
        "vectorizer": vectorizer,
        "metric": metric,
        "metric_name": metric_name,
        "samples": len(dataset),
        "classes": list(model.classes_)
        if task != "stress"
        else None
    }


# ==================================================
# 6. PREDICTION FUNCTION
# ==================================================

def predict_text(text, trained_data):

    processed = transform_text(text)

    if not processed.strip():
        raise ValueError(
            "The message contains no usable words."
        )

    vector = trained_data["vectorizer"].transform(
        [processed]
    )

    model = trained_data["model"]

    prediction = model.predict(vector)[0]

    confidence = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(vector)[0]

        confidence = float(
            np.max(probabilities) * 100
        )

    return prediction, confidence


# ==================================================
# 7. SESSION STATE
# ==================================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==================================================
# 8. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🧠 Text Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Spam or Ham Detection",
        "Sentiment Analysis",
        "Stress Detection",
        "Hate and Offensive Content Detection",
        "Sarcasm Detection",
        "Prediction History"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Machine Learning Based Text Analysis"
)


# ==================================================
# 9. HOME PAGE
# ==================================================

if page == "Home":

    st.title("🧠 Complete Text Analysis App")

    st.write(
        "Analyze messages using machine learning "
        "and natural language processing."
    )

    st.info(
        "Choose an analysis feature from the sidebar "
        "to get started."
    )

    st.subheader("Available Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Spam Detection", "Available")

        st.caption("Identify spam and legitimate messages.")

    with col2:
        st.metric("Sentiment Analysis", "Available")

        st.caption("Identify positive and negative sentiment.")

    with col3:
        st.metric("Stress Detection", "Available")

        st.caption("Analyze text for stress-related patterns.")

    col4, col5 = st.columns(2)

    with col4:
        st.metric("Hate Detection", "Available")

        st.caption("Classify hate and offensive language.")

    with col5:
        st.metric("Sarcasm Detection", "Available")

        st.caption("Identify potentially sarcastic messages.")

    st.divider()

    st.subheader("Technology Stack")

    st.write(
        "Python | Streamlit | NLTK | Scikit-learn | "
        "Pandas | NumPy | TF-IDF"
    )


# ==================================================
# 10. ANALYSIS PAGE
# ==================================================

PAGES = {
    "Spam or Ham Detection": (
        "spam",
        "Spam or Ham Detection",
        "Spam Detection.csv"
    ),

    "Sentiment Analysis": (
        "sentiment",
        "Sentiment Analysis",
        "Sentiment Analysis.csv"
    ),

    "Stress Detection": (
        "stress",
        "Stress Detection",
        "Stress Detection.csv"
    ),

    "Hate and Offensive Content Detection": (
        "hate",
        "Hate and Offensive Content Detection",
        "Hate Content Detection.csv"
    ),

    "Sarcasm Detection": (
        "sarcasm",
        "Sarcasm Detection",
        "Sarcasm Detection.csv"
    )
}


if page in PAGES:

    task, title, filename = PAGES[page]

    st.title(f"🔍 {title}")

    st.write(
        "Enter your text below to analyze it "
        "using the trained machine-learning model."
    )

    try:

        with st.spinner("Loading and preparing the model..."):

            trained_data = train_model(task, filename)

        st.success("Model is ready!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Training Dataset Records",
                trained_data["samples"]
            )

        with col2:

            metric = trained_data["metric"]

            if task == "stress":
                display_metric = f"{metric:.4f}"
            else:
                display_metric = f"{metric * 100:.2f}%"

            st.metric(
                trained_data["metric_name"],
                display_metric
            )

        st.divider()

        with st.form(f"form_{task}"):

            user_text = st.text_area(
                "Enter your message:",
                placeholder="Type or paste your text here...",
                height=160
            )

            submitted = st.form_submit_button(
                "Analyze Text",
                use_container_width=True
            )

        if submitted:

            if not user_text.strip():

                st.warning(
                    "Please enter some text before analyzing."
                )

            else:

                with st.spinner("Analyzing your text..."):

                    prediction, confidence = predict_text(
                        user_text,
                        trained_data
                    )

                result = str(prediction).strip().lower()

                st.subheader("Analysis Result")

                if task == "spam":

                    if result == "spam" or result == "1":
                        st.error("🚨 Spam Message Detected")

                    else:
                        st.success("✅ Ham / Legitimate Message")

                elif task == "sentiment":

                    if result in ("0", "negative"):
                        st.warning("Negative Sentiment")

                    elif result in ("1", "positive"):
                        st.success("Positive Sentiment")

                    else:
                        st.info(f"Predicted class: {prediction}")

                elif task == "stress":

                    st.metric(
                        "Predicted Stress Score",
                        f"{float(prediction):.3f}"
                    )

                    st.info(
                        "This is a model score, not a clinical "
                        "assessment. Its interpretation depends "
                        "on the original dataset's label scale."
                    )

                elif task == "hate":

                    labels = {
                        "0": "Highly Offensive",
                        "1": "Offensive",
                        "2": "Non-Offensive"
                    }

                    label = labels.get(
                        result,
                        f"Predicted class: {prediction}"
                    )

                    if result == "0":
                        st.error(f"⚠️ {label}")

                    elif result == "1":
                        st.warning(f"⚠️ {label}")

                    else:
                        st.success(f"✅ {label}")

                elif task == "sarcasm":

                    if result in ("1", "true"):
                        st.warning("Sarcastic Text Detected")

                    elif result in ("0", "false"):
                        st.success("Non-Sarcastic Text")

                    else:
                        st.info(f"Predicted class: {prediction}")

                if confidence is not None:

                    st.write("Prediction Confidence")

                    st.progress(
                        min(1.0, max(0.0, confidence / 100))
                    )

                    st.write(f"{confidence:.2f}%")

                st.session_state.history.insert(
                    0,
                    {
                        "Analysis": title,
                        "Text": user_text,
                        "Prediction": str(prediction),
                        "Confidence": (
                            f"{confidence:.2f}%"
                            if confidence is not None
                            else "Not available"
                        )
                    }
                )

    except Exception as error:

        st.error(f"Unable to run this analysis: {error}")

        st.info(
            "Check the dataset filename, column order, "
            "data format and dependencies."
        )


# ==================================================
# 11. PREDICTION HISTORY
# ==================================================

if page == "Prediction History":

    st.title("📊 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download History as CSV",
            history_df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No predictions available yet. "
            "Start analyzing text to build your history."
        )


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.caption(
    "Complete Text Analysis App | Python | Streamlit | "
    "Natural Language Processing | Machine Learning"
)
