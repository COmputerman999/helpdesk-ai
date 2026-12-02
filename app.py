
from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="centered"
)


# --------------------------------------------------
# App Title and Description
# --------------------------------------------------

st.title("🎧 HelpDesk AI")

st.write(
    "Welcome to HelpDesk AI! This beginner-friendly AI "
    "application automatically classifies support requests "
    "into Technology, Billing, or Account Access."
)

st.divider()


# --------------------------------------------------
# Dataset Loading and Validation
# --------------------------------------------------

DATA_PATH = Path(__file__).parent / "tickets.csv"


def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "The file tickets.csv could not be found. "
            "Please place it in the same folder as app.py."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = ["request", "category"]

    # Check required columns
    if not all(column in df.columns for column in required_columns):
        raise ValueError(
            "The CSV must contain the columns "
            "'request' and 'category'."
        )

    # Keep only the required columns
    df = df[required_columns].copy()

    # Check for missing values
    if df.isnull().any().any():
        raise ValueError(
            "The dataset contains missing values. "
            "Please correct tickets.csv."
        )

    # Convert values to strings and remove whitespace
    df["request"] = df["request"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()

    # Check for blank values
    if (df["request"] == "").any() or (df["category"] == "").any():
        raise ValueError(
            "The dataset contains blank requests or categories."
        )

    # Expected category counts
    expected_counts = {
        "Technology": 30,
        "Billing": 30,
        "Account Access": 30
    }

    # Check total number of requests
    if len(df) != 90:
        raise ValueError(
            f"Expected exactly 90 requests, but found {len(df)}."
        )

    # Check category counts
    actual_counts = df["category"].value_counts().to_dict()

    if actual_counts != expected_counts:
        raise ValueError(
            "The dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return df


# --------------------------------------------------
# Cached Model Training and Evaluation
# --------------------------------------------------

@st.cache_data
def train_and_evaluate(csv_contents):

    from io import StringIO

    df = pd.read_csv(StringIO(csv_contents))

    X = df["request"]
    y = df["category"]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    # Train using training data only
    model.fit(X_train, y_train)

    # Evaluate using testing data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test)


# --------------------------------------------------
# Load Dataset and Train Model
# --------------------------------------------------

try:

    df = load_dataset()

    csv_contents = DATA_PATH.read_text(encoding="utf-8")

    model, accuracy, test_size = train_and_evaluate(
        csv_contents
    )

except FileNotFoundError as error:

    st.error(f"📁 {error}")
    st.stop()

except (ValueError, pd.errors.ParserError, UnicodeError) as error:

    st.error(f"⚠️ Dataset error: {error}")
    st.stop()


# --------------------------------------------------
# Dataset Overview
# --------------------------------------------------

st.header("📊 Dataset Overview")

st.write(
    "The AI model learns from 90 fictional support requests."
)

category_counts = (
    df["category"]
    .value_counts()
    .reindex(
        ["Technology", "Billing", "Account Access"],
        fill_value=0
    )
)

overview = pd.DataFrame({
    "Category": category_counts.index,
    "Number of Requests": category_counts.values
})

st.dataframe(
    overview,
    hide_index=True,
    use_container_width=True
)

st.metric(
    label="Total Support Requests",
    value=len(df)
)

st.divider()


# --------------------------------------------------
# Model Performance
# --------------------------------------------------

st.header("🤖 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        label="Test Accuracy",
        value=f"{accuracy:.1%}"
    )

with col2:
    st.metric(
        label="Test Examples",
        value=test_size
    )

st.info(
    "Accuracy measures how often the model correctly "
    "classified fictional requests in the testing dataset. "
    "It does not measure confidence in an individual prediction."
)

st.divider()


# --------------------------------------------------
# Request Classification
# --------------------------------------------------

st.header("📝 Classify a Support Request")

st.write(
    "Enter a support request below and let the AI "
    "predict its category."
)

user_request = st.text_area(
    "Enter your support request:",
    height=180,
    placeholder=(
        "Example: My laptop keeps freezing "
        "whenever I open multiple applications."
    )
)

if st.button(
    "🔍 Classify Request",
    use_container_width=True,
    type="primary"
):

    if not user_request.strip():

        st.warning(
            "Please enter a support request before "
            "clicking Classify Request."
        )

    else:

        prediction = model.predict(
            [user_request.strip()]
        )[0]

        st.subheader("Classification Result")

        if prediction == "Technology":
            st.success(f"💻 Predicted Category: {prediction}")

        elif prediction == "Billing":
            st.success(f"💳 Predicted Category: {prediction}")

        elif prediction == "Account Access":
            st.success(f"🔐 Predicted Category: {prediction}")


st.divider()


# --------------------------------------------------
# Example Support Requests
# --------------------------------------------------

st.header("💡 Example Support Requests")

st.write("Try entering one of these examples:")

examples = [
    "My computer keeps crashing whenever I open applications.",
    "I was charged twice for my monthly subscription.",
    "I forgot my password and cannot access my account."
]

for example in examples:
    st.markdown(f"- {example}")


st.divider()


# --------------------------------------------------
# How It Works
# --------------------------------------------------

st.header("⚙️ How It Works")

st.markdown("""
1. **Load the Data:** The application reads 90 fictional
   support requests from tickets.csv.

2. **Validate the Data:** It checks the required columns,
   missing values, and category counts.

3. **Split the Dataset:** The data is divided into 80%
   training data and 20% testing data using stratification.

4. **Convert Text into Numbers:** TF-IDF converts written
   requests into numerical features the model can understand.

5. **Train the AI Model:** Logistic Regression learns
   patterns from the training requests.

6. **Evaluate the Model:** Test accuracy measures how well
   the model classifies unseen fictional requests.

7. **Predict New Requests:** Users can enter a request
   and receive a predicted support category.
""")


st.divider()


# --------------------------------------------------
# Privacy and Disclaimer
# --------------------------------------------------

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may "
    "still receive a category."
)

st.caption(
    "User requests are processed in memory for classification. "
    "This application does not save user requests or send "
    "them to external services."
)
