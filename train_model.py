
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\n========== VERITAS: AI NEWS INTELLIGENCE ==========")

# ==========================================
# 1. LOAD AND CLEAN DATASET
# ==========================================

data = pd.read_csv("dataset/WELFake_Dataset.csv")

data = data.drop(columns=["Unnamed: 0"])
data = data.dropna(subset=["label"])

data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")

data["content"] = (
    data["title"].astype(str) + " " +
    data["text"].astype(str)
).str.strip()

data = data[data["content"] != ""]

data["label"] = pd.to_numeric(
    data["label"], errors="coerce"
)

data = data.dropna(subset=["label"])
data = data[data["label"].isin([0, 1])].copy()
data["label"] = data["label"].astype(int)

data = data.drop_duplicates(
    subset=["title", "text"]
).copy()

print("\nCleaned dataset:", data.shape)
print("\nLabel distribution:")
print(data["label"].value_counts())


# ==========================================
# VERIFY DATASET LABEL MAPPING
# ==========================================

print("\n========== LABEL MAPPING VERIFICATION ==========")

for label in sorted(data["label"].unique()):

    print(f"\nLABEL: {label}")

    samples = data[data["label"] == label]["title"].head(10)

    for title in samples:
        print("-", title)

print("\n========== RANDOM LABEL SAMPLES ==========")

for label in [0, 1]:
    print(f"\nLABEL {label}:")
    samples = data[data["label"] == label].sample(
        n=5, random_state=42
    )

    for _, row in samples.iterrows():
        print("TITLE:", row["title"])
        print("TEXT:", str(row["text"])[:300])
        print("-" * 50)

print("\n========== DATASET LABEL CHECK ==========")

print(data.groupby("label").agg(
    total_articles=("text", "count"),
    empty_titles=("title", lambda x: x.eq("").sum()),
    sample_titles=("title", lambda x: list(x.head(3)))
))

# ==========================================
# 2. SEPARATE INPUT AND OUTPUT
# ==========================================

X = data["content"]
y = data["label"]

# ==========================================
# 3. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining articles:", len(X_train))
print("Testing articles:", len(X_test))

# ==========================================
# 4. TF-IDF VECTORIZATION
# ==========================================

print("\n========== TF-IDF VECTORIZATION ==========")

vectorizer = TfidfVectorizer(
    max_features=50000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("Training feature shape:", X_train_tfidf.shape)
print("Testing feature shape:", X_test_tfidf.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))

# ==========================================
# 5. TRAIN NAIVE BAYES
# ==========================================

print("\n========== TRAINING NAIVE BAYES ==========")

nb_model = MultinomialNB()

nb_model.fit(X_train_tfidf, y_train)

nb_pred = nb_model.predict(X_test_tfidf)

nb_accuracy = accuracy_score(y_test, nb_pred)

print("\nNaive Bayes Accuracy:",
      round(nb_accuracy * 100, 2), "%")

# ==========================================
# 6. TRAIN LINEAR SVM
# ==========================================

print("\n========== TRAINING LINEAR SVM ==========")

svm_model = LinearSVC(
    C=1.0,
    max_iter=5000,
    random_state=42
)

svm_model.fit(X_train_tfidf, y_train)

print("Linear SVM training completed!")

# ==========================================
# 7. SVM PREDICTIONS
# ==========================================

svm_pred = svm_model.predict(X_test_tfidf)

# ==========================================
# 7A. MODEL PREDICTION DISTRIBUTION CHECK
# ==========================================

print("\n========== PREDICTION DISTRIBUTION CHECK ==========")

print("\nActual test labels:")
print(y_test.value_counts().sort_index())

print("\nNaive Bayes predictions:")
print(pd.Series(nb_pred).value_counts().sort_index())

print("\nLinear SVM predictions:")
print(pd.Series(svm_pred).value_counts().sort_index())

print("\nModel agreement:")
print(
    "Agreement:",
    round((nb_pred == svm_pred).mean() * 100, 2),
    "%"
)

print("\nSVM decision score range:")
print("Minimum:", svm_model.decision_function(X_test_tfidf).min())
print("Maximum:", svm_model.decision_function(X_test_tfidf).max())

print("\n====================================================")

# ==========================================
# 8. SVM EVALUATION
# ==========================================

print("\n========== LINEAR SVM EVALUATION ==========")

svm_accuracy = accuracy_score(y_test, svm_pred)

print("\nLinear SVM Accuracy:",
      round(svm_accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, svm_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, svm_pred))

# ==========================================
# 9. MODEL COMPARISON
# ==========================================

print("\n========== MODEL COMPARISON ==========")

print("Naive Bayes Accuracy:",
      round(nb_accuracy * 100, 2), "%")

print("Linear SVM Accuracy:",
      round(svm_accuracy * 100, 2), "%")

# ==========================================
# 10. SAVE BOTH MODELS
# ==========================================

joblib.dump(
    {
        "vectorizer": vectorizer,
        "nb_model": nb_model,
        "svm_model": svm_model,

        "label_mapping": {
            0: "REAL",
            1: "FAKE"
        },

        "label_mapping_note": (
            "Mapping inferred from inspected CSV samples. "
            "Original dataset documentation has a conflicting convention."
        )
    },
    "models/fake_news_model.pkl"
)
print("\nBoth models saved successfully!")

print("\n========== VERITAS TRAINING COMPLETED ==========")
