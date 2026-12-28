
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\n========== VERITAS: BUZZFEED MODEL EVALUATION ==========")

# ==========================================
# 1. LOAD BUZZFEED DATASETS
# ==========================================

fake_data = pd.read_csv(
    "dataset/BuzzFeed_fake_news_content.csv"
)

real_data = pd.read_csv(
    "dataset/BuzzFeed_real_news_content.csv"
)

# Assign labels according to the dataset filenames
fake_data["expected_label"] = "FAKE"
real_data["expected_label"] = "REAL"

# Combine both datasets
data = pd.concat(
    [fake_data, real_data],
    ignore_index=True
)

print("\nTotal articles loaded:", len(data))

print("\n========== BUZZFEED LABEL VERIFICATION ==========")

print("\nExpected label distribution:")
print(data["expected_label"].value_counts())

print("\nFake dataset ID samples:")
print(
    data[data["expected_label"] == "FAKE"]["id"]
    .head(10)
    .to_string(index=False)
)

print("\nReal dataset ID samples:")
print(
    data[data["expected_label"] == "REAL"]["id"]
    .head(10)
    .to_string(index=False)
)

print("\nLabel and ID consistency:")

fake_id_check = data[
    data["expected_label"] == "FAKE"
]["id"].astype(str).str.startswith("Fake_").all()

real_id_check = data[
    data["expected_label"] == "REAL"
]["id"].astype(str).str.startswith("Real_").all()

print("FAKE labels match Fake_ IDs:", fake_id_check)
print("REAL labels match Real_ IDs:", real_id_check)

# ==========================================
# 2. CLEAN ARTICLE CONTENT
# ==========================================

data["title"] = data["title"].fillna("").astype(str)
data["text"] = data["text"].fillna("").astype(str)

data["content"] = (
    data["title"] + " " + data["text"]
).str.strip()


data = data[data["content"] != ""].copy()

# ==========================================
# DUPLICATE ARTICLE INVESTIGATION
# ==========================================

duplicates = data[
    data.duplicated(
        subset=["content"],
        keep=False
    )
].sort_values("content")

print("\n========== DUPLICATE ARTICLE CHECK ==========")

print("Duplicate records found:", len(duplicates))

if not duplicates.empty:

    for _, row in duplicates.iterrows():

        print("\nArticle ID:", row["id"])
        print("Expected label:", row["expected_label"])
        print("Title:", row["title"])

# Remove duplicate content
data = data.drop_duplicates(
    subset=["content"]
).copy()

print("\nArticles after cleaning:", len(data))


# ==========================================
# 3. LOAD EXISTING TRAINED MODELS
# ==========================================

model_data = joblib.load(
    "models/fake_news_model.pkl"
)

vectorizer = model_data["vectorizer"]
nb_model = model_data["nb_model"]
svm_model = model_data["svm_model"]

label_mapping = model_data["label_mapping"]

print("\nExisting models loaded successfully!")

print("Label mapping:", label_mapping)

# ==========================================
# 4. PREPARE EXPECTED LABELS
# ==========================================

name_to_label = {
    name: int(label)
    for label, name in label_mapping.items()
}

if set(name_to_label) != {"REAL", "FAKE"}:
    raise ValueError("Unexpected model label mapping!")

y_true = data["expected_label"].map(
    name_to_label
)

# ==========================================
# 5. TF-IDF TRANSFORMATION
# ==========================================

X_buzzfeed = vectorizer.transform(
    data["content"]
)

print("\nBuzzFeed feature shape:", X_buzzfeed.shape)

# ==========================================
# 6. NAIVE BAYES EVALUATION
# ==========================================

nb_predictions = nb_model.predict(X_buzzfeed)

nb_accuracy = accuracy_score(
    y_true,
    nb_predictions
)

print("\n========== NAIVE BAYES RESULTS ==========")

print("Accuracy:",
      round(nb_accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_true,
    nb_predictions,
    labels=[name_to_label["REAL"], name_to_label["FAKE"]],
    target_names=["REAL", "FAKE"],
    zero_division=0
))

print("Confusion Matrix:")

print(confusion_matrix(
    y_true,
    nb_predictions,
    labels=[name_to_label["REAL"], name_to_label["FAKE"]]
))

# ==========================================
# 7. LINEAR SVM EVALUATION
# ==========================================

svm_predictions = svm_model.predict(X_buzzfeed)

svm_accuracy = accuracy_score(
    y_true,
    svm_predictions
)

print("\n========== LINEAR SVM RESULTS ==========")

print("Accuracy:",
      round(svm_accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_true,
    svm_predictions,
    labels=[name_to_label["REAL"], name_to_label["FAKE"]],
    target_names=["REAL", "FAKE"],
    zero_division=0
))

print("Confusion Matrix:")

print(confusion_matrix(
    y_true,
    svm_predictions,
    labels=[name_to_label["REAL"], name_to_label["FAKE"]]
))

# ==========================================
# 8. MODEL COMPARISON
# ==========================================

print("\n========== MODEL COMPARISON ==========")

print("Naive Bayes Accuracy:",
      round(nb_accuracy * 100, 2), "%")

print("Linear SVM Accuracy:",
      round(svm_accuracy * 100, 2), "%")

# ==========================================
# 9. SAVE PREDICTION RESULTS
# ==========================================

data["NB_Prediction"] = [
    label_mapping[int(x)] for x in nb_predictions
]

data["SVM_Prediction"] = [
    label_mapping[int(x)] for x in svm_predictions
]

data["NB_Correct"] = (
    data["NB_Prediction"] == data["expected_label"]
)

data["SVM_Correct"] = (
    data["SVM_Prediction"] == data["expected_label"]
)

data.to_csv(
    "dataset/buzzfeed_evaluation_results.csv",
    index=False
)

print("\nEvaluation results saved successfully!")

print("\n========== VERITAS EVALUATION COMPLETED ==========")
