# VERITAS — AI News Intelligence

**A news classification and investigation platform powered by Machine Learning, Natural Language Processing and Optical Character Recognition.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Database-003B57?logo=sqlite&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-00897B)
![OCR](https://img.shields.io/badge/OCR-Tesseract-673AB7)

## Overview

VERITAS is a news intelligence platform that helps users flag potentially misleading news by analysing its language patterns with machine learning and natural language processing.

The application integrates two supervised machine learning algorithms, Multinomial Naive Bayes and Linear Support Vector Machine, to analyse textual patterns and classify news articles. It also incorporates Optical Character Recognition for uploaded and camera-captured images, related news retrieval, persistent local scan history and interactive model performance visualisations within a unified web interface.

VERITAS is designed as a decision-support system that promotes informed news consumption, digital literacy and responsible information verification.

## Live Application

**Application:** [Launch VERITAS](https://veritas-ai-news-intelligence.streamlit.app/)

**Repository:** [GitHub — VERITAS AI News Intelligence](https://github.com/lakshayanatrayan220307/VERITAS-AI-News-Intelligence)

<!-- Add your screenshots to a screenshots/ folder, then remove this comment's opening and closing lines.
## Screenshots

![Dashboard](screenshots/dashboard.png)
![News Scanner](screenshots/scanner.png)
![Model Analytics](screenshots/analytics.png)
-->

## Problem Statement

The rapid growth of digital media and online communication platforms has significantly increased the circulation of misinformation. Traditional manual verification methods can be time-consuming and difficult to scale.

VERITAS addresses this challenge by providing an automated news classification platform that combines machine learning predictions with supplementary news investigation capabilities, enabling users to make more informed assessments of online information.

## Key Features

| Feature | Description |
|---|---|
| Intelligent News Scanner | Analyses news content using trained machine learning models. |
| Dual-Model Classification | Generates independent predictions using Naive Bayes and Linear SVM. |
| Text Analysis | Supports direct textual input for news classification. |
| Document Upload | Extracts and analyses content from TXT files. |
| Image and Camera Analysis | Extracts text from uploaded or captured images using Tesseract OCR. |
| Word Influence Explorer | Shows which words pushed the Linear SVM towards REAL or FAKE. |
| Prediction Agreement | Generates REAL, FAKE or CONFLICT results based on model agreement. |
| News Investigation | Retrieves related news coverage through NewsAPI. |
| Scan History | Records previous analyses using an SQLite database. |
| Model Analytics | Provides interactive visualisations of model performance and dataset distribution. |
| Interactive Interface | Custom cyber-intelligence design with an animated radar, pipeline walkthrough, live text readout and glitch transitions. |

## System Architecture

The application follows a modular machine learning architecture consisting of input acquisition, feature extraction, classification, result interpretation and supporting investigation.

```mermaid
flowchart TD
    A[User Input] --> B{Input Type}
    B --> C[Direct Text]
    B --> D[TXT File]
    B --> E[Image Upload]
    B --> Q[Camera Capture]
    E --> F[Tesseract OCR]
    Q --> F
    C --> G[Text Extraction]
    D --> G
    F --> G
    G --> H[TF-IDF Vectorization]
    H --> I[Multinomial Naive Bayes]
    H --> J[Linear SVM]
    I --> K[Prediction Comparison]
    J --> K
    K --> L[REAL / FAKE / CONFLICT]
    L --> M[Result Dashboard]
    M --> N[SQLite Scan History]
    M --> O[NewsAPI Investigation]
    O --> P[Related News Coverage]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Application Framework | Streamlit |
| Machine Learning | Scikit-learn |
| Natural Language Processing | TF-IDF Vectorization |
| Classification Algorithms | Multinomial Naive Bayes, Linear SVM |
| Data Processing | Pandas, NumPy |
| Data Visualisation | HTML, SVG, JavaScript, Matplotlib, Seaborn |
| Image Processing | Pillow |
| Optical Character Recognition | Tesseract OCR, Pytesseract |
| Database | SQLite |
| Model Serialization | Joblib |
| API Integration | NewsAPI, Requests |
| Interface Styling | HTML, CSS, JavaScript |
| Version Control | Git, GitHub |
| Deployment Platform | Streamlit Community Cloud |

## Machine Learning Methodology

### 1. Data Preprocessing

The WELFake dataset is processed to improve data consistency and suitability for machine learning.

The preprocessing pipeline includes:

- Handling missing values.
- Removing duplicate news content.
- Validating classification labels.
- Combining article titles and textual content.
- Performing a stratified training and testing split.

### 2. Feature Extraction

TF-IDF (Term Frequency–Inverse Document Frequency) converts unstructured textual content into numerical feature vectors.

The vectorizer configuration includes:

| Parameter | Configuration |
|---|---|
| Maximum Features | 50,000 |
| Stop Words | English |
| N-gram Range | Unigrams and Bigrams |
| Minimum Document Frequency | 2 |

This representation enables the classification algorithms to identify statistically relevant textual patterns.

### 3. Classification Models

#### Multinomial Naive Bayes

A probabilistic classification algorithm based on Bayes' theorem. It is particularly suitable for high-dimensional textual classification problems and provides computationally efficient predictions.

#### Linear Support Vector Machine

A supervised classification algorithm that identifies a decision boundary between classes in a high-dimensional feature space. Linear SVM is effective for sparse textual representations generated through TF-IDF.

### 4. Prediction Interpretation

VERITAS compares the independent predictions generated by both models.

| Naive Bayes | Linear SVM | Combined Result |
|---|---|---|
| REAL | REAL | REAL |
| FAKE | FAKE | FAKE |
| REAL | FAKE | CONFLICT |
| FAKE | REAL | CONFLICT |

The CONFLICT category indicates disagreement between the models and encourages further investigation rather than presenting an unsupported definitive classification.

## Dataset Information

### WELFake Dataset

The primary dataset is used for model training and internal evaluation.

| Attribute | Value |
|---|---:|
| Original Records | 72,134 |
| Records After Preprocessing | 63,678 |
| REAL-labelled Articles | 34,791 |
| FAKE-labelled Articles | 28,887 |
| Training Samples | 50,942 |
| Testing Samples | 12,736 |
| Training Split | 80% |
| Testing Split | 20% |
| TF-IDF Features | 50,000 |

> **Label note:** The label mapping was set by inspecting CSV samples, as the original WELFake documentation states a conflicting convention.

### BuzzFeed Dataset

A separate BuzzFeed dataset is used for external evaluation to examine the generalisation capabilities of the trained models.

The external evaluation consists of 178 articles after duplicate removal.

The BuzzFeed dataset is not used to train the classification models.

## Model Performance

### Internal Evaluation — WELFake

| Classification Model | Test Accuracy |
|---|---:|
| Multinomial Naive Bayes | 88.25% |
| Linear Support Vector Machine | **96.22%** |

### External Evaluation — BuzzFeed

| Classification Model | Test Accuracy |
|---|---:|
| Multinomial Naive Bayes | 52.25% |
| Linear Support Vector Machine | **65.73%** |

### Performance Analysis

Linear SVM performed better on both datasets. External accuracy was much lower (65.73% for SVM, 52.25% for Naive Bayes), so predictions on unfamiliar sources should be treated with caution.

The reduction in accuracy during external evaluation highlights the challenges associated with dataset distribution shifts, variations in writing styles, vocabulary and source characteristics.

These findings demonstrate the importance of evaluating machine learning models on independent datasets rather than relying exclusively on internal test accuracy.

## Application Modules

### Dashboard

Provides an interactive overview of the platform through a custom cyber-intelligence interface and animated visual elements.

### News Scanner

Supports direct text input, TXT file uploads, image uploads and camera capture. The text is vectorised with the trained TF-IDF vectorizer and classified by both models, with a word-level view of the SVM's decision.

### News Investigation

Integrates NewsAPI to retrieve relevant news articles from external sources. This functionality provides supplementary context for manual verification.

### Scan History

Stores previous news analyses using SQLite, allowing users to review and delete historical scan records.

### Model Analytics

Compares internal and external accuracy through animated rings, and shows the dataset class distribution as a clickable grid.

## Repository Structure

```text
VERITAS-AI-News-Intelligence/
│
├── app.py
├── train_model.py
├── evaluate_buzzfeed.py
├── news_investigator.py
│
├── models/
│   └── fake_news_model.pkl
│
├── requirements.txt
├── packages.txt
├── .gitignore
└── README.md
```

| File | Purpose |
|---|---|
| `app.py` | Main application, interface, classification, OCR, database operations and analytics. |
| `train_model.py` | Dataset preprocessing, feature extraction, model training and serialization. |
| `evaluate_buzzfeed.py` | Independent external model evaluation. |
| `news_investigator.py` | NewsAPI integration and related news retrieval. |
| `fake_news_model.pkl` | Serialized machine learning models and feature vectorizer. |
| `requirements.txt` | Python dependencies. |
| `packages.txt` | System-level dependencies required for OCR. |
| `.gitignore` | Excludes private credentials, datasets and unnecessary local files. |

## Installation and Local Setup

### Prerequisites

- Python 3.13
- Git
- Tesseract OCR
- NewsAPI key for the investigation module

### 1. Clone the Repository

```bash
git clone https://github.com/lakshayanatrayan220307/VERITAS-AI-News-Intelligence.git
cd VERITAS-AI-News-Intelligence
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Tesseract OCR

Install Tesseract OCR on the local operating system and ensure the executable is accessible.

On Windows, the application expects the following installation path:

```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

On Linux, including cloud deployment, the application finds Tesseract on the system path. System dependencies are listed in `packages.txt`.

### 5. Configure API Credentials

Create a `.streamlit` directory containing a `secrets.toml` file.

```toml
NEWS_API_KEY = "your_newsapi_key"
```

API credentials must remain private and must not be committed to version control.

### 6. Run the Application

```bash
streamlit run app.py
```

Access the application locally at:

```text
http://localhost:8501
```

The repository includes pretrained model artifacts. Model retraining is not required to launch the application.

## Model Training and Evaluation

To reproduce the training and evaluation process, obtain the corresponding WELFake and BuzzFeed datasets and place them inside a local `dataset/` directory using the filenames expected by the respective scripts.

Train the classification models:

```bash
python train_model.py
```

Perform external evaluation:

```bash
python evaluate_buzzfeed.py
```

Training datasets are intentionally excluded from the repository. Dataset access and usage are subject to their respective distribution terms.

## Security and Privacy

- API credentials are managed through Streamlit Secrets.
- Sensitive configuration files are excluded from version control.
- Local database files are excluded from the public repository.
- Database operations with user data use parameterized queries.
- Pretrained model artifacts should only be loaded from trusted sources.

## Limitations

- Machine learning predictions are based on learned textual patterns and do not independently establish factual accuracy.
- Classification performance may vary across unfamiliar datasets, domains and writing styles.
- OCR accuracy depends on image quality and text readability.
- Related news coverage does not constitute independent factual verification.
- News investigation depends on external API availability and usage limits.
- SQLite storage on cloud-hosted environments may not persist across application restarts.
- Scan history is shared: without user authentication, any visitor can view or delete stored scans. Do not submit private text.

## Future Enhancements

- Multilingual news classification.
- Transformer-based language models.
- Deeper explainability, such as sentence-level explanations.
- Continuous live-video news scanning.
- URL-based article extraction.
- User authentication and personalised scan history.
- Persistent cloud database integration.
- Advanced source credibility assessment.
- Improved cross-domain model generalisation.

## Responsible AI Statement

VERITAS is intended for educational, research and decision-support purposes.

The application provides machine learning-based classifications rather than definitive factual judgments. Users are encouraged to verify information through credible sources, independent evidence and established fact-checking organisations before drawing conclusions.

## Acknowledgements

This project acknowledges the contributions of the open-source machine learning and software development communities, the WELFake and BuzzFeed dataset providers, and the developers of Streamlit, Scikit-learn, Tesseract OCR, Plotly and NewsAPI.

## Author

**Lakshaya Natrayan Kalaiyarasi**

Department of Computer Science and Engineering  
Chennai Institute of Technology

**GitHub:** [lakshayanatrayan220307](https://github.com/lakshayanatrayan220307)

---

**VERITAS — AI News Intelligence**

*Promoting informed decisions through intelligent news analysis.*
