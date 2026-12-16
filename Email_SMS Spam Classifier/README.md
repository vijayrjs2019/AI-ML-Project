# 📧 Email/SMS Spam Classifier

## 📌 Project Overview

**Email/SMS Spam Classifier** is a Machine Learning and Natural Language Processing (NLP) project designed to identify whether a given SMS or email message is **Spam** or **Not Spam (Ham)**.

The application analyzes text messages using NLP techniques, text preprocessing, TF-IDF vectorization, and a Multinomial Naive Bayes classification model to predict spam messages.

The project provides a simple and interactive web interface built using Streamlit, allowing users to enter messages and instantly receive classification results.

## 🚀 Key Features

- **Spam Detection** – Classifies SMS and email messages as Spam or Not Spam.
- **Text Preprocessing** – Cleans text by converting it to lowercase, tokenizing, removing special characters, and eliminating stopwords.
- **Tokenization** – Uses NLTK to split text into individual words.
- **Stopword Removal** – Removes commonly used words that provide limited classification value.
- **Stemming** – Uses Porter Stemmer to reduce words to their root forms.
- **TF-IDF Vectorization** – Converts processed text into numerical features using `TfidfVectorizer`.
- **Machine Learning Model** – Uses `MultinomialNB` for spam classification.
- **Interactive Interface** – Provides a user-friendly Streamlit application.
- **Real-Time Prediction** – Predicts whether a message is spam or legitimate.

## 🧠 Machine Learning Workflow

1. **Data Collection** – Load the SMS spam dataset containing messages and their corresponding labels.
2. **Data Cleaning** – Remove unnecessary columns, handle missing values, and eliminate duplicate records.
3. **Exploratory Data Analysis (EDA)** – Analyze spam and ham message distributions and identify patterns.
4. **Text Preprocessing** – Convert text to lowercase and remove punctuation, special characters, and unnecessary spaces.
5. **Tokenization** – Split messages into individual words using NLTK.
6. **Stopword Removal** – Remove common English stopwords.
7. **Stemming** – Apply Porter Stemmer to normalize words.
8. **Feature Extraction** – Convert text into numerical features using TF-IDF.
9. **Train/Test Split** – Divide the dataset into training and testing sets.
10. **Model Training** – Train a Multinomial Naive Bayes classifier.
11. **Model Evaluation** – Evaluate model performance using accuracy, precision, recall, and F1-score.
12. **Model Serialization** – Save the trained model and TF-IDF vectorizer using Pickle.
13. **Deployment** – Integrate the trained model into a Streamlit web application for real-time predictions.

## 🤖 Model Details

| Component | Approach |
|---|---|
| Problem Type | Binary Classification |
| Algorithm | Multinomial Naive Bayes |
| NLP Library | NLTK |
| Text Vectorization | TF-IDF |
| Feature Extraction | TfidfVectorizer |
| Tokenization | NLTK Word Tokenizer |
| Stopword Removal | NLTK |
| Stemming | Porter Stemmer |
| Model Serialization | Pickle |
| Prediction Output | Spam / Not Spam |

## 🛠️ Technology Stack

- **Python** – Core programming language.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical computations.
- **Scikit-learn** – Machine Learning model training and evaluation.
- **NLTK** – Natural Language Processing and text preprocessing.
- **TF-IDF** – Text feature extraction.
- **MultinomialNB** – Naive Bayes classification algorithm.
- **Streamlit** – Interactive web application development.
- **Pickle** – Saving and loading the trained ML model and vectorizer.

## 📊 Model Evaluation Metrics

The model performance can be evaluated using:

- **Accuracy** – Measures the percentage of correctly classified messages.
- **Precision** – Measures how many messages predicted as spam are actually spam.
- **Recall** – Measures how many actual spam messages are correctly identified.
- **F1-Score** – Harmonic mean of precision and recall.
- **Confusion Matrix** – Shows correct and incorrect classification results.

## 💻 Application

**Application Name:** Email/SMS Spam Classifier

**Purpose:** Detect unwanted spam messages and distinguish them from legitimate messages using NLP and Machine Learning.

**Application Type:** Streamlit Web Application

**Prediction Categories:**
- 🚨 Spam
- ✅ Not Spam (Ham)

## ⚙️ Run the Streamlit Application Locally

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <your-project-folder>
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

Windows Command Prompt:

```bash
venv\Scripts\activate
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively:

```bash
pip install streamlit pandas numpy scikit-learn nltk
```

### 5. Download NLTK Resources

```python
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## 📁 Repository Structure

A typical project structure:

```text
sms-spam-classifier/
│
├── app.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── README.md
│
├── dataset/
│   └── spam.csv
│
└── notebooks/
    └── spam_classifier.ipynb
```

Update the structure to match your actual repository files.

## 🔍 Example Predictions

| Input Message | Prediction |
|---|---|
| Congratulations! You won a free prize. Claim now! | Spam |
| You have won a free lottery. Click here. | Spam |
| Hey, are we meeting tomorrow? | Not Spam |
| Your appointment is scheduled for tomorrow. | Not Spam |

## ⚠️ Important Notes

- Use the same Scikit-learn version for training and deployment whenever possible.
- The saved model and TF-IDF vectorizer must be compatible.
- Apply identical text preprocessing during training and prediction.
- Download the required NLTK resources before running the application.
- Do not load Pickle files from untrusted sources.

## 🚀 Future Improvements

- Support multiple languages for spam detection.
- Add email spam detection through email integrations.
- Experiment with Logistic Regression, SVM, and Random Forest.
- Compare model performance using different evaluation metrics.
- Add spam probability/confidence visualization.
- Improve the Streamlit interface with interactive charts.
- Deploy the application using Streamlit Community Cloud or Render.

## 👨‍💻 Author

**Vijay Verma**

Machine Learning | Natural Language Processing | Python | Django | FastAPI | React.js