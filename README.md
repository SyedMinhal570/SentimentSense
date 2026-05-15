# 🧠 SentimentSense — ML Sentiment Analyzer

![Python](https://img.shields.io/badge/Python-3.14-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![Accuracy](https://img.shields.io/badge/Accuracy-89%25-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

A machine learning project that classifies movie reviews as **Positive** 😊 or **Negative** 😞 using Natural Language Processing (NLP) and Logistic Regression. Includes both a command-line tool and an interactive web interface built with **Streamlit**.

Built with ❤️ by [@SyedMinhal570](https://github.com/SyedMinhal570)

## 🎯 Key Features
- 📚 Complete ML pipeline: preprocessing → feature extraction → training → evaluation
- 🔠 NLP text cleaning: stopwords removal, stemming (NLTK)
- 📊 Confusion matrix heatmap (Seaborn)
- 💬 CLI predictor for quick sentiment checks
- 🌐 **Streamlit web app** for live interactive demo
- 🧠 Logistic Regression with TF-IDF (unigrams + bigrams)
- 📦 Clean, modular code with OOP

## 🛠️ Tech Stack
| Area          | Tool/Library           |
|---------------|------------------------|
| Language      | Python 3.14            |
| ML Framework  | scikit-learn           |
| NLP           | NLTK                   |
| Visualization | Matplotlib, Seaborn    |
| Data          | Pandas                 |
| Web App       | Streamlit              |

## 📁 Project Structure
```
SentimentSense/
├── data/                    # Dataset (not pushed)
│   └── reviews.csv
├── src/
│   ├── preprocess.py        # Text cleaning
│   ├── train.py             # Model training & evaluation
│   └── predict.py           # Inference logic
├── models/                  # Trained model binary (not pushed)
│   └── sentiment_model.pkl
├── app.py                   # Streamlit web interface
├── confusion_matrix.png     # Evaluation result
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/SyedMinhal570/SentimentSense.git
cd SentimentSense
```

### 2. Set up virtual environment
```bash
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the dataset
- Get the IMDB 50k Movie Reviews dataset from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews).
- Extract and rename the CSV to `reviews.csv`.
- Place it inside the `data/` folder.

### 5. Train the model
```bash
python src/train.py
```
You'll see a classification report and `confusion_matrix.png` will be generated.

### 6. Run the CLI tool
```bash
python src/predict.py
```
Example:
```
Enter a movie review: This film was absolutely brilliant!
Sentiment  : POSITIVE 😊
Confidence : 94.3%
```

### 7. Launch the web app
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501` and try it live!

## 📊 Results
| Metric     | Score  |
|------------|--------|
| Accuracy   | ~89%   |
| Precision  | ~89%   |
| Recall     | ~89%   |
| F1-score   | ~89%   |

## 📸 Sample Output
![Confusion Matrix](confusion_matrix.png)

## 🤝 Contributing
Pull requests are welcome. For major changes, please open an issue first.

## 📜 License
This project is licensed under the MIT License.