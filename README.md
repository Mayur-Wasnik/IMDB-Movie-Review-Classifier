# IMDB Movie Reviews Classification

## Project Overview
This project implements a machine learning pipeline to classify IMDB movie reviews as positive or negative using Naive Bayes classification with TF-IDF vectorization.

## Dataset
- **train_data.csv**: Training dataset containing movie reviews and their sentiment labels
- **test_data.csv**: Test dataset for model evaluation
- Column '0': Review text
- Column '1': Label (1 = Positive, 0 = Negative)

## Project Structure
```
├── imdb_movie_classifier.ipynb  # Main analysis notebook
├── train_data.csv             # Training data
├── test_data.csv              # Test data
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Download required NLTK data:
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
```

## Methodology

### Text Preprocessing
- Remove non-alphabetic characters
- Convert to lowercase
- Tokenization
- Remove stopwords (English)
- Lemmatization using WordNetLemmatizer

### Feature Extraction
- TF-IDF Vectorization to convert text into numerical features

### Model Training
- Algorithm: Multinomial Naive Bayes
- Training set size: All available training data
- Evaluation: Classification report and confusion matrix on test data

## Results
The model evaluation includes:
- Classification Report (Precision, Recall, F1-Score)
- Confusion Matrix

## Dependencies
- pandas: Data manipulation and analysis
- numpy: Numerical computations
- scikit-learn: Machine learning algorithms and metrics
- nltk: Natural language processing

## Usage
Open and run `imdb_movie_classifier.ipynb` in Jupyter Notebook to execute the full pipeline.

## Author
Created for IMDB Movie Reviews sentiment analysis task.

## Project Insights
This project demonstrates effective sentiment analysis through proper text preprocessing and TF-IDF feature extraction. The Multinomial Naive Bayes classifier provides a robust baseline for binary classification tasks. The combination of lemmatization and stopword removal significantly improves model performance by focusing on meaningful content words, making this approach valuable for production sentiment analysis systems.
