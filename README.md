# TF-IDF Text Vectorization Analysis

A Python project demonstrating TF-IDF (Term Frequency-Inverse Document Frequency) vectorization and analysis on classical literature texts from Project Gutenberg.

## 📋 Overview

This project showcases text preprocessing, feature extraction, and statistical analysis using scikit-learn's TF-IDF vectorizer. It automatically fetches literary texts, cleans them, removes stopwords, and identifies the most important terms based on TF-IDF scoring.

### Key Features

- **Automated text fetching** from Project Gutenberg
- **Text preprocessing** pipeline (lowercasing, punctuation removal, stopword filtering)
- **TF-IDF vectorization** using scikit-learn
- **Statistical analysis** of term importance and frequency
- **Term-specific analysis** with vocabulary mapping
- **Clean, documented code** suitable for learning and production use

## 🚀 Quick Start

### Prerequisites

- Python 3.7+
- pip (Python package manager)

### Installation

1. Clone this repository:

```bash
git clone https://github.com/yourusername/Modelisation-vectorielle-par-tf-idf.git
cd Modelisation-vectorielle-par-tf-idf
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

### Usage

Run the analysis:

```bash
python script.py
```

The script will:

1. Fetch "A Tale of Two Cities" by Charles Dickens from Project Gutenberg
2. Clean and preprocess the text
3. Remove English stopwords
4. Generate TF-IDF vectors
5. Display comprehensive analysis results

### Sample Output

```
================================================================================
FULL TF-IDF MATRIX
================================================================================
[DataFrame with TF-IDF scores for all terms]

================================================================================
TOP 10 MOST IMPORTANT TERMS (by TF-IDF score)
================================================================================
[Top 10 terms with highest TF-IDF scores]

================================================================================
COMPLETE VOCABULARY (word -> index mapping)
================================================================================
Total vocabulary size: XXXX unique terms

================================================================================
TERM-SPECIFIC ANALYSIS
================================================================================
✓ Term 'prison': Index=123, TF-IDF Score=0.045678
✓ Term 'death': Index=456, TF-IDF Score=0.032145
```

## 📚 Project Structure

```
Modelisation-vectorielle-par-tf-idf/
├── script.py              # Main analysis script
├── requirements.txt       # Project dependencies
├── README.md             # This file
├── LICENSE              # MIT License
└── .gitignore           # Git ignore rules
```

## 🔧 Dependencies

- **requests** (2.28+) - HTTP library for fetching remote content
- **nltk** (3.8+) - Natural Language Toolkit for NLP operations
- **scikit-learn** (1.0+) - Machine learning library for TF-IDF vectorization
- **pandas** (1.3+) - Data manipulation and analysis

## 📖 How TF-IDF Works

TF-IDF is a numerical statistic that reflects how important a word is to a document in a collection:

- **TF (Term Frequency)**: How often a term appears in the document
- **IDF (Inverse Document Frequency)**: How rare the term is across all documents

Higher TF-IDF scores indicate terms that are frequent in your document but rare overall—typically the most meaningful terms.

## 💡 Use Cases

- **Text analysis** - Understanding the most important concepts in documents
- **Information retrieval** - Finding relevant documents based on query terms
- **Machine learning** - Feature extraction for text classification
- **NLP research** - Baseline for more advanced text analysis techniques
- **Educational** - Learning fundamental NLP concepts

## 🔌 Extending the Project

### Analyze Different Texts

Modify the `GUTENBERG_URL` in the `main()` function to analyze different Project Gutenberg texts:

```python
# Example: Sherlock Holmes (file 1661)
GUTENBERG_URL = "https://www.gutenberg.org/files/1661/1661-0.txt"
```

### Customize Preprocessing

Edit the stopwords language in `remove_stopwords()`:

```python
filtered_words = remove_stopwords(words, language="french")  # for French texts
```

### Analyze Multiple Texts

Combine multiple texts and use TF-IDF for document comparison and classification.

## 🐛 Troubleshooting

**Issue: NLTK stopwords not found**

```python
# The script auto-downloads, but you can manually run:
python -c "import nltk; nltk.download('stopwords')"
```

**Issue: Connection timeout**

- Check your internet connection
- Project Gutenberg may have temporary service issues
- Try with a different text URL

**Issue: Memory error with large texts**

- Consider processing text in chunks
- Filter to specific sections before vectorization

## 📊 Example Analysis Workflow

```python
from script import fetch_text_from_url, clean_text, remove_stopwords, vectorize_text

# Custom workflow
url = "https://www.gutenberg.org/files/98/98-0.txt"
raw_text = fetch_text_from_url(url)
words = clean_text(raw_text)
filtered = remove_stopwords(words)
clean_text_str = " ".join(filtered)
matrix, vectorizer = vectorize_text(clean_text_str)
```

## 📝 Author

Your Name  
Date: 2024  
Educational/Research Project

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Project Gutenberg](https://www.gutenberg.org/) for providing free literary texts
- [scikit-learn](https://scikit-learn.org/) for TF-IDF implementation
- [NLTK](https://www.nltk.org/) for NLP resources

## 🤝 Contributing

Contributions are welcome! Please feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## ❓ Questions & Issues

If you encounter any issues or have questions, please open an [issue](https://github.com/yourusername/Modelisation-vectorielle-par-tf-idf/issues) on GitHub.

---

**Happy analyzing! 📊** If this project helped you, please consider starring ⭐ it!
