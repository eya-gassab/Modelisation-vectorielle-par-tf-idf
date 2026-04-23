"""
TF-IDF Text Vectorization and Analysis Module

This module demonstrates TF-IDF (Term Frequency-Inverse Document Frequency) 
vectorization on classical literature texts. It performs text preprocessing,
feature extraction, and analyzes the most significant terms in the document.

Features:
    - Remote text fetching from Project Gutenberg
    - Text preprocessing (lowercasing, punctuation removal, stopword removal)
    - TF-IDF vectorization using scikit-learn
    - Statistical analysis of term importance
    - Word frequency ranking and vocabulary inspection

Dependencies:
    - requests: HTTP library for fetching remote content
    - nltk: Natural Language Toolkit for NLP operations
    - scikit-learn: Machine learning library for vectorization
    - pandas: Data manipulation and analysis library
    - re: Regular expressions for text processing

Example:
    Run the script to analyze a Project Gutenberg text and display:
    - Full TF-IDF matrix as a DataFrame
    - Top 10 most important terms
    - Complete vocabulary with term indices
    - Specific term occurrences (e.g., "prison", "death")

"""

import requests
import nltk
import re
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer


def fetch_text_from_url(url: str) -> str:
    """
    Fetch and preprocess raw text from a remote URL.
    
    Args:
        url (str): The URL to fetch text from (e.g., Project Gutenberg)
        
    Returns:
        str: The fetched text converted to lowercase
        
    Raises:
        requests.RequestException: If the HTTP request fails
        
    Example:
        >>> url = "https://www.gutenberg.org/files/98/98-0.txt"
        >>> text = fetch_text_from_url(url)
    """
    response = requests.get(url)
    response.raise_for_status()  # Raise exception for HTTP errors
    return response.text.lower()


def clean_text(raw_text: str) -> list:
    """
    Clean text by removing punctuation and extracting words.
    
    This function uses regex to extract word boundaries (\b\w+\b) which:
    - Removes all punctuation and special characters
    - Preserves only alphanumeric word characters
    - Maintains word separation
    
    Args:
        raw_text (str): Raw text potentially containing punctuation
        
    Returns:
        list: List of words without punctuation
        
    Note:
        The regex pattern \b\w+\b matches word boundaries and word characters
        
    Example:
        >>> text = "Hello, world! How are you?"
        >>> clean_text(text)
        ['hello', 'world', 'how', 'are', 'you']
    """
    # Extract words matching word boundary pattern (letters, digits, underscores)
    words = re.findall(r'\b\w+\b', raw_text)
    return words


def remove_stopwords(words: list, language: str = "english") -> list:
    """
    Filter out common stopwords from a list of words.
    
    Stopwords are frequently-occurring words (e.g., 'the', 'is', 'and') that
    typically don't carry significant semantic meaning. Removing them improves
    the quality of NLP analysis.
    
    Args:
        words (list): List of words to filter
        language (str): Language for stopwords (default: "english")
        
    Returns:
        list: Filtered list with stopwords removed
        
    Note:
        Automatically downloads NLTK stopwords if not already present
        
    Example:
        >>> words = ['the', 'quick', 'brown', 'fox', 'is', 'fast']
        >>> remove_stopwords(words)
        ['quick', 'brown', 'fox', 'fast']
    """
    # Download stopwords if not already available
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download("stopwords")
    
    # Convert to set for O(1) lookup performance
    stop_words = set(stopwords.words(language))
    
    # Filter words not in stopwords set
    filtered_words = [word for word in words if word not in stop_words]
    return filtered_words


def vectorize_text(text: str) -> tuple:
    """
    Convert cleaned text into TF-IDF vectors.
    
    TF-IDF reflects how important a word is to a document in a collection
    of documents. It gives high weight to terms that are frequent in the
    document but rare overall.
    
    Args:
        text (str): Cleaned text as a single string
        
    Returns:
        tuple: (tfidf_matrix, vectorizer) where:
            - tfidf_matrix: scipy sparse matrix of TF-IDF values
            - vectorizer: Fitted TfidfVectorizer object with vocabulary
            
    Example:
        >>> text = "word1 word2 word3 word1"
        >>> matrix, vec = vectorize_text(text)
    """
    vectorizer = TfidfVectorizer()
    
    # Fit the vectorizer and transform the text in one step
    tfidf_matrix = vectorizer.fit_transform([text])
    
    return tfidf_matrix, vectorizer


def analyze_results(tfidf_matrix, vectorizer, top_n: int = 10) -> None:
    """
    Analyze and display TF-IDF results with comprehensive statistics.
    
    This function:
    1. Converts sparse matrix to DataFrame for readable output
    2. Identifies and displays the top N most important terms
    3. Shows complete vocabulary mapping
    4. Extracts indices for specific terms of interest
    
    Args:
        tfidf_matrix: Sparse matrix of TF-IDF scores
        vectorizer: Fitted TfidfVectorizer containing vocabulary
        top_n (int): Number of top terms to display (default: 10)
        
    Note:
        Results are printed to stdout. Modify for different output formats.
    """
    # Convert sparse matrix to dense DataFrame for easier inspection
    print("\n" + "="*80)
    print("FULL TF-IDF MATRIX")
    print("="*80)
    df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=vectorizer.get_feature_names_out()
    )
    print(df)
    
    # Extract TF-IDF scores for the document
    scores = df.iloc[0]
    
    # Display top N most important terms
    print("\n" + "="*80)
    print(f"TOP {top_n} MOST IMPORTANT TERMS (by TF-IDF score)")
    print("="*80)
    top_terms = scores.sort_values(ascending=False).head(top_n)
    print(top_terms)
    
    # Display complete vocabulary
    print("\n" + "="*80)
    print("COMPLETE VOCABULARY (word -> index mapping)")
    print("="*80)
    vocabulary = vectorizer.vocabulary_
    print(f"Total vocabulary size: {len(vocabulary)} unique terms")
    print(vocabulary)
    
    # Analyze specific terms of interest
    print("\n" + "="*80)
    print("TERM-SPECIFIC ANALYSIS")
    print("="*80)
    terms_to_analyze = ["prison", "death"]
    
    for term in terms_to_analyze:
        term_idx = vocabulary.get(term)
        term_score = scores.get(term, 0.0)
        
        if term_idx is not None:
            print(f"✓ Term '{term}': Index={term_idx}, TF-IDF Score={term_score:.6f}")
        else:
            print(f"✗ Term '{term}': Not found in vocabulary")


def main() -> None:
    """
    Main execution pipeline for TF-IDF text analysis.
    
    Orchestrates the complete workflow:
    1. Fetch text from remote source
    2. Clean and preprocess text
    3. Remove stopwords
    4. Vectorize using TF-IDF
    5. Analyze and display results
    
    Note:
        The script analyzes "A Tale of Two Cities" by Charles Dickens
        (Project Gutenberg file 98)
    """
    print("Starting TF-IDF Text Vectorization Analysis...")
    print("-" * 80)
    
    # Configuration
    GUTENBERG_URL = "https://www.gutenberg.org/files/98/98-0.txt"
    
    # Step 1: Fetch raw text
    print("Fetching text from Project Gutenberg...")
    raw_text = fetch_text_from_url(GUTENBERG_URL)
    print(f"   ✓ Successfully fetched {len(raw_text)} characters")
    
    # Step 2: Clean text (remove punctuation)
    print("\nCleaning text (removing punctuation)...")
    words = clean_text(raw_text)
    print(f"   ✓ Extracted {len(words)} words")
    
    # Step 3: Remove stopwords
    print("\nRemoving stopwords...")
    filtered_words = remove_stopwords(words)
    print(f"   ✓ Reduced to {len(filtered_words)} meaningful words")
    
    # Step 4: Reconstruct clean text
    print("\nReconstructing cleaned text...")
    clean_text_str = " ".join(filtered_words)
    print(f"   ✓ Clean text ready ({len(clean_text_str)} characters)")
    
    # Step 5: Vectorize using TF-IDF
    print("\nVectorizing with TF-IDF...")
    tfidf_matrix, vectorizer = vectorize_text(clean_text_str)
    print(f"   ✓ Created sparse matrix with shape {tfidf_matrix.shape}")
    
    # Step 6: Analyze results
    print("\nAnalyzing results...")
    analyze_results(tfidf_matrix, vectorizer, top_n=10)
    
    print("\n" + "="*80)
    print("Analysis complete!")
    print("="*80)


if __name__ == "__main__":
    """
    Entry point for the script.
    
    When run directly (not imported), executes the main pipeline.
    This allows the module to be both executable and importable.
    """
    main()