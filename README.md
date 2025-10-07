# Smart Resume Analyzer (from scratch)

This project is a minimal, **from-scratch** implementation of a resume analyzer using:
- Custom tokenizer (regex, simple lemmatizer)
- Custom TF-IDF vectorizer (no scikit-learn)
- Custom Multinomial Naive Bayes (from scratch)
- Rule-based section detection
- Skill matching per role
- Flask web app for uploading a resume and viewing a score

> Parsing libraries are used only for I/O (PyMuPDF for PDFs, python-docx for DOCX). No spaCy/NLTK/scikit-learn are used.
