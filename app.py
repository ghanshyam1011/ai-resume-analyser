from flask import Flask, render_template, request, redirect, jsonify
import os
import json
import tempfile
import logging
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import core modules
from core.parser import extract_text_from_file
from core.tokenizer import preprocess_text, join_for_vectorizer, extract_skills
from core.tfidf import TfidfVectorizerCustom
from core.nb import MultinomialNB
from core.metrics import cosine_similarity
from core.skills import SkillMatcher
from core.sections import extract_sections
from core.scorer import compute_score_and_feedback

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# ---- Configuration ----
BASE_DIR = Path(__file__).parent.absolute()
DATASET_DIR = BASE_DIR / "dataset"
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'doc', 'txt'}

# ---- Load datasets ----
try:
    with open(DATASET_DIR / "roles.json", "r", encoding="utf-8") as f:
        ROLES = json.load(f)
    
    with open(DATASET_DIR / "role_descriptions.json", "r", encoding="utf-8") as f:
        ROLE_DESCRIPTIONS = json.load(f)
    
    # Add any missing roles to descriptions
    for role in ROLES.keys():
        if role not in ROLE_DESCRIPTIONS:
            ROLE_DESCRIPTIONS[role] = f"A professional {role} role requiring relevant skills and experience."

except Exception as e:
    logger.error(f"Error loading dataset files: {str(e)}")
    raise

# Initialize components
skill_matcher = SkillMatcher(ROLES)

# ---- Build training corpus ----
def load_training_data() -> Tuple[List[str], List[str]]:
    """Load and prepare training data for the classifier."""
    train_texts = []
    train_labels = []
    
    # Load from samples if available
    samples_path = DATASET_DIR / "samples" / "train.jsonl"
    if samples_path.exists():
        try:
            with open(samples_path, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    train_texts.append(obj["text"])
                    train_labels.append(obj["label"])
        except Exception as e:
            logger.warning(f"Error loading training samples: {str(e)}")
    
    # Add role descriptions to corpus for better vocabulary coverage
    for role, desc in ROLE_DESCRIPTIONS.items():
        train_texts.append(desc)
        train_labels.append(role)
    
    return train_texts, train_labels

def initialize_vectorizer() -> Tuple[TfidfVectorizerCustom, Dict[str, Any]]:
    """Initialize and train the TF-IDF vectorizer."""
    train_texts, train_labels = load_training_data()
    
    # Preprocess texts
    preprocessed_docs = [preprocess_text(t) for t in train_texts]
    docs_for_vectorizer = [join_for_vectorizer(tokens) for tokens in preprocessed_docs]
    
    # Initialize TF-IDF vectorizer with enhanced parameters
    vectorizer = TfidfVectorizerCustom(
        min_df=1,  # Minimum document frequency for terms
        max_df=0.9,  # Maximum document frequency (90% of documents)
        ngram_range=(1, 1),  # Start with unigrams only for simplicity
        stop_words='english'  # Use English stop words
    )
    
    try:
        X = vectorizer.fit_transform(docs_for_vectorizer)
        logger.info(f"Vectorizer initialized with {X.shape[1]} features")
    except Exception as e:
        logger.error(f"Error initializing vectorizer: {str(e)}")
        raise
    
    # Prepare label mapping
    label_set = sorted(list(set(train_labels)))
    label_to_idx = {l: i for i, l in enumerate(label_set)}
    y = [label_to_idx[l] for l in train_labels]
    
    return vectorizer, {
        'label_set': label_set,
        'label_to_idx': label_to_idx,
        'y': y,
        'docs': docs_for_vectorizer
    }

# Initialize vectorizer and classifier
vectorizer, vectorizer_data = initialize_vectorizer()

# Train a simple classifier
try:
    nb = MultinomialNB(alpha=0.1)  # Smaller alpha for less smoothing
    X = vectorizer.transform(vectorizer_data['docs'])
    
    # Ensure X is in the correct format (dense array)
    if hasattr(X, 'toarray'):
        X = X.toarray()
    
    nb.fit(X, vectorizer_data['y'])
    logger.info(f"Classifier trained successfully on {X.shape[0]} samples with {X.shape[1]} features")
except Exception as e:
    logger.error(f"Error training classifier: {str(e)}", exc_info=True)
    raise

# Precompute role vectors from role descriptions
role_vectors = {}
for role, desc in ROLE_DESCRIPTIONS.items():
    rtoks = preprocess_text(desc)
    rdoc = join_for_vectorizer(rtoks)
    rvec = vectorizer.transform([rdoc])[0]
    role_vectors[role] = rvec

@app.route("/", methods=["GET"])
def index():
    return render_template("upload.html", roles=list(ROLES.keys()))

@app.route("/analyze", methods=["POST"])
def analyze():
    if "resume" not in request.files:
        return redirect("/")
    file = request.files["resume"]
    selected_role = request.form.get("role")  # could be "Auto-detect" or a specific role

    # Save to temp and extract text
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        file.save(tmp.name)
        path = tmp.name

    text = extract_text_from_file(path, filename=file.filename)
    os.unlink(path)  # delete temp

    # Preprocess
    tokens = preprocess_text(text)
    doc_for_vec = join_for_vectorizer(tokens)
    vec = vectorizer.transform([doc_for_vec])[0]

    # Auto-detect role via NB (top class)
    proba = nb.predict_proba([vec])[0]
    idx_to_label = {i: l for i, l in enumerate(vectorizer_data['label_set'])}
    ranked = sorted([(idx_to_label[i], p) for i, p in enumerate(proba)], key=lambda x: x[1], reverse=True)
    detected_role, detected_conf = ranked[0]

    # Choose role
    role_to_use = detected_role if selected_role == "Auto-detect" else selected_role

    # Role similarity
    role_vec = role_vectors.get(role_to_use)
    sim = cosine_similarity(vec, role_vec) if role_vec is not None else 0.0

    # Sections
    sections = extract_sections(text)

    # Skill matching
    matched, missing, coverage = skill_matcher.match(tokens, role_to_use)

    # Compute final score + feedback
    score, details, recs = compute_score_and_feedback(similarity=sim, coverage=coverage, sections=sections, missing_skills=missing)

    # Convert sets to sorted lists for consistent display
    matched_skills = sorted(list(matched)) if matched else []
    missing_skills = sorted(list(missing)) if missing else []
    
    # Prepare results
    result = {
        "selected_role": role_to_use,
        "auto_detected_role": detected_role,
        "auto_detect_confidence": round(float(detected_conf), 4),
        "similarity_to_role": round(float(sim), 4),
        "skill_coverage": round(float(coverage), 4),
        "score": int(score),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "sections_found": list(sections.keys()),
        "details": details,
        "recommendations": recs[:8],
    }

    return render_template("result.html", result=result, roles=list(ROLES.keys()))

if __name__ == "__main__":
    app.run(debug=True)
