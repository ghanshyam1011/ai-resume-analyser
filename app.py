from flask import Flask, render_template, request, redirect
import os, json, tempfile
from core.parser import extract_text_from_file
from core.tokenizer import preprocess_text, join_for_vectorizer
from core.tfidf import TfidfVectorizerCustom
from core.nb import MultinomialNB
from core.metrics import cosine_similarity
from core.skills import SkillMatcher
from core.sections import extract_sections
from core.scorer import compute_score_and_feedback

app = Flask(__name__)

# ---- Load datasets ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

with open(os.path.join(DATASET_DIR, "roles.json"), "r", encoding="utf-8") as f:
    ROLES = json.load(f)

with open(os.path.join(DATASET_DIR, "role_descriptions.json"), "r", encoding="utf-8") as f:
    ROLE_DESCRIPTIONS = json.load(f)

# Skill matcher
skill_matcher = SkillMatcher(ROLES)

# ---- Build training corpus ----
# We combine role descriptions + tiny sample training texts for initial vocab/training
train_texts = []
train_labels = []
samples_path = os.path.join(DATASET_DIR, "samples", "train.jsonl")
if os.path.exists(samples_path):
    with open(samples_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            train_texts.append(obj["text"])
            train_labels.append(obj["label"])

# Add role descriptions to corpus (label them with role name just for vocabulary richness)
for role, desc in ROLE_DESCRIPTIONS.items():
    train_texts.append(desc)
    train_labels.append(role)

# Preprocess texts
preprocessed_docs = [preprocess_text(t) for t in train_texts]
docs_for_vectorizer = [join_for_vectorizer(tokens) for tokens in preprocessed_docs]

# Fit TF-IDF on the small corpus
vectorizer = TfidfVectorizerCustom(min_df=1)
X = vectorizer.fit_transform(docs_for_vectorizer)

# Train a simple Multinomial NB on this tiny dataset
label_set = sorted(list(set(train_labels)))
label_to_idx = {l: i for i, l in enumerate(label_set)}
y = [label_to_idx[l] for l in train_labels]

nb = MultinomialNB(alpha=1.0)
nb.fit(X, y)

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
    idx_to_label = {i: l for l, i in label_to_idx.items()}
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

    # Prepare results
    result = {
        "selected_role": role_to_use,
        "auto_detected_role": detected_role,
        "auto_detect_confidence": round(float(detected_conf), 4),
        "similarity_to_role": round(float(sim), 4),
        "skill_coverage": round(float(coverage), 4),
        "score": int(score),
        "matched_skills": matched,
        "missing_skills": missing,
        "sections_found": list(sections.keys()),
        "details": details,
        "recommendations": recs[:8],
    }

    return render_template("result.html", result=result, roles=list(ROLES.keys()))

if __name__ == "__main__":
    app.run(debug=True)
