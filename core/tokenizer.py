import re, os

# Load stopwords from file next to this module
STOPWORDS = set()
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(HERE, "stopwords.txt"), "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w:
                STOPWORDS.add(w)
except Exception:
    # fallback minimal set
    STOPWORDS = {"the","is","are","a","an","and","of","to","in","on","for","with","by","as","at","from","that","this","it","be","or"}

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-\+\.\#]*")

def simple_lemmatize(token: str) -> str:
    '''
    Very small heuristic lemmatizer: strips common suffixes if reasonable.
    '''
    t = token.lower()
    # Do not strip short tokens
    if len(t) <= 3:
        return t

    # common verb forms
    for suf in ["ing", "ed", "ies"]:
        if t.endswith(suf) and len(t) > len(suf) + 2:
            if suf == "ies":
                return t[:-3] + "y"
            return t[:-len(suf)]
    # plural s/es
    if t.endswith("es") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and len(t) > 3 and not t.endswith(("ss","us")):
        return t[:-1]
    return t

def tokenize(text: str):
    return TOKEN_PATTERN.findall(text or "")

def preprocess_text(text: str):
    tokens = tokenize(text or "")
    norm = []
    for tok in tokens:
        t = simple_lemmatize(tok)
        # keep tokens like c++, .net, but stopword-filter after lemmatize
        if t not in STOPWORDS and len(t) >= 2:
            norm.append(t)
    return norm

def join_for_vectorizer(tokens):
    # Join tokens back to a space-separated string for vectorizer
    return " ".join(tokens)
