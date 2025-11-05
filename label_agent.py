#!/usr/bin/env python3
import argparse
import json
import os
import re
from typing import List, Dict

try:
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.model_selection import train_test_split
except Exception:
    Pipeline = None  # ML mode will check this

DEFAULT_RULES = {
    "invoices": ["invoice", "receipt", "payment", "paid", "amount due"],
    "social": ["facebook", "twitter", "instagram", "like", "follow"],
    "promotions": ["sale", "discount", "offer", "deal", "coupon"],
    "personal": ["hi ", "hello ", "cheers", "regards", "dear "],
    "support": ["support", "help", "ticket", "issue", "problem"],
}

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path: str, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def flatten_text(email: Dict) -> str:
    parts = []
    for k in ("subject", "from", "body"):
        v = email.get(k) or ""
        parts.append(str(v))
    return " \n ".join(parts).lower()

def apply_rule_labels(email: Dict, rules: Dict[str, List[str]]) -> List[str]:
    txt = flatten_text(email)
    labels = []
    for label, keywords in rules.items():
        for kw in keywords:
            if kw.lower() in txt:
                labels.append(label)
                break
    return labels or ["uncategorized"]

def build_rules_from_file(path: str) -> Dict[str, List[str]]:
    data = load_json(path)
    # Expect {"label": ["kw1","kw2",...], ...}
    return {k: [str(x).lower() for x in v] for k, v in data.items()}

def train_ml_model(train_json: str):
    if Pipeline is None:
        raise RuntimeError("scikit-learn not available. Install scikit-learn to use ML mode.")
    samples = load_json(train_json)
    texts, labels = [], []
    for s in samples:
        texts.append(flatten_text(s))
        labels.append(s.get("label") or s.get("labels") or "")
    pipeline = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english")),
                         ("nb", MultinomialNB())])
    pipeline.fit(texts, labels)
    return pipeline

def predict_ml(pipeline, emails: List[Dict]) -> List[str]:
    texts = [flatten_text(e) for e in emails]
    preds = pipeline.predict(texts)
    return list(preds)

def main():
    p = argparse.ArgumentParser(description="Local email labelling agent (no mailbox connection).")
    p.add_argument("--input", "-i", required=True, help="Input JSON file with emails (list of {id,subject,body,from})")
    p.add_argument("--mode", "-m", choices=("rule", "ml"), default="rule", help="Labeling mode")
    p.add_argument("--rules", "-r", help="Optional JSON file with rules (label->list of keywords).")
    p.add_argument("--train", "-t", help="If using ml mode: training JSON file with labeled samples (each sample must include 'label').")
    p.add_argument("--model-out", help="If using ml mode: path to save trained model (pickle).")
    p.add_argument("--model-in", help="Use an existing trained model (pickle) for ml mode.")
    p.add_argument("--output", "-o", required=True, help="Output JSON path (will include predicted_labels field).")
    args = p.parse_args()

    emails = load_json(args.input)
    if not isinstance(emails, list):
        raise SystemExit("Input file must be a JSON array of emails")

    if args.mode == "rule":
        rules = DEFAULT_RULES.copy()
        if args.rules:
            rules = build_rules_from_file(args.rules)
        for e in emails:
            e["predicted_labels"] = apply_rule_labels(e, rules)
        save_json(args.output, emails)
        print(f"Wrote {len(emails)} labeled emails to {args.output} (rule-based).")
        return

    # ML mode
    if Pipeline is None:
        raise SystemExit("scikit-learn not installed. pip install scikit-learn")

    model = None
    if args.model_in:
        import pickle
        with open(args.model_in, "rb") as f:
            model = pickle.load(f)
    elif args.train:
        model = train_ml_model(args.train)
        if args.model_out:
            import pickle
            with open(args.model_out, "wb") as f:
                pickle.dump(model, f)

    if model is None:
        raise SystemExit("No model available. Provide --train to train or --model-in to load a model.")

    preds = predict_ml(model, emails)
    for e, lbl in zip(emails, preds):
        e["predicted_labels"] = [lbl] if lbl else ["uncategorized"]
    save_json(args.output, emails)
    print(f"Wrote {len(emails)} labeled emails to {args.output} (ML).")

if __name__ == "__main__":
    main()
