import json
from typing import List, Dict

DEFAULT_RULES = {
    "invoices": ["invoice", "receipt", "payment", "paid", "amount due"],
    "social": ["facebook", "twitter", "instagram", "like", "follow"],
    "promotions": ["sale", "discount", "offer", "deal", "coupon"],
    "personal": ["hi ", "hello ", "cheers", "regards", "dear "],
    "support": ["support", "help", "ticket", "issue", "problem"],
}


def load_json(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(path: str, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def flatten_text(email: Dict) -> str:
    parts = []
    for k in ('subject', 'from', 'body'):
        v = email.get(k) or ''
        parts.append(str(v))
    return ' \n '.join(parts).lower()


def apply_rule_labels(email: Dict, rules: Dict[str, List[str]]) -> List[str]:
    txt = flatten_text(email)
    labels = []
    for label, keywords in rules.items():
        for kw in keywords:
            if kw.lower() in txt:
                labels.append(label)
                break
    return labels or ['uncategorized']


def build_rules_from_file(path: str) -> Dict[str, List[str]]:
    data = load_json(path)
    return {k: [str(x).lower() for x in v] for k, v in data.items()}


def train_ml_model(train_json: str):
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB

    samples = load_json(train_json)
    texts, labels = [], []
    for s in samples:
        texts.append(flatten_text(s))
        labels.append(s.get('label') or s.get('labels') or '')
    pipeline = Pipeline([('tfidf', TfidfVectorizer(ngram_range=(1,2), stop_words='english')),
                         ('nb', MultinomialNB())])
    pipeline.fit(texts, labels)
    return pipeline


def predict_ml(pipeline, emails: List[Dict]) -> List[str]:
    texts = [flatten_text(e) for e in emails]
    preds = pipeline.predict(texts)
    return list(preds)
