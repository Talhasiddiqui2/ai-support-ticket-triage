"""Dependency-free ticket triage using multinomial Naive Bayes."""
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import re

EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
WORDS = re.compile(r"[a-z]+")
STOP = {"a", "an", "the", "i", "my", "me", "to", "is", "it", "for", "and", "of", "can", "please", "on", "with", "in", "this", "that", "have", "not"}
DATA = Path(__file__).parent / "data"

def tokenize(text):
    """Discard email addresses, numbers, punctuation and common stop words."""
    return [word for word in WORDS.findall(EMAIL.sub(" ", text).lower()) if word not in STOP and len(word) > 1]

@dataclass(frozen=True)
class Result:
    category: str
    confidence: float
    known_token_ratio: float
    route: str
    alternatives: dict

class TicketClassifier:
    def __init__(self, threshold=0.72, min_coverage=0.40):
        if not 0 < threshold <= 1 or not 0 <= min_coverage <= 1:
            raise ValueError("Invalid routing thresholds")
        self.threshold, self.min_coverage = threshold, min_coverage
        self.counts, self.documents = defaultdict(Counter), Counter()
        self.vocabulary = set()
        self.totals = {}

    def fit(self, records):
        counts, documents = defaultdict(Counter), Counter()
        vocabulary = set()
        for record in records:
            label, text = record["category"], record["text"]
            if not isinstance(label, str) or not label.strip() or not isinstance(text, str):
                raise ValueError("Training records require category and text")
            tokens = tokenize(text)
            if not tokens:
                raise ValueError("Training record cannot be empty")
            counts[label].update(tokens)
            documents[label] += 1
            vocabulary.update(tokens)
        if len(documents) < 2 or not vocabulary:
            raise ValueError("At least two categories required")
        self.counts, self.documents, self.vocabulary = counts, documents, vocabulary
        self.totals = {label: sum(count.values()) for label, count in counts.items()}
        return self

    def predict(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 5000:
            raise ValueError("Ticket text must contain 1–5000 characters")
        if not self.documents:
            raise RuntimeError("Model must be trained first")
        all_tokens = tokenize(text)
        known = [token for token in all_tokens if token in self.vocabulary]
        coverage = len(known) / len(all_tokens) if all_tokens else 0
        total_docs = sum(self.documents.values())
        scores = {}
        for label in sorted(self.documents):
            value = math.log(self.documents[label] / total_docs)
            denominator = self.totals[label] + len(self.vocabulary)
            for token in known:
                value += math.log((self.counts[label][token] + 1) / denominator)
            scores[label] = value
        largest = max(scores.values())
        weights = {label: math.exp(score-largest) for label, score in scores.items()}
        normalizer = sum(weights.values())
        probabilities = {label: value/normalizer for label, value in weights.items()}
        ranked = sorted(probabilities, key=lambda label: (-probabilities[label], label))
        best = ranked[0]
        confidence = probabilities[best]
        route = best if known and confidence >= self.threshold and coverage >= self.min_coverage else "human-review"
        return Result(best if known else "unknown", round(confidence, 4) if known else 0.0,
                      round(coverage, 4), route, {label: round(probabilities[label], 4) for label in ranked})

def load_model():
    return TicketClassifier().fit(json.loads((DATA / "train.json").read_text()))

def evaluate(model, records):
    matrix = {label: Counter() for label in sorted(model.documents)}
    correct, routed, routed_correct = 0, 0, 0
    for record in records:
        result = model.predict(record["text"])
        label = record["category"]
        matrix.setdefault(label, Counter())[result.category] += 1
        correct += result.category == label
        if result.route != "human-review":
            routed += 1
            routed_correct += result.route == label
    total = len(records)
    return {"examples": total, "top_label_accuracy": round(correct/total, 4) if total else None,
            "auto_route_coverage": round(routed/total, 4) if total else None,
            "auto_route_accuracy": round(routed_correct/routed, 4) if routed else None,
            "human_review": total-routed, "confusion_matrix": {k: dict(v) for k,v in matrix.items()}}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket", nargs="?", help="Synthetic ticket text")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    model = load_model()
    if args.evaluate:
        output = evaluate(model, json.loads((DATA / "evaluation.json").read_text()))
    elif args.ticket:
        output = asdict(model.predict(args.ticket))
    else:
        parser.error("Provide ticket text or --evaluate")
    print(json.dumps(output, indent=2))
