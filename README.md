# AI Support Ticket Triage

A lightweight NLP portfolio project that classifies customer-support tickets and recommends a routing queue. It trains a real multinomial Naive Bayes model from labeled synthetic examples, runs entirely locally, and sends uncertain or unfamiliar requests to human review.

## Architecture

```mermaid
flowchart LR
  A[Ticket text] --> B[Tokenization and email removal]
  B --> C[Naive Bayes classifier]
  C --> D[Confidence and vocabulary coverage]
  D --> E[Suggested department]
  D --> F[Human review]
```

**Stack:** Python 3.10+, standard library, JSON REST API, unittest. No dependencies, API keys, cloud services or client data.

## Quick start

```bash
python triage.py "Duplicate invoice payment refund"
python triage.py --evaluate
python -m unittest discover -s tests -v
python server.py
```

The CLI returns the predicted category, model score, known-token ratio, suggested routing queue and alternative scores. The local HTTP API listens on port 8000.

```bash
curl -X POST http://127.0.0.1:8000/triage \
  -H "Content-Type: application/json" \
  -d '{"text":"My dashboard keeps crashing"}'
curl http://127.0.0.1:8000/health
```

## Features

- Four departments: billing, technical, account and orders
- Laplace-smoothed text classification with log-space scoring
- Confidence and vocabulary-coverage thresholds for human review
- Local-only API with input validation and no ticket logging
- Separate training and evaluation fixtures; 12 automated tests

## Evaluation

On the included **12 synthetic holdout examples**, all 12 top labels matched the expected labels. All were routed and matched the expected queue. Separate regression tests verify manual review when text is unknown or coverage is low. These small, curated fixtures are a development sanity check, **not an estimate of real-world accuracy**.

See [MODEL_CARD.md](MODEL_CARD.md) for intended use and limitations.

## Project layout

| Path | Purpose |
| --- | --- |
| `triage.py` | Training, prediction, routing, CLI evaluation |
| `server.py` | Local JSON API |
| `data/train.json` | 28 fictional labeled tickets |
| `data/evaluation.json` | 12 synthetic held-out tickets |
| `tests/test_triage.py` | Classifier and HTTP regression tests |

This is an AI-assisted portfolio demonstration, not a deployed client system. See [talhasiddiqui.dev](https://talhasiddiqui.dev) for more projects.
