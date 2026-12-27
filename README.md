# AI Support Ticket Triage

A lightweight NLP portfolio project that classifies customer-support tickets and recommends a routing queue. It trains a real multinomial Naive Bayes model from labeled synthetic examples, runs entirely locally, and sends uncertain or unfamiliar requests to human review.

## Browser dashboard

[Open Ticket Desk](https://talhasiddiqui2.github.io/ai-support-ticket-triage/) — classify up to 50 fictional tickets, inspect scores, filter suggested queues, and export results as JSON. Runs offline in the browser after loading; no API keys or backend calls. The browser classifier uses the same exported Naive Bayes model as the Python service.

To run locally: `python -m http.server 8080 --directory docs` and open `http://localhost:8080`. Regenerate the model after training changes with `python scripts/export_model.py`; check parity with `node --test tests/browser-classifier.test.mjs`.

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

## Batch triage for support queues

Process up to 50 English-language tickets in one local API call. The results retain input order (zero-based index) and include the same prediction fields as single-ticket triage. The summary counts tickets by recommended queue, including human review, so an operations team can plan its workload.

```bash
curl -X POST http://127.0.0.1:8000/triage/batch \
  -H "Content-Type: application/json" \
  -d '{"tickets":[{"text":"Duplicate payment charge refund"},{"text":"Quantum nebula telescope"},{"text":"Order shipment tracking delivery"}]}'
```

For these synthetic examples, the summary is:

```json
{
  "total": 3,
  "auto_routed": 2,
  "human_review": 1,
  "routes": {"billing": 1, "human-review": 1, "orders": 1}
}
```

Each ticket must be an object containing non-empty `text` (up to 5,000 characters). The batch body is limited to 512,000 bytes. Invalid batches return HTTP 400 (including the zero-based index for invalid ticket entries), oversized bodies return HTTP 413, and invalid batches never return partial results. Ticket text is neither echoed nor logged; use only synthetic or approved non-confidential data. The summary recommends queues; it does not dispatch tickets or integrate with a live help desk.

## Features

- Four departments: billing, technical, account and orders
- Laplace-smoothed text classification with log-space scoring
- Confidence and vocabulary-coverage thresholds for human review
- Local-only API with input validation and no ticket logging
- Batch classification with per-queue totals and human-review count
- Separate training and evaluation fixtures; 18 automated tests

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
| `docs/` | Static dashboard and browser classifier |
| `scripts/export_model.py` | Export trained Python model |
| `tests/browser-classifier.test.mjs` | Browser/Python prediction parity and batch tests |

This is an AI-assisted portfolio demonstration, not a deployed client system. See [talhasiddiqui.dev](https://talhasiddiqui.dev) for more projects.
