# Model card: support ticket triage

| Property | Description |
| --- | --- |
| Model | Multinomial Naive Bayes with additive smoothing |
| Input | English-language ticket text, maximum 5,000 characters |
| Output | Category suggestion and model score, plus recommended queue |
| Training | 28 synthetic records, seven per category |
| Evaluation | 12 distinct synthetic examples, three per category |
| Routing | Score >= 0.72 and known-token ratio >= 0.40; otherwise human review |

## Intended use

Demonstrate machine-learning text classification, abstention, offline evaluation and basic API integration for support workflows. A human should review important decisions and verify anything that could affect a customer.

## Limitations and responsible deployment

- Scores are normalized model probabilities, not calibrated real-world confidence.
- Synthetic examples are small, English-only and intentionally straightforward.
- No multilingual validation, adversarial evaluation, fairness evaluation or live customer data.
- Email-like tokens are discarded; other personal information may still occur in free text. Do not use real confidential tickets in this demo.
- Before production, evaluate a representative approved dataset, calibrate thresholds, add authentication, authorization, rate limiting, logging policies, and human escalation.
- The service is a local development server, not hardened for public deployment.
