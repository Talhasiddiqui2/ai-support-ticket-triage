import model from './model-data.mjs';

const stopWords = new Set(model.stopWords);
const vocabulary = new Set(model.vocabulary);
const labels = Object.keys(model.documents).sort();
const total = Object.values(model.documents).reduce((sum, n) => sum + n, 0);
const round = value => Number(value.toFixed(4));

function tokenize(text) {
  const cleaned = text.replace(/[\p{L}\p{N}_.+-]+@[\p{L}\p{N}_.-]+\.[A-Za-z]{2,}/gu, ' ');
  return (cleaned.toLowerCase().match(/[a-z]+/g) || [])
    .filter(word => word.length > 1 && !stopWords.has(word));
}

export function classify(text) {
  if (typeof text !== 'string' || !text.trim() || [...text].length > 5000) {
    throw new Error('Ticket text must contain 1–5000 characters.');
  }
  const tokens = tokenize(text);
  const known = tokens.filter(token => vocabulary.has(token));
  const coverage = tokens.length ? known.length / tokens.length : 0;
  const scores = labels.map(label => {
    let score = Math.log(model.documents[label] / total);
    const denominator = model.totals[label] + vocabulary.size;
    for (const token of known) {
      const count = Object.hasOwn(model.counts[label], token) ? model.counts[label][token] : 0;
      score += Math.log((count + 1) / denominator);
    }
    return [label, score];
  });
  const max = Math.max(...scores.map(([, score]) => score));
  const weighted = scores.map(([label, score]) => [label, Math.exp(score - max)]);
  const divisor = weighted.reduce((sum, [, weight]) => sum + weight, 0);
  const ranked = weighted.map(([label, weight]) => [label, weight / divisor])
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const [best, confidence] = ranked[0];
  return {
    category: known.length ? best : 'unknown',
    confidence: known.length ? round(confidence) : 0,
    known_token_ratio: round(coverage),
    route: known.length && confidence >= model.threshold && coverage >= model.minCoverage ? best : 'human-review',
    alternatives: Object.fromEntries(ranked.map(([label, probability]) => [label, round(probability)]))
  };
}

export function classifyBatch(tickets) {
  if (!Array.isArray(tickets) || tickets.length < 1 || tickets.length > 50) {
    throw new Error('Enter between 1 and 50 tickets.');
  }
  const results = tickets.map((text, index) => ({index, ...classify(text)}));
  const routes = {};
  for (const {route} of results) routes[route] = (routes[route] || 0) + 1;
  const review = routes['human-review'] || 0;
  return {results, summary: {total: results.length, auto_routed: results.length - review, human_review: review, routes}};
}
