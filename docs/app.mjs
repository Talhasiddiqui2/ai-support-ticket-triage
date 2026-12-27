import {classifyBatch} from './classifier.mjs';

const $ = id => document.getElementById(id);
const queues = [
  ['billing', 'Billing', '#387f9f'],
  ['technical', 'Technical', '#4768b1'],
  ['account', 'Account', '#238977'],
  ['orders', 'Orders', '#8768b1'],
  ['human-review', 'Human review', '#c38a2b']
];
const names = Object.fromEntries(queues.map(([key, label]) => [key, label]));
const label = key => names[key] || 'Unknown';
const pct = value => Math.round(value * 100) + '%';
const sample = [
  'Duplicate payment charge requesting refund',
  'Dashboard page loading server timeout',
  'Password reset for locked account',
  'Package shipment tracking delayed',
  'Billing amount on card incorrect',
  'Quantum nebula telescope',
  'Application upload error integration failed',
  'Refund planetary telescope waterfall nebula'
];
let batch = null;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function tickets() {
  return $('tickets').value.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
}
function updateCount() {
  $('count').textContent = tickets().length + ' / 50 tickets';
  $('count').style.color = tickets().length > 50 ? '#a32626' : '';
}
function renderQueues(summary) {
  const target = $('queues');
  target.replaceChildren();
  for (const [key, name, color] of queues) {
    const count = summary?.routes[key] || 0;
    const ratio = summary?.total ? count / summary.total : 0;
    const item = element('div');
    const top = element('div', undefined, 'queue-top');
    const title = element('span', undefined, 'queue-name');
    const dot = element('span', undefined, 'dot');
    dot.style.backgroundColor = color;
    title.append(dot, document.createTextNode(name));
    top.append(title, element('span', count + ' · ' + pct(ratio), 'queue-count'));
    const track = element('div', undefined, 'track');
    const fill = element('div', undefined, 'fill');
    fill.style.width = pct(ratio);
    fill.style.backgroundColor = color;
    track.append(fill);
    item.append(top, track);
    target.append(item);
  }
}
function clearResults() {
  batch = null;
  render();
}
function render() {
  const summary = batch?.summary;
  $('total').textContent = summary?.total || 0;
  $('routed').textContent = summary?.auto_routed || 0;
  $('review').textContent = summary?.human_review || 0;
  $('coverage').textContent = summary ? pct(summary.auto_routed / summary.total) + ' of total' : '— of total';
  $('batch-status').textContent = summary ? summary.total + ' classified' : 'Awaiting batch';
  $('export').disabled = !batch;
  renderQueues(summary);
  renderRows();
}
function renderRows() {
  const filter = $('filter').value;
  const visible = (batch?.results || []).filter(item => filter === 'all' || item.route === filter);
  $('rows').replaceChildren();
  for (const item of visible) {
    const row = element('tr');
    const title = element('td');
    const id = 'T-' + String(item.index + 1).padStart(3, '0');
    const text = batch.texts[item.index];
    title.append(element('span', id, 'ticket-title'), element('span', text.length > 125 ? text.slice(0, 122) + '…' : text, 'ticket-preview'));
    const route = element('td');
    route.append(element('span', label(item.route), 'pill' + (item.route === 'human-review' ? ' review' : '')));
    const details = element('td');
    const button = element('button', 'Inspect', 'detail-btn');
    button.setAttribute('aria-label', 'Inspect ' + id);
    button.addEventListener('click', () => openDetail(item, id));
    details.append(button);
    row.append(title, element('td', label(item.category)), element('td', pct(item.confidence), 'score'), route, details);
    $('rows').append(row);
  }
  $('empty').hidden = visible.length > 0;
  $('empty').textContent = batch ? 'No tickets in this queue.' : 'Classify a batch to see results here.';
  $('visible-count').textContent = batch ? 'Showing ' + visible.length + ' of ' + batch.results.length + ' tickets' : '';
  $('visible-count').hidden = !batch;
}
function openDetail(item, id) {
  $('detail-title').textContent = id + ' · ' + label(item.route);
  const body = $('detail-content');
  body.replaceChildren(element('p', batch.texts[item.index], 'detail-text'));
  const list = element('div', undefined, 'detail-list');
  function add(key, value) {
    const row = element('div');
    row.append(element('span', key), element('strong', value));
    list.append(row);
  }
  add('Suggested category', label(item.category));
  add('Model score', pct(item.confidence));
  add('Known-word coverage', pct(item.known_token_ratio));
  for (const [key, value] of Object.entries(item.alternatives)) add(label(key) + ' score', pct(value));
  body.append(list);
  if (item.route === 'human-review') body.append(element('p', 'Manual review is recommended because the score or vocabulary coverage is insufficient.','note'));
  $('detail').showModal();
}
function classify() {
  $('error').hidden = true;
  const texts = tickets();
  try {
    batch = {...classifyBatch(texts), texts};
    $('filter').value = 'all';
    render();
  } catch (error) {
    clearResults();
    $('error').textContent = error.message;
    $('error').hidden = false;
  }
}
function exportResults() {
  if (!batch) return;
  const payload = {results: batch.results, summary: batch.summary};
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'triage-results.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$('tickets').addEventListener('input', () => {updateCount(); clearResults(); $('error').hidden = true;});
$('sample').addEventListener('click', () => {$('tickets').value = sample.join('\n'); updateCount(); classify();});
$('clear').addEventListener('click', () => {$('tickets').value = ''; updateCount(); $('error').hidden = true; clearResults(); $('tickets').focus();});
$('run').addEventListener('click', classify);
$('filter').addEventListener('change', renderRows);
$('export').addEventListener('click', exportResults);
$('close-detail').addEventListener('click', () => $('detail').close());
$('sample').click();
