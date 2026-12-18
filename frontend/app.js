const navButtons = document.querySelectorAll('.nav-btn');
const tabPanels = document.querySelectorAll('.tab-panel');
const chatForm = document.getElementById('chat-form');
const chatInput = document.getElementById('chat-input');
const sendBtn = document.getElementById('send-btn');
const chatMessages = document.getElementById('chat-messages');
const citationsList = document.getElementById('citations-list');
const citationsCount = document.getElementById('citations-count');

// Tab switching
navButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    navButtons.forEach((b) => b.classList.remove('active'));
    tabPanels.forEach((p) => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add('active');
  });
});

// Theme toggle
document.getElementById('theme-toggle').addEventListener('click', () => {
  const html = document.documentElement;
  html.dataset.theme = html.dataset.theme === 'dark' ? 'light' : 'dark';
});

// Health status
async function loadHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    document.getElementById('status-dot').classList.add('online');
    document.getElementById('status-mode').textContent =
      data.mode === 'colab-gpu' ? 'Colab GPU Mode' : 'Local Extractive Mode';
    document.getElementById('status-counts').textContent =
      `${data.total_docs} docs · ${data.total_chunks} chunks indexed`;
  } catch {
    document.getElementById('status-mode').textContent = 'Offline';
  }
}

// Suggestion chips
document.getElementById('suggestions').addEventListener('click', (e) => {
  const chip = e.target.closest('.chip');
  if (!chip) return;
  chatInput.value = chip.dataset.q;
  chatForm.requestSubmit();
});

function appendUserMessage(text) {
  const div = document.createElement('div');
  div.className = 'msg user';
  div.innerHTML = `<div class="msg-body"></div>`;
  div.querySelector('.msg-body').textContent = text;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function groundingBadgeClass(grounding) {
  if (grounding.abstained) return 'badge-warn';
  if (grounding.grounded) return 'badge-ok';
  return 'badge-danger';
}

function renderCitations(citations) {
  citationsList.innerHTML = '';
  citationsCount.textContent = `${citations.length} chunks`;
  if (!citations.length) {
    citationsList.innerHTML = '<p class="empty-note">No document passages needed (out-of-scope or no matches).</p>';
    return;
  }

  citations.forEach((c) => {
    const card = document.createElement('div');
    card.className = 'citation-card';
    card.id = `cite-card-${c.rank}`;
    const ocrBadge = c.ocr_used ? '<span class="badge badge-warn">OCR</span>' : '';
    card.innerHTML = `
      <div class="citation-meta">
        <span>[${c.rank}] ${escapeHtml(c.source_doc)}</span>
        <span class="badge badge-neutral">sec ${escapeHtml(c.section)}</span>
        <span class="badge badge-neutral">p.${c.page_start}</span>
        ${ocrBadge}
        <span class="badge badge-neutral">score ${c.score}</span>
      </div>
      <div class="citation-text">${escapeHtml(c.text)}</div>
    `;
    citationsList.appendChild(card);
  });
}

function appendAssistantMessage(data) {
  const div = document.createElement('div');
  div.className = 'msg assistant';
  const g = data.grounding;
  const gClass = groundingBadgeClass(g);
  const speedText = data.tokens_per_sec > 0 ? `${data.tokens_per_sec} tok/s` : `${data.latency_ms} ms`;

  const pillsHtml = (data.citations || [])
    .map(
      (c) =>
        `<button type="button" class="cite-pill" data-rank="${c.rank}">[${c.rank}] ${escapeHtml(
          c.source_doc
        )} (sec ${escapeHtml(c.section)})</button>`
    )
    .join('');

  div.innerHTML = `
    <div class="msg-header">
      <span class="badge ${gClass}">${escapeHtml(g.label)} (${Math.round(g.score * 100)}%)</span>
      <span class="badge badge-neutral">${escapeHtml(data.mode)}</span>
      <span class="badge badge-neutral">${escapeHtml(speedText)}</span>
    </div>
    <div class="msg-body"></div>
    ${pillsHtml ? `<div class="cite-pills">${pillsHtml}</div>` : ''}
  `;
  div.querySelector('.msg-body').textContent = data.answer;

  div.querySelectorAll('.cite-pill').forEach((pill) => {
    pill.addEventListener('click', () => {
      document.querySelectorAll('.citation-card').forEach((el) => el.classList.remove('highlighted'));
      const target = document.getElementById(`cite-card-${pill.dataset.rank}`);
      if (target) {
        target.classList.add('highlighted');
        target.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
  });

  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  renderCitations(data.citations || []);
}

chatForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const question = chatInput.value.trim();
  if (!question) return;

  appendUserMessage(question);
  chatInput.value = '';
  sendBtn.disabled = true;
  sendBtn.textContent = 'Thinking...';

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, top_k: 5 }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || 'Request failed');
    }
    appendAssistantMessage(data);
  } catch (err) {
    appendAssistantMessage({
      answer: `Error: ${err.message}`,
      citations: [],
      grounding: { label: 'Error', grounded: false, abstained: false, score: 0 },
      tokens_per_sec: 0,
      latency_ms: 0,
      mode: 'error',
    });
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = 'Ask';
  }
});

// Documents tab
async function loadDocuments() {
  const tbody = document.getElementById('docs-table-body');
  try {
    const res = await fetch('/api/documents');
    const data = await res.json();
    const docs = data.documents || [];
    if (!docs.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted">No documents indexed yet.</td></tr>';
      return;
    }
    tbody.innerHTML = docs
      .map(
        (d) => `
      <tr>
        <td><strong>${escapeHtml(d.source_doc)}</strong></td>
        <td>${escapeHtml(d.doc_type)}</td>
        <td>${escapeHtml(d.doc_date || '—')}</td>
        <td>${d.chunk_count}</td>
        <td>${
          d.ocr_chunks > 0
            ? `<span class="badge badge-warn">OCR (${d.ocr_chunks})</span>`
            : '<span class="badge badge-ok">Text layer</span>'
        }</td>
      </tr>`
      )
      .join('');
  } catch {
    tbody.innerHTML = '<tr><td colspan="5" class="muted">Failed to load documents.</td></tr>';
  }
}

document.getElementById('refresh-docs-btn').addEventListener('click', loadDocuments);

const uploadBox = document.getElementById('upload-box');
const fileInput = document.getElementById('file-input');
const uploadStatus = document.getElementById('upload-status');

document.getElementById('choose-files-btn').addEventListener('click', () => fileInput.click());
uploadBox.addEventListener('dragover', (e) => {
  e.preventDefault();
  uploadBox.classList.add('dragover');
});
uploadBox.addEventListener('dragleave', () => uploadBox.classList.remove('dragover'));
uploadBox.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadBox.classList.remove('dragover');
  if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length) uploadFiles(fileInput.files);
});

async function uploadFiles(fileList) {
  const formData = new FormData();
  for (const file of fileList) {
    formData.append('files', file);
  }
  uploadStatus.textContent = 'Uploading, running OCR on scanned pages, and indexing...';
  try {
    const res = await fetch('/api/upload', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Upload failed');
    const ocrFiles = Object.keys(data.ingestion.ocr_recovered_pages_by_file || {}).length;
    uploadStatus.textContent = `Indexed ${data.ingestion.total_chunks} total chunks across ${data.ingestion.files_processed} files (OCR applied to ${ocrFiles} file(s)).`;
    loadDocuments();
    loadHealth();
  } catch (err) {
    uploadStatus.textContent = `Upload error: ${err.message}`;
  }
}

// Metrics & Ablation tab
async function loadMetrics() {
  const kpiGrid = document.getElementById('kpi-grid');
  const banner = document.getElementById('ablation-banner');
  const chartsGrid = document.getElementById('charts-grid');
  const tableWrap = document.getElementById('ablation-table-wrap');
  const tbody = document.getElementById('ablation-table-body');

  const res = await fetch('/api/metrics');
  const data = await res.json();
  const configs = data.configs || [];
  const best = configs.length ? configs[configs.length - 1] : null;

  const kpiCards = [
    { label: 'Answer F1', value: best ? `${best.answer_f1}%` : '—', target: `Target ≥ ${data.kpis.target_answer_f1}%` },
    { label: 'Recall@5', value: best && best.recall_at_5 !== null ? `${best.recall_at_5}%` : '—', target: `Target ≥ ${data.kpis.target_recall_at_5}%` },
    { label: 'Grounded Rate', value: best ? `${best.grounded_rate}%` : '—', target: `Target ≥ ${data.kpis.target_grounded_rate}%` },
    { label: 'Hallucination Rate', value: best ? `${best.hallucination_rate}%` : '—', target: `Target ≤ ${data.kpis.target_hallucination_rate}%` },
    { label: 'Speed', value: best ? `${best.avg_tokens_per_sec} tok/s` : '—', target: `Target ≥ ${data.kpis.target_tokens_per_sec} tok/s` },
    { label: 'SQuAD v1.1 Reader F1', value: data.squad_v1_reader_f1 !== null ? `${data.squad_v1_reader_f1}%` : '—', target: 'Public QA benchmark' },
  ];

  kpiGrid.innerHTML = kpiCards
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-title">${k.label}</div>
        <div class="kpi-value">${k.value}</div>
        <div class="kpi-target">${k.target}</div>
      </div>`
    )
    .join('');

  if (!data.available || !configs.length) {
    banner.style.display = 'block';
    banner.innerHTML =
      'No ablation results saved yet. Run the <strong>Ablation &amp; KPI Runner</strong> cell in <code>notebooks/01_colab_rag_pipeline.ipynb</code> on Google Colab to populate real metrics into <code>results/ablation_summary.json</code>.';
    chartsGrid.innerHTML = '';
    tableWrap.style.display = 'none';
    return;
  }

  banner.style.display = 'none';
  tableWrap.style.display = 'block';
  tbody.innerHTML = configs
    .map(
      (c) => `
      <tr>
        <td><strong>${escapeHtml(c.config_name)}</strong></td>
        <td>${c.num_questions}</td>
        <td>${c.answer_f1}</td>
        <td>${c.recall_at_5 !== null ? c.recall_at_5 : 'n/a'}</td>
        <td>${c.grounded_rate}</td>
        <td>${c.hallucination_rate}</td>
        <td>${c.avg_tokens_per_sec}</td>
      </tr>`
    )
    .join('');

  const chartSpecs = [
    { title: 'Answer F1 (%) by Configuration', key: 'answer_f1', max: 100 },
    { title: 'Grounded Rate (%) by Configuration', key: 'grounded_rate', max: 100 },
    { title: 'Hallucination Rate (%) — Lower is Better', key: 'hallucination_rate', max: 100 },
  ];

  chartsGrid.innerHTML = chartSpecs
    .map((spec) => {
      const bars = configs
        .map((c) => {
          const val = Number(c[spec.key] || 0);
          const width = Math.min(100, Math.max(0, (val / spec.max) * 100));
          return `
            <div class="bar-row">
              <span>${escapeHtml(c.config_name)}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${width}%"></div></div>
              <span>${val}%</span>
            </div>`;
        })
        .join('');
      return `<div class="chart-card"><h4>${spec.title}</h4>${bars}</div>`;
    })
    .join('');
}

document.getElementById('refresh-metrics-btn').addEventListener('click', loadMetrics);

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

loadHealth();
loadDocuments();
loadMetrics();
