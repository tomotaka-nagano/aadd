'use strict';

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const changeQuestions = new WeakMap();
const requirementChats = new Map();
const wordingLabels = { summary: '概要', before: '変更前', after: '変更後' };
const state = { project: null, files: [], dirty: false, pending: false, phase: 'request',
  selectedRun: null, selectedProposal: null, document: 'diff', epoch: 0, projects: [],
  specVersions: null, specVersionsLoading: true };
const statusNames = { draft: '入力済み', running: '処理中', completed: '完了', review: '要確認', failed: '失敗', interrupted: '中断' };
const stageNames = { queued: '開始待ち', preparing_extraction: '変更要求と添付資料を準備中',
  extracting: '要件を抽出中 (LLM への問い合わせ)', searching: 'ナレッジベースで修正対象の仕様書を検索中',
  checking_search_query: '既存仕様の検索語をマスク確認中', searching_requirements: 'ナレッジベースで既存仕様を検索中',
  fetching_requirements: 'ナレッジベースから既存仕様を取得・マスク中',
  refining_requirements: '既存仕様に照らして要件を整理中 (LLM への問い合わせ)',
  assessing: '修正必要性を判断中', generating: '修正案を生成中',
  finished: '完了', awaiting_confirmation: '確認待ち' };

function node(tag, className = '', text = '') {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

function icon(name) {
  const element = document.createElement('i');
  element.dataset.lucide = name;
  return element;
}

function refreshIcons() {
  if (globalThis.lucide) lucide.createIcons({ attrs: { 'aria-hidden': 'true' } });
}

function notice(message = '') {
  $('#notice').textContent = message;
  $('#notice').hidden = !message;
}

function errorText(data) {
  if (Array.isArray(data.detail)) return data.detail.map((item) => item.msg).join(' / ');
  return data.detail || '処理に失敗しました。接続を確認してください。';
}

const browserIdKey = 'aadd.browser-id';
let browserId;

async function initializeBrowser() {
  try {
    const saved = localStorage.getItem(browserIdKey);
    if (saved) return saved;
    const issued = await api('/api/browser-id', { method: 'POST' });
    const id = localStorage.getItem(browserIdKey) || issued.id;
    localStorage.setItem(browserIdKey, id);
    return id;
  } catch (error) {
    throw new Error(`ブラウザー ID を初期化できません: ${error.message}`);
  }
}

async function apiResponse(url, options = {}) {
  const headers = new Headers(options.headers);
  if (/^\/api\/(projects|runs)(\/|$)/.test(url)) {
    if (!browserId) throw new Error('ブラウザー ID を取得できません。保存設定を確認して再読み込みしてください。');
    headers.set('X-AADD-Browser-ID', browserId);
  }
  const response = await fetch(url, { ...options, headers });
  if (response.ok) return response;
  const data = await response.json().catch(() => ({ detail: `HTTP ${response.status}` }));
  throw Object.assign(new Error(errorText(data)), { status: response.status });
}

async function api(url, options = {}) {
  const response = await apiResponse(url, options);
  return response.status === 204 ? null : response.json();
}

function jsonOptions(method, body) {
  return { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
}

function running() {
  return state.project?.runs.some((run) => run.status === 'running') || false;
}

async function action(operation) {
  if (state.pending) return;
  state.pending = true;
  notice();
  controls();
  try { await operation(); }
  catch (error) { notice(error.message); }
  finally { state.pending = false; controls(); refreshIcons(); }
}

function controls() {
  const busy = state.pending || running();
  const shared = state.project?.is_owner === false;
  $('#extract-button').disabled = busy || shared || !browserId || (!state.project && !state.specVersions?.versions.length);
  $('#spec-version').disabled = busy || Boolean(state.project) || !state.specVersions?.versions.length;
  $('#refresh-spec-versions').disabled = busy || state.specVersionsLoading;
  $('#mask-button').disabled = busy || shared;
  $$('#file-list button').forEach((button) => { button.disabled = state.pending; });
  $('#change-fields').disabled = busy || shared;
  for (const selector of ['#extract-button', '#mask-button', '#mask-help', '#save-changes', '#generate-button', '#add-change']) {
    $(selector).hidden = shared;
  }
  for (const selector of ['#save-changes', '#add-change', '#delete-project']) $(selector).disabled = busy || shared;
  $('#toggle-visibility').disabled = state.pending;
  const rows = $$('.change-item');
  const ready = rows.filter((row) => row.dataset.ready === 'true').length;
  $('#generate-button').disabled = busy || shared || !ready;
  $('#generation-readiness').textContent = rows.length ? `修正案の対象 ${ready} 件 / 保留 ${rows.length - ready} 件` : '';
  $('#request-text').readOnly = Boolean(state.project) || state.pending;
  $('#files').disabled = Boolean(state.project) || state.pending;
  $('#attach-label').hidden = Boolean(state.project);
  $$('[data-phase]').forEach((button) => {
    button.disabled = !state.project && button.dataset.phase !== 'request';
    if (button.dataset.phase === state.phase) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  $('#dirty-state').textContent = state.dirty ? '未保存の変更あり' : '';
}

function phase(name) {
  state.phase = name;
  for (const item of ['request', 'changes', 'results']) $(`#${item}-panel`).hidden = item !== name;
  controls();
}

function dateLabel(value) {
  return new Intl.DateTimeFormat('ja-JP', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' }).format(new Date(value));
}

function renderSpecVersions() {
  const saved = state.project?.spec_selection;
  $('#spec-version-picker').hidden = Boolean(state.project);
  $('#saved-spec-version').hidden = !state.project;
  $('#saved-spec-version').textContent = `対象の仕様書バージョン：${saved ? versionLabel(saved.version) : '未固定（従来設定）'}`;
  const select = $('#spec-version');
  const previous = select.value;
  const { versions, fetched_at: fetchedAt } = state.specVersions || { versions: [], fetched_at: null };
  select.replaceChildren(...(versions.length
    ? ['latest', ...versions].map((version) => new Option(versionLabel(version), version))
    : [new Option('選択できる版がありません', '')]));
  if (['latest', ...versions].includes(previous) && versions.length) select.value = previous;
  $('#refresh-spec-versions').textContent = fetchedAt ? '版一覧を再取得' : '版一覧を取得';
  const fetchedLabel = fetchedAt ? `最終取得：${new Date(fetchedAt).toLocaleString('ja-JP')}` : '';
  $('#spec-version-status').textContent = fetchedAt
    ? `${fetchedLabel}${versions.length ? '' : '（対象の版付き仕様書はありません）'}`
    : '版一覧を取得してから対象版を選択してください。';
  controls();
}

function versionLabel(version) {
  return version === 'latest' ? '最新版' : version;
}

async function refreshSpecVersions() {
  const status = $('#spec-version-status');
  status.textContent = 'KB から版一覧を取得中です。';
  try { state.specVersions = await api('/api/spec-versions/refresh', { method: 'POST' }); }
  finally { renderSpecVersions(); }
}

async function loadHistory() {
  state.projects = await api('/api/projects');
  renderHistory($('#your-projects'), state.projects.filter((project) => project.is_owner));
  renderHistory($('#shared-projects'), state.projects.filter((project) => !project.is_owner));
}

function renderHistory(list, projects) {
  list.replaceChildren();
  if (!projects.length) list.append(node('p', 'history-empty', '案件はまだありません。'));
  for (const project of projects) {
    const button = node('button', `history-item${state.project?.id === project.id ? ' active' : ''}`);
    button.type = 'button';
    button.append(node('span', 'history-title', project.title));
    const meta = node('span', 'history-meta');
    meta.append(node('span', '', dateLabel(project.created_at)), node('span', '', statusNames[project.status]),
      node('span', '', project.is_public ? 'Public' : 'Private'));
    button.append(meta);
    button.addEventListener('click', () => action(() => openProject(project.id)));
    list.append(button);
  }
}

function abandonEdits() {
  return !state.dirty || confirm('未保存の変更を破棄しますか？');
}

async function openProject(projectId) {
  if (!abandonEdits()) return;
  clearMaskPreview();
  state.epoch += 1;
  state.project = await api(`/api/projects/${projectId}`);
  state.dirty = false;
  state.selectedRun = null;
  state.selectedProposal = null;
  $('#sidebar').classList.remove('open');
  $('#history-toggle').setAttribute('aria-expanded', 'false');
  renderProject();
  const latest = state.project.runs.at(-1);
  phase(latest?.kind === 'generate' ? 'results' : state.project.changes.length || latest ? 'changes' : 'request');
  await loadHistory();
  if (latest?.status === 'running') watch(latest.id, projectId, state.epoch);
}

function resetProject() {
  if (state.pending || !abandonEdits()) return;
  state.epoch += 1;
  Object.assign(state, { project: null, files: [], dirty: false, selectedRun: null, selectedProposal: null });
  $('#request-form').reset();
  clearMaskPreview();
  $('#delete-project').hidden = true;
  renderVisibility();
  $('#request-heading').textContent = '変更要求';
  $('#request-meta').textContent = '';
  $('#extract-button span').textContent = '要件を抽出';
  $('#attachment-warnings').replaceChildren();
  $('#change-list').replaceChildren();
  renderFiles();
  renderSpecVersions();
  notice();
  phase('request');
  loadHistory().catch((error) => notice(error.message));
}

function renderProject() {
  const project = state.project;
  $('#request-text').value = project.request;
  $('#request-meta').textContent = `作成 ${dateLabel(project.created_at)}`;
  $('#delete-project').hidden = !project.is_owner;
  renderVisibility();
  $('#extract-button span').textContent = '要件を再抽出';
  $('#revision').textContent = `版 ${project.revision} / ${project.changes.length} 件`;
  renderSpecVersions();
  renderFiles();
  renderChanges();
  renderResults();
  controls();
  refreshIcons();
}

function renderVisibility() {
  const project = state.project;
  $('#project-visibility').hidden = !project;
  $('#visibility-label').textContent = !project ? '' : !project.is_owner ? 'Public（閲覧専用）' :
    project.is_public ? 'Public（公開）' : 'Private（非公開）';
  const button = $('#toggle-visibility');
  button.hidden = !project?.is_owner;
  button.textContent = project?.is_public ? '非公開にする' : '公開する';
}

async function toggleVisibility() {
  const project = state.project;
  const isPublic = !project.is_public;
  if (isPublic && !confirm('変更要求・添付資料から抽出した内容・生成結果を、他の利用者に公開しますか？')) return;
  const result = await api(`/api/projects/${project.id}/visibility`, jsonOptions('PUT', { is_public: isPublic }));
  if (state.project?.id === project.id) state.project.is_public = result.is_public;
  renderVisibility();
  await loadHistory();
}

function renderFiles() {
  const list = $('#file-list');
  list.replaceChildren();
  const files = state.project ? state.project.attachments : state.files;
  files.forEach((file, index) => {
    const row = node('li');
    row.append(icon('file-text'), node('span', 'file-name', file.filename || file.name));
    if (file.size !== undefined) row.append(node('span', 'file-size', `${Math.ceil(file.size / 1024)} KB`));
    if (!state.project) {
      const remove = node('button', 'icon-button');
      remove.type = 'button';
      remove.title = remove.ariaLabel = '添付を削除';
      remove.append(icon('x'));
      remove.addEventListener('click', () => {
        state.files.splice(index, 1);
        state.dirty = true;
        clearMaskPreview();
        renderFiles();
      });
      row.append(remove);
    }
    list.append(row);
  });
  const warnings = [...new Set((state.project?.attachments || []).flatMap((file) => file.warnings))];
  $('#attachment-warnings').replaceChildren(...warnings.map((text) => node('p', '', text)));
  refreshIcons();
}

function markDirty() {
  state.dirty = true;
  controls();
}

function questionEditor(question, saved, update) {
  const group = node('fieldset', 'clarification');
  const picker = node('select');
  picker.append(new Option('未回答', ''),
    ...question.options.map((option, index) => new Option(option, String(index))),
    new Option('自由記述', 'text'), new Option('分からない', 'unknown'));
  picker.value = saved?.kind === 'option' ? String(question.options.indexOf(saved.value)) : saved?.kind || '';
  const answerLabel = node('label');
  const answerCaption = node('span');
  const text = node('textarea');
  text.rows = 2;
  text.maxLength = 2000;
  text.value = saved?.kind === 'text' || saved?.kind === 'unknown' ? saved.value : '';
  answerLabel.append(answerCaption, text);
  const pickerLabel = node('label', '', '回答方法');
  pickerLabel.append(picker);
  const apply = node('button', 'button secondary');
  apply.type = 'button';
  apply.setAttribute('aria-pressed', String(saved?.confirmed || false));
  group.append(node('legend', '', question.prompt), node('p', 'muted',
    `${question.blocking ? '必須' : '任意'}：${question.reason}`), pickerLabel, answerLabel, apply);

  function read() {
    const kind = picker.value;
    if (!kind) return null;
    if (kind === 'unknown') return { kind, value: text.value.trim(), confirmed: false };
    const value = kind === 'text' ? text.value.trim() : question.options[Number(kind)];
    return value ? { kind: kind === 'text' ? 'text' : 'option', value,
      confirmed: apply.getAttribute('aria-pressed') === 'true' } : null;
  }

  function refresh() {
    const answer = read();
    answerLabel.hidden = !['text', 'unknown'].includes(picker.value);
    answerCaption.textContent = picker.value === 'unknown' ? '分からない理由（任意）' : '自由記述の回答';
    apply.hidden = !answer || answer.kind === 'unknown';
    apply.textContent = answer?.confirmed ? '反映を取り消す' : '変更後への反映を確認';
  }

  picker.addEventListener('change', () => {
    text.value = '';
    apply.setAttribute('aria-pressed', 'false');
    refresh();
    update();
  });
  text.addEventListener('input', () => {
    apply.setAttribute('aria-pressed', 'false');
    refresh();
  });
  apply.addEventListener('click', () => {
    apply.setAttribute('aria-pressed', String(!read()?.confirmed));
    refresh();
    update();
  });
  refresh();
  function confirmAnswer(value) {
    const index = question.options.indexOf(value);
    picker.value = index < 0 ? 'text' : String(index);
    text.value = index < 0 ? value : '';
    apply.setAttribute('aria-pressed', 'true');
    refresh();
  }
  return { group, question, read, confirmAnswer };
}

function renderReadiness(row) {
  const reasons = [];
  if (!row.querySelector('[data-field="after"]').value.trim()) reasons.push('変更後の挙動・仕様が未記載');
  const details = [];
  for (const { question, read } of changeQuestions.get(row)) {
    const answer = read();
    if (question.blocking && !answer?.confirmed) {
      const status = !answer ? '未回答' : answer.kind === 'unknown' ? '分からない' : '未反映';
      reasons.push(`${status}：${question.prompt}`);
    }
    if (answer && answer.kind !== 'unknown') {
      details.push(node('li', '', `${answer.confirmed ? '反映済み' : '反映案'}：${question.prompt} → ${answer.value}`));
    }
  }
  const preview = row.querySelector('.answer-preview');
  preview.hidden = !details.length;
  preview.querySelector('ul').replaceChildren(...details);
  row.dataset.ready = String(!reasons.length);
  row.querySelector('.requirement-readiness').textContent = reasons.length
    ? `保留：${reasons.join(' / ')}` : '修正案を作成できます。';
}

function addChatTurn(log, { message, response }) {
  log.append(node('li', '', `あなた：${message}`), node('li', '', `LLM：${response.reply}`));
  log.scrollTop = log.scrollHeight;
}

function renderChatProposal(row, chat, status, update) {
  const panel = row.querySelector('.chat-proposal');
  panel.replaceChildren();
  if (!chat.proposal) return;
  const { wording, base } = chat.proposal;
  const fields = Object.keys(wordingLabels).filter((field) => wording[field] !== base[field]);
  const answers = wording.clarification_answers || [];
  if (!fields.length && !answers.length) return;
  const apply = node('button', 'button secondary', '推敲案を反映');
  apply.type = 'button';
  apply.addEventListener('click', () => {
    if (JSON.stringify(collectChange(row)) !== JSON.stringify(base)) {
      status.textContent = '提案後に要件が変わりました。現在の内容で LLM に相談し直してください。';
      return;
    }
    for (const field of fields) row.querySelector(`[data-field="${field}"]`).value = wording[field] ?? '';
    const editors = changeQuestions.get(row);
    for (const { index, value } of answers) editors[index].confirmAnswer(value);
    chat.proposal = null;
    renderChatProposal(row, chat, status, update);
    status.textContent = '推敲案を要件欄に反映しました。変更を残すには保存してください。';
    update();
  });
  panel.append(...fields.map((field) => node('p', '', `提案・${wordingLabels[field]}：${wording[field] || '（未記載）'}`)),
    ...answers.map(({ index, value }) => node('p', '', `提案・確認質問への回答：${base.questions[index].prompt} → ${value}`)),
    apply);
}

function setupRequirementChat(row, change, update) {
  const details = row.querySelector('.requirement-chat');
  if (!state.project.changes.some((item) => item.id === change.id)) {
    details.querySelector('.chat-composer').hidden = true;
    details.querySelector('.chat-help').textContent = '追加した要件は、保存してから LLM と推敲できます。';
    return;
  }
  const key = `${state.project.id}:${change.id}`;
  const chat = requirementChats.get(key) || { turns: [], proposal: null, open: false };
  requirementChats.set(key, chat);
  details.open = chat.open;
  details.addEventListener('toggle', () => { chat.open = details.open; });
  const log = details.querySelector('.chat-log');
  const input = details.querySelector('.chat-message');
  const status = details.querySelector('.chat-status');
  chat.turns.forEach((turn) => addChatTurn(log, turn));
  renderChatProposal(row, chat, status, update);
  details.querySelector('.chat-send').addEventListener('click', () => action(async () => {
    const message = input.value.trim();
    const draft = collectChange(row);
    if (!message || !draft.summary) {
      status.textContent = '要件の概要とメッセージを入力してください。';
      return;
    }
    const project = state.project;
    const url = `/api/projects/${project.id}/changes/${encodeURIComponent(change.id)}/chat`;
    const body = { revision: project.revision, draft, message, history: chat.turns.slice(-8) };
    status.textContent = 'LLM に問い合わせ中…';
    try {
      const response = await api(url, jsonOptions('POST', body));
      const turn = { message, response };
      chat.turns.push(turn);
      chat.proposal = response.proposal ? { wording: response.proposal, base: draft } : null;
      addChatTurn(log, turn);
      renderChatProposal(row, chat, status, update);
      input.value = '';
      status.textContent = row.dataset.ready === 'true' ? '' :
        'この要件はまだ保留です。推敲案があれば反映し、残っている保留理由を確認してください。';
    } catch (error) {
      status.textContent = error.message;
    }
  }));
}

function appendChange(change, evidence = []) {
  const fragment = $('#change-template').content.cloneNode(true);
  const row = fragment.querySelector('.change-item');
  row.dataset.id = change.id;
  for (const field of ['summary', 'before', 'after', 'sources', 'unknowns']) {
    const value = change[field];
    row.querySelector(`[data-field="${field}"]`).value = Array.isArray(value) ? value.join('\n') : value || '';
  }
  const update = () => { renderReadiness(row); markDirty(); };
  const editors = (change.questions || []).map((question, index) => questionEditor(question, change.answers?.[index], update));
  changeQuestions.set(row, editors);
  row.querySelector('.question-list').append(...(editors.length
    ? editors.map(({ group }) => group) : [node('p', 'muted', '確認の質問はありません。')]));
  if (evidence?.length) {
    const paths = evidence.map((item) => item.file_path).join('、');
    row.querySelector('.requirement-spec').append(node('p', 'muted', `要件整理の根拠（抽出時）：${paths}`));
  }
  row.querySelector('.remove-change').addEventListener('click', () => { row.remove(); renumber(); markDirty(); });
  row.addEventListener('input', update);
  row.querySelector('.requirement-chat').addEventListener('input', (event) => event.stopPropagation());
  if (state.project?.is_owner) setupRequirementChat(row, change, update);
  else row.querySelector('.requirement-chat').hidden = true;
  renderReadiness(row);
  $('#change-list').append(fragment);
  renumber();
}

function renumber() {
  $$('.change-index').forEach((item, index) => { item.textContent = String(index + 1).padStart(2, '0'); });
}

function renderChanges() {
  $('#change-list').replaceChildren();
  const extraction = state.project.runs.findLast((run) => run.kind === 'extract' && run.status === 'completed');
  const evidence = extraction?.evidence_candidates || {};
  for (const change of state.project.changes) {
    appendChange(change, Object.hasOwn(evidence, change.id) ? evidence[change.id] : []);
  }
  renderExtractionStatus();
}

function renderExtractionStatus() {
  const last = [...state.project.runs].reverse().find((run) => run.kind === 'extract');
  const extracting = last?.status === 'running';
  renderRunStatus('#extraction-run-status', extracting ? last : null);
  renderDraft(last?.extraction_draft);
  renderProgressLog('#extraction-progress', last);
  const warnings = last?.status === 'completed' ? last.extraction_warnings || [] : [];
  const status = $('#extraction-status');
  status.hidden = extracting || (!warnings.length && state.project.changes.length > 0);
  status.replaceChildren();
  if (extracting) return;
  if (warnings.length) {
    status.append(node('strong', '', '暫定結果：既存仕様に未確認の点があります。'),
      ...warnings.map((message) => node('p', '', message)));
  } else if (!state.project.changes.length) {
    status.textContent = last?.kind === 'extract' && last.status === 'completed'
      ? 'このコントローラーの役割に該当する要件は見つかりませんでした。'
      : '要件はまだありません。';
  }
  if (state.project.is_owner && last?.kind === 'extract' && ['failed', 'interrupted'].includes(last.status)) {
    status.hidden = false;
    status.replaceChildren(...last.issues.map((message) => node('p', '', message)));
    const retry = node('button', 'button secondary', '再実行');
    retry.type = 'button';
    retry.addEventListener('click', () => action(() => retryRun(last.id)));
    status.append(retry);
  }
}

function renderDraft(changes) {
  const draft = $('#extraction-draft');
  const key = JSON.stringify(changes ?? null);
  if (draft.dataset.key === key) return;
  draft.dataset.key = key;
  draft.hidden = !changes;
  draft.replaceChildren();
  if (!changes) return;
  draft.append(node('h2', '', '現時点の要件案（暫定・編集不可）'));
  if (!changes.length) draft.append(node('p', '', '現時点では対象の要件はありません。'));
  for (const change of changes) {
    const item = node('article');
    item.append(node('h3', '', change.summary));
    for (const [label, value] of [['変更前', change.before], ['変更後', change.after],
      ['出典', change.sources.join('\n')], ['不明点', change.unknowns.join('\n')]]) {
      item.append(node('p', '', `${label}：${value || '未記載'}`));
    }
    draft.append(item);
  }
}

function renderProgressLog(selector, run) {
  const details = $(selector);
  const list = details.querySelector('ul');
  const entries = run?.progress || [];
  const key = run ? `${run.id}:${run.attempt}` : '';
  const busy = run?.status === 'running';
  const newRun = details.dataset.run !== key;
  if (newRun || list.children.length > entries.length) {
    list.replaceChildren();
    details.dataset.run = key;
  }
  for (const entry of entries.slice(list.children.length)) list.prepend(node('li', '', entry));
  if (newRun || details.dataset.busy !== String(busy)) {
    details.open = busy;
    details.dataset.busy = String(busy);
  }
  list.hidden = !entries.length;
  details.querySelector('.progress-waiting').hidden = !busy || Boolean(entries.length);
  details.hidden = !busy && !entries.length && !run?.extraction_draft && run?.kind !== 'generate';
}

function collectChange(row) {
  const get = (field) => row.querySelector(`[data-field="${field}"]`).value.trim();
  const editors = changeQuestions.get(row);
  const answers = Object.fromEntries(editors.flatMap(({ read }, index) => {
    const answer = read();
    return answer ? [[index, answer]] : [];
  }));
  return { id: row.dataset.id, summary: get('summary'), before: get('before') || null, after: get('after') || null,
    sources: get('sources').split('\n').filter(Boolean), unknowns: get('unknowns').split('\n').filter(Boolean),
    questions: editors.map(({ question }) => question), answers };
}

async function saveChanges() {
  const changes = $$('.change-item').map(collectChange);
  if (!changes.length) throw new Error('要件を1件以上入力してください。');
  if (!$('#changes-form').reportValidity()) throw new Error('要件の概要を入力してください。');
  const project = await api(`/api/projects/${state.project.id}/changes`, jsonOptions('PUT', { revision: state.project.revision, changes }));
  state.project = project;
  state.dirty = false;
  renderProject();
  await loadHistory();
}

async function startRun(kind) {
  const endpoint = kind === 'extract' ? 'extractions' : 'runs';
  const projectId = state.project.id;
  const run = await api(`/api/projects/${projectId}/${endpoint}`, jsonOptions('POST', { revision: state.project.revision }));
  state.project.runs.push(run);
  state.selectedRun = kind === 'generate' ? run.id : null;
  state.selectedProposal = null;
  renderProject();
  phase(kind === 'extract' ? 'changes' : 'results');
  watch(run.id, projectId, ++state.epoch);
}

async function retryRun(runId) {
  const run = await api(`/api/runs/${runId}/retry`, { method: 'POST' });
  const index = state.project.runs.findIndex((item) => item.id === runId);
  state.project.runs[index] = run;
  renderProject();
  watch(run.id, state.project.id, ++state.epoch);
}

async function watch(runId, projectId, epoch) {
  try {
    const result = await api(`/api/runs/${runId}`);
    if (state.epoch !== epoch || state.project?.id !== projectId) return;
    const index = state.project.runs.findIndex((item) => item.id === runId);
    state.project.runs[index] = result.run;
    if (result.run.status !== 'running') {
      const completed = await api(`/api/projects/${projectId}`);
      if (state.epoch !== epoch) return;
      state.project = completed;
      renderProject();
      await loadHistory();
      return;
    }
    if (result.run.kind === 'generate') renderResults();
    else renderExtractionStatus();
    controls();
    refreshIcons();
    setTimeout(() => watch(runId, projectId, epoch), 1200);
  } catch (error) {
    if (state.epoch === epoch) {
      notice(`進捗を取得できません: ${error.message}`);
      if (error.status !== 404) setTimeout(() => watch(runId, projectId, epoch), 4000);
    }
  }
}

function selectedRun() {
  const runs = state.project?.runs.filter((run) => run.kind === 'generate') || [];
  return runs.find((run) => run.id === state.selectedRun) || runs.at(-1);
}

function renderResults() {
  const runs = state.project.runs.filter((run) => run.kind === 'generate');
  const run = selectedRun();
  const select = $('#run-select');
  select.replaceChildren(...[...runs].reverse().map((item) => new Option(`版 ${item.revision} · ${dateLabel(item.created_at)} · ${statusNames[item.status]}`, item.id)));
  select.hidden = !runs.length;
  if (run) select.value = run.id;
  renderRunStatus('#generation-run-status', run);
  renderProgressLog('#generation-progress', run);
  $('#run-issues').replaceChildren();
  $('#proposal-area').hidden = !run || !Object.keys(run.proposals).length;
  $('#result-empty').hidden = Boolean(run && (Object.keys(run.proposals).length || run.status === 'running'));
  $('#candidate-results').replaceChildren();
  if (!run) return;
  renderGenerationCounts(run);
  renderIssues(run);
  const proposals = Object.values(run.proposals);
  const proposalSelect = $('#proposal-select');
  proposalSelect.replaceChildren(...proposals.map((item) => new Option(item.file_path, item.id)));
  if (proposals.some((item) => item.id === state.selectedProposal)) proposalSelect.value = state.selectedProposal;
  renderDocument();
  renderCandidates(run);
}

function renderRunStatus(selector, run) {
  const status = $(selector);
  status.hidden = !run;
  if (!run) {
    status.replaceChildren();
    delete status.dataset.status;
    return;
  }
  const busy = run.status === 'running';
  if (status.dataset.status !== run.status) {
    status.dataset.status = run.status;
    const indicator = busy ? node('span', 'spinner') : icon(run.status === 'completed' ? 'circle-check' : 'circle-alert');
    indicator.setAttribute('aria-hidden', 'true');
    status.replaceChildren(indicator, node('span'));
  }
  const steps = busy ? Object.values(run.active_steps || {}).join(' / ') : '';
  const label = busy ? steps || stageNames[run.stage] || statusNames.running : statusNames[run.status];
  if (status.lastElementChild.textContent !== label) status.lastElementChild.textContent = label;
}

function renderGenerationCounts(run) {
  const count = Object.values(run.assessments).reduce((total, items) => total + Object.keys(items).length, 0);
  $('#generation-counts').textContent = `${run.changes.length} 件の要件 / ${count} 件の判断 / ${Object.keys(run.proposals).length} 件の修正案`;
}

function renderIssues(run) {
  const issues = $('#run-issues');
  if (run.revision !== state.project.revision) issues.append(node('p', '', 'この結果は過去の版です。要件は更新されています。'));
  if (run.held_requirements?.length) {
    issues.append(node('p', '', '次の要件は保留のため、修正案に含めていません。'),
      ...run.held_requirements.map((message) => node('p', '', message)));
  }
  issues.append(...run.issues.map((message) => node('p', '', message)));
  if (state.project.is_owner && ['review', 'failed', 'interrupted'].includes(run.status) &&
      run.revision === state.project.revision) {
    const retry = node('button', 'button secondary');
    retry.append(icon('rotate-cw'), node('span', '', '未完了の処理を再実行'));
    retry.disabled = running();
    retry.addEventListener('click', () => action(() => retryRun(run.id)));
    issues.append(retry);
  }
}

function renderDocument() {
  const run = selectedRun();
  const proposalId = $('#proposal-select').value;
  const proposal = run && Object.values(run.proposals).find((item) => item.id === proposalId);
  if (!proposal) return;
  state.selectedProposal = proposal.id;
  $('#proposal-summary').textContent = proposal.summary;
  const content = $('#document-content');
  content.replaceChildren();
  const lines = proposal[state.document].split('\n');
  const fragment = document.createDocumentFragment();
  for (const line of lines) {
    const style = state.document !== 'diff' ? '' : line.startsWith('@@') ? 'diff-header' :
      line.startsWith('+') && !line.startsWith('+++') ? 'diff-add' : line.startsWith('-') && !line.startsWith('---') ? 'diff-remove' : '';
    fragment.append(node('span', `code-line ${style}`, line || ' '));
  }
  content.append(fragment);
  $$('[data-document]').forEach((button) => {
    const active = button.dataset.document === state.document;
    button.setAttribute('aria-selected', String(active));
    button.tabIndex = active ? 0 : -1;
  });
  content.setAttribute('aria-labelledby', `tab-${state.document}`);
}

async function downloadProposal(kind) {
  const { id } = state.project;
  const proposal = state.selectedProposal;
  const response = await apiResponse(`/api/projects/${id}/proposals/${proposal}/download?format=${kind}`);
  const url = URL.createObjectURL(await response.blob());
  const link = node('a');
  link.href = url;
  link.download = `proposal-${proposal}.${kind === 'markdown' ? 'md' : 'diff'}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderCandidates(run) {
  const container = $('#candidate-results');
  const evidence = run.evidence_candidates || {};
  if (!Object.keys(run.candidates).length && !Object.keys(evidence).length) return;
  container.append(node('h2', '', '選定結果'));
  for (const change of run.changes) {
    const matches = Object.hasOwn(run.candidates, change.id) ? run.candidates[change.id] : undefined;
    const grounds = Object.hasOwn(evidence, change.id) ? evidence[change.id] : undefined;
    if (!matches && !grounds) continue;
    const group = node('details', 'candidate-group');
    group.append(node('summary', '', change.summary));
    const scroll = node('div', 'table-scroll');
    const table = node('table');
    const head = node('thead');
    const header = node('tr');
    ['仕様書', '候補の出どころ', '修正必要性', '検索関連度', '選定'].forEach((label) => header.append(node('th', '', label)));
    head.append(header);
    const body = node('tbody');
    const byId = (items = []) => new Map(items.map((item) => [item.document_id, item]));
    const searchResults = byId(matches);
    const evidenceResults = byId(grounds);
    const assessments = run.assessments[change.id] || {};
    const candidates = [...new Map([...evidenceResults, ...searchResults]).values()].sort(
      (left, right) => (assessments[right.document_id]?.score ?? -1) - (assessments[left.document_id]?.score ?? -1));
    for (const item of candidates) {
      const chosen = run.selections[change.id] === item.document_id;
      const score = assessments[item.document_id]?.score;
      const search = searchResults.get(item.document_id);
      const origin = [evidenceResults.has(item.document_id) ? '要件整理の根拠' : '', search ? 'KB 検索' : ''].filter(Boolean);
      const row = node('tr', chosen ? 'selected' : '');
      row.append(node('td', '', item.file_path), node('td', '', origin.join('・')),
        node('td', '', score === undefined ? '未評価' : `${(score * 100).toFixed(1)}%`),
        node('td', '', search ? search.max_score.toFixed(3) : '—'),
        node('td', 'selected-mark', chosen ? `対象（${search ? 'KB 検索' : '整理根拠から選定'}）` : ''));
      body.append(row);
    }
    table.append(head, body);
    scroll.append(table);
    group.append(scroll);
    container.append(group);
  }
}

function requestData(includeVersion = false) {
  const data = new FormData();
  data.append('request', $('#request-text').value);
  if (includeVersion) data.append('spec_version', $('#spec-version').value);
  state.files.forEach((file) => data.append('files', file));
  return data;
}

function clearMaskPreview() {
  $('#mask-preview').hidden = true;
  $('#mask-status').textContent = '';
  for (const id of ['mask-request', 'mask-attachments', 'mask-roles', 'mask-instruction', 'mask-message', 'mask-schema']) {
    $(`#${id}`).replaceChildren();
  }
}

function renderMaskPreview(preview) {
  const data = JSON.parse(preview.message);
  $('#mask-request').textContent = data.request || '（変更要求の本文なし）';
  $('#mask-roles').textContent = data.target_roles;
  $('#mask-instruction').textContent = preview.system_prompt;
  $('#mask-message').textContent = JSON.stringify(data, null, 2);
  $('#mask-schema').textContent = JSON.stringify(preview.response_schema, null, 2);
  for (const [index, attachment] of data.attachments.entries()) {
    const heading = node('h3', '', `添付 ${index + 1}：${attachment.filename}`);
    const text = node('pre', 'masked-text', attachment.text);
    text.tabIndex = 0;
    text.setAttribute('aria-label', `添付 ${index + 1} のマスク後の本文`);
    $('#mask-attachments').append(heading, text);
  }
  $('#mask-preview').hidden = false;
  $('#mask-status').textContent = 'マスクが完了しました。抽出用 LLM には送信していません。';
  $('#mask-preview-heading').focus();
}

async function previewMask() {
  clearMaskPreview();
  $('#mask-status').textContent = 'マスクを実行中です。';
  $('#mask-button span').textContent = 'マスク中…';
  try {
    const preview = state.project
      ? await api(`/api/projects/${state.project.id}/extraction-previews`, jsonOptions('POST', { revision: state.project.revision }))
      : await api('/api/extraction-previews', { method: 'POST', body: requestData() });
    renderMaskPreview(preview);
  } catch (error) {
    clearMaskPreview();
    throw error;
  } finally {
    $('#mask-button span').textContent = 'マスクのみ実行・確認';
  }
}

$('#mask-button').addEventListener('click', () => action(previewMask));
$('#refresh-spec-versions').addEventListener('click', () => action(refreshSpecVersions));
$('#close-mask-preview').addEventListener('click', () => {
  clearMaskPreview();
  $('#mask-button').focus();
});
$('#request-form').addEventListener('submit', (event) => {
  event.preventDefault();
  action(async () => {
    if (state.project && !confirm('要件を再抽出しますか？現在の要件は置き換わります。')) return;
    if (!state.project) {
      state.project = await api('/api/projects', { method: 'POST', body: requestData(true) });
      state.files = [];
      state.dirty = false;
      renderProject();
      await loadHistory();
    }
    clearMaskPreview();
    await startRun('extract');
  });
});

$('#changes-form').addEventListener('submit', (event) => {
  event.preventDefault();
  action(async () => { await saveChanges(); await startRun('generate'); });
});
$('#save-changes').addEventListener('click', () => action(saveChanges));
$('#add-change').addEventListener('click', () => {
  const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('');
  appendChange({ id, summary: '' });
  markDirty();
  refreshIcons();
  $$('.change-item').at(-1).querySelector('input').focus();
});
$('#files').addEventListener('change', (event) => {
  clearMaskPreview();
  state.files.push(...event.target.files);
  state.dirty = true;
  event.target.value = '';
  renderFiles();
});
$('#request-text').addEventListener('input', () => {
  clearMaskPreview();
  if (!state.project) state.dirty = true;
});
$('#new-project').addEventListener('click', resetProject);
$('#toggle-visibility').addEventListener('click', () => action(toggleVisibility));
for (const kind of ['markdown', 'diff']) {
  $(`#download-${kind}`).addEventListener('click', () => action(() => downloadProposal(kind)));
}
$('#delete-project').addEventListener('click', () => action(async () => {
  if (!confirm('この案件と保存済みの資料・修正案を削除しますか？')) return;
  await api(`/api/projects/${state.project.id}`, { method: 'DELETE' });
  state.dirty = false;
  state.pending = false;
  resetProject();
}));
$$('[data-phase]').forEach((button) => button.addEventListener('click', () => phase(button.dataset.phase)));
$('#run-select').addEventListener('change', (event) => {
  state.selectedRun = event.target.value;
  state.selectedProposal = null;
  renderResults();
  refreshIcons();
});
$('#proposal-select').addEventListener('change', renderDocument);
$$('[data-document]').forEach((button) => button.addEventListener('click', () => {
  state.document = button.dataset.document;
  renderDocument();
}));
$('#document-tabs').addEventListener('keydown', (event) => {
  const tabs = $$('[data-document]');
  const index = tabs.indexOf(document.activeElement);
  if (index < 0 || !['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(event.key)) return;
  event.preventDefault();
  const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 :
    (index + (event.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length;
  tabs[next].click();
  tabs[next].focus();
});
$('#history-toggle').addEventListener('click', () => {
  const open = $('#sidebar').classList.toggle('open');
  $('#history-toggle').setAttribute('aria-expanded', String(open));
});
window.addEventListener('beforeunload', (event) => {
  if (state.dirty) { event.preventDefault(); event.returnValue = ''; }
});

async function initialize() {
  refreshIcons();
  controls();
  api('/api/spec-versions').then((versions) => { state.specVersions = versions; })
    .catch((error) => notice(error.message))
    .finally(() => { state.specVersionsLoading = false; renderSpecVersions(); });
  try {
    const health = await api('/api/health');
    $('#connection').textContent = health.ai_configured ? 'AI 設定済み' : 'AI 未設定';
    $('#connection').classList.add(health.ai_configured ? 'ready' : 'unconfigured');
    browserId = await initializeBrowser();
    controls();
    await loadHistory();
  } catch (error) { notice(error.message); }
}

initialize();
