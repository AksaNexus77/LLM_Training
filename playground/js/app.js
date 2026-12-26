/**
 * Browser UI controller for the N-Gram Language Model Playground.
 *
 * Uses safe DOM creation helpers (`el`, `textContent`) rather than interpolating
 * untrusted user text into `innerHTML`.
 */

import { BUILTIN_CORPORA, DEFAULT_CORPUS_ID, getCorpusById } from "./corpora.js";
import {
  generateText,
  MAX_GENERATION_LENGTH,
  MIN_GENERATION_LENGTH,
} from "./generator.js";
import { buildAllModels, getModelLabel, SUPPORTED_N_VALUES } from "./ngram.js";
import { compareModels, formatPercent, getDistribution } from "./probability.js";
import { analyzeCorpus, tokenizeText } from "./tokenizer.js";

const THEME_STORAGE_KEY = "ngram-playground-theme";

const state = {
  selectedN: 2,
  analysis: null,
  modelsByN: null,
  isDirty: false,
  lastTrainedText: "",
  lastGeneration: null,
};

const elements = {
  themeToggle: document.getElementById("theme-toggle"),
  themeIcon: document.getElementById("theme-icon"),
  themeLabel: document.getElementById("theme-label"),
  menuToggle: document.getElementById("menu-toggle"),
  siteNav: document.getElementById("site-nav"),

  presetSelect: document.getElementById("corpus-preset"),
  loadPresetBtn: document.getElementById("load-preset-btn"),
  clearCorpusBtn: document.getElementById("clear-corpus-btn"),
  presetDescription: document.getElementById("preset-description"),
  corpusInput: document.getElementById("corpus-input"),
  corpusMessage: document.getElementById("corpus-message"),

  metricWords: document.getElementById("metric-words"),
  metricSentences: document.getElementById("metric-sentences"),
  metricVocab: document.getElementById("metric-vocab"),
  metricAvgLen: document.getElementById("metric-avg-len"),

  ngramRadios: document.querySelectorAll('input[name="ngram-order"]'),
  contextExplanation: document.getElementById("context-explanation"),
  tokenSlots: document.getElementById("token-slots"),
  trainBtn: document.getElementById("train-btn"),
  trainStatus: document.getElementById("train-status"),

  statsModelLabel: document.getElementById("stats-model-label"),
  statUniqueNgrams: document.getElementById("stat-unique-ngrams"),
  statTotalNgrams: document.getElementById("stat-total-ngrams"),
  statContexts: document.getElementById("stat-contexts"),
  statSentencesUsed: document.getElementById("stat-sentences-used"),

  explorerForm: document.getElementById("explorer-form"),
  contextInput: document.getElementById("context-input"),
  contextInputHint: document.getElementById("context-input-hint"),
  explorerChips: document.getElementById("explorer-chips"),
  explorerOutput: document.getElementById("explorer-output"),

  generatorForm: document.getElementById("generator-form"),
  promptInput: document.getElementById("prompt-input"),
  promptHint: document.getElementById("prompt-hint"),
  genLengthInput: document.getElementById("gen-length"),
  regenerateBtn: document.getElementById("regenerate-btn"),
  resetGenBtn: document.getElementById("reset-gen-btn"),
  generatorOutput: document.getElementById("generator-output"),

  compareForm: document.getElementById("compare-form"),
  compareInput: document.getElementById("compare-input"),
  compareInsight: document.getElementById("compare-insight"),
  compareTbody: document.getElementById("compare-tbody"),

  liveSparsity: document.getElementById("live-sparsity"),
};

/* ---------- Small DOM & Formatting Helpers ---------- */

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text !== undefined && text !== null) {
    node.textContent = String(text);
  }
  return node;
}

function clearNode(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function createCallout(variant, text) {
  return el("div", `callout callout-${variant}`, text);
}

function createTokenPill(word, variant = "") {
  return el("span", variant ? `token-pill ${variant}` : "token-pill", word);
}

function pluralize(count, singular, plural = `${singular}s`) {
  return count === 1 ? singular : plural;
}

function getActiveModel() {
  return state.modelsByN ? state.modelsByN[state.selectedN] : null;
}

/* ---------- Theme & Responsive Navigation ---------- */

function applyTheme(theme) {
  const normalized = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", normalized);
  const isDark = normalized === "dark";
  elements.themeIcon.textContent = isDark ? "☀" : "☾";
  elements.themeLabel.textContent = isDark ? "Light" : "Dark";
  elements.themeToggle.setAttribute("aria-pressed", String(isDark));
  elements.themeToggle.setAttribute(
    "aria-label",
    isDark ? "Switch to light theme" : "Switch to dark theme",
  );
}

function initTheme() {
  let saved = null;
  try {
    saved = window.localStorage.getItem(THEME_STORAGE_KEY);
  } catch {
    saved = null;
  }

  if (saved === "light" || saved === "dark") {
    applyTheme(saved);
    return;
  }

  const prefersDark =
    window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(prefersDark ? "dark" : "light");
}

function toggleTheme() {
  document.documentElement.classList.add("theme-transitions");
  const current = document.documentElement.getAttribute("data-theme");
  const next = current === "dark" ? "light" : "dark";
  applyTheme(next);
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch {
    // Ignore storage errors in restricted browsing modes.
  }
}

function initNavigation() {
  elements.menuToggle.addEventListener("click", () => {
    const isOpen = elements.siteNav.classList.toggle("is-open");
    elements.menuToggle.setAttribute("aria-expanded", String(isOpen));
  });

  elements.siteNav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      elements.siteNav.classList.remove("is-open");
      elements.menuToggle.setAttribute("aria-expanded", "false");
    });
  });
}

/* ---------- Corpus Controls ---------- */

function populatePresetOptions() {
  clearNode(elements.presetSelect);
  for (const corpus of BUILTIN_CORPORA) {
    const option = document.createElement("option");
    option.value = corpus.id;
    option.textContent = corpus.label;
    elements.presetSelect.appendChild(option);
  }
  elements.presetSelect.value = DEFAULT_CORPUS_ID;
  updatePresetDescription();
}

function updatePresetDescription() {
  const corpus = getCorpusById(elements.presetSelect.value);
  elements.presetDescription.textContent = corpus.description;
}

function updateLiveCorpusMetrics() {
  const analysis = analyzeCorpus(elements.corpusInput.value);
  elements.metricWords.textContent = analysis.totalWords.toLocaleString();
  elements.metricSentences.textContent = analysis.totalSentences.toLocaleString();
  elements.metricVocab.textContent = analysis.uniqueWords.toLocaleString();
  elements.metricAvgLen.textContent = analysis.avgSentenceLength.toFixed(1);
  return analysis;
}

function setTrainStatus(label, mode = "ok") {
  elements.trainStatus.textContent = label;
  elements.trainStatus.classList.toggle("is-dirty", mode === "dirty");
  elements.trainStatus.classList.toggle("is-empty", mode === "empty");
}

function updateContextDiagram() {
  const n = state.selectedN;
  const ctx = n - 1;
  const label = getModelLabel(n);

  elements.contextExplanation.textContent =
    `${label} (N=${n}) uses the previous ${ctx} ${pluralize(ctx, "word")} as context to predict 1 next word:`;

  clearNode(elements.tokenSlots);
  for (let i = 1; i <= ctx; i += 1) {
    elements.tokenSlots.appendChild(createTokenPill(`w${i}`));
  }
  elements.tokenSlots.appendChild(el("span", "slot-arrow", "→"));
  elements.tokenSlots.appendChild(createTokenPill("next ?", "is-target"));

  const hint = `(needs at least ${ctx} ${pluralize(ctx, "word")} for ${label})`;
  elements.contextInputHint.textContent = hint;
  elements.promptHint.textContent = `(minimum ${ctx} ${pluralize(ctx, "word")})`;
}

/* ---------- Training ---------- */

function trainModels() {
  const rawText = elements.corpusInput.value;
  const analysis = updateLiveCorpusMetrics();
  state.analysis = analysis;

  if (analysis.totalWords === 0) {
    state.modelsByN = null;
    state.isDirty = false;
    state.lastTrainedText = "";
    elements.corpusMessage.hidden = false;
    elements.corpusMessage.textContent =
      "The corpus is empty. Enter some text or load an example corpus before training.";
    setTrainStatus("No corpus", "empty");
    renderTrainingStats();
    renderExplorerChips();
    renderExplorer();
    renderCompare();
    renderSparsitySnapshot();
    return;
  }

  state.modelsByN = buildAllModels(analysis.sentences, SUPPORTED_N_VALUES);
  state.lastTrainedText = rawText;
  state.isDirty = false;

  const active = getActiveModel();
  if (active && active.totalNGrams === 0) {
    elements.corpusMessage.hidden = false;
    elements.corpusMessage.textContent =
      `All ${analysis.totalSentences} ${pluralize(analysis.totalSentences, "sentence")} ` +
      `in this corpus ${analysis.totalSentences === 1 ? "is" : "are"} shorter than ${active.n} words, ` +
      `so the ${active.label} model learned 0 N-grams. Add longer sentences or pick a smaller N.`;
    setTrainStatus(`0 ${active.label} N-grams`, "dirty");
  } else {
    elements.corpusMessage.hidden = true;
    setTrainStatus("Models trained", "ok");
  }

  renderTrainingStats();
  renderExplorerChips();
  renderExplorer();
  renderCompare();
  renderSparsitySnapshot();
}

function renderTrainingStats() {
  const model = getActiveModel();
  elements.statsModelLabel.textContent = getModelLabel(state.selectedN);

  if (!model) {
    elements.statUniqueNgrams.textContent = "—";
    elements.statTotalNgrams.textContent = "—";
    elements.statContexts.textContent = "—";
    elements.statSentencesUsed.textContent = "—";
    return;
  }

  elements.statUniqueNgrams.textContent = model.uniqueNGrams.toLocaleString();
  elements.statTotalNgrams.textContent = model.totalNGrams.toLocaleString();
  elements.statContexts.textContent = model.observedContexts.toLocaleString();
  elements.statSentencesUsed.textContent =
    `${model.sentencesUsed} used / ${model.skippedShortSentences} skipped`;
}

/* ---------- Probability Explorer ---------- */

function renderExplorerChips() {
  clearNode(elements.explorerChips);
  const model = getActiveModel();

  if (!model || model.topContexts.length === 0) {
    elements.explorerChips.appendChild(el("span", "helper-text", "No contexts observed yet."));
    return;
  }

  const samples = model.topContexts.slice(0, 7);
  for (const ctx of samples) {
    const chip = el("button", "chip", ctx.key);
    chip.type = "button";
    chip.title = `${ctx.count} occurrence${ctx.count === 1 ? "" : "s"}, ${ctx.uniqueNext} candidate next ${pluralize(ctx.uniqueNext, "word")}`;
    chip.addEventListener("click", () => {
      elements.contextInput.value = ctx.key;
      renderExplorer();
    });
    elements.explorerChips.appendChild(chip);
  }
}

function renderExplorer() {
  clearNode(elements.explorerOutput);
  const model = getActiveModel();

  if (!model) {
    elements.explorerOutput.appendChild(
      createCallout("warning", "Train a model first to explore next-word probabilities."),
    );
    return;
  }

  if (model.totalNGrams === 0) {
    elements.explorerOutput.appendChild(
      createCallout(
        "warning",
        `The ${model.label} (N=${model.n}) model learned 0 N-grams because every sentence is shorter than ${model.n} words.`,
      ),
    );
    return;
  }

  const rawPrompt = elements.contextInput.value;
  const tokens = tokenizeText(rawPrompt);
  const dist = getDistribution(model, tokens);

  if (dist.status === "empty") {
    elements.explorerOutput.appendChild(
      el(
        "p",
        "empty-state",
        `Enter at least ${model.contextSize} ${pluralize(model.contextSize, "word")} or click one of the observed contexts above.`,
      ),
    );
    return;
  }

  if (dist.status === "too_short") {
    elements.explorerOutput.appendChild(
      createCallout(
        "warning",
        `You entered ${tokens.length} ${pluralize(tokens.length, "word")}, but ${model.label} (N=${model.n}) requires a ${model.contextSize}-word context.`,
      ),
    );
    return;
  }

  if (dist.truncated) {
    const note = el("div", "callout callout-info");
    note.append(
      `Your input has ${tokens.length} words. Because ${model.label} only looks at the last ${model.contextSize} ${pluralize(model.contextSize, "word")}, `,
      `it ignored "${dist.ignoredPrefix.join(" ")}" and queried "${dist.key}".`,
    );
    elements.explorerOutput.appendChild(note);
  }

  if (dist.status === "unseen") {
    const box = createCallout(
      "warning",
      `Unseen context: "${dist.key}" never appeared before another word inside any sentence of your corpus. ` +
        `Count(context) = 0, so P(next word | "${dist.key}") is undefined.`,
    );
    elements.explorerOutput.appendChild(box);
    return;
  }

  // Context token strip + probability sum verification
  const metaBar = el("div", "meta-bar");
  const tokenStrip = el("div", "meta-tokens");
  tokenStrip.append(el("span", "", "Active context:"));
  for (const token of dist.contextTokens) {
    tokenStrip.appendChild(createTokenPill(token));
  }
  tokenStrip.appendChild(el("span", "", `(${dist.totalContextCount} total ${pluralize(dist.totalContextCount, "occurrence")})`));

  const sumPill = el(
    "span",
    "sum-pill",
    `ΣP = ${dist.probabilitySum.toFixed(4)} ${dist.isValidSum ? "✓" : "!"}`,
  );
  metaBar.append(tokenStrip, sumPill);
  elements.explorerOutput.appendChild(metaBar);

  if (dist.isDeterministic) {
    elements.explorerOutput.appendChild(
      createCallout(
        "info",
        `Deterministic context: in your corpus, "${dist.key}" is only ever followed by "${dist.candidates[0].word}", so its probability is 100.00%.`,
      ),
    );
  }

  const tableWrap = el("div", "table-scroll");
  const table = el("table", "data-table");
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const [label, cls] of [
    ["Candidate next word", ""],
    ["Count", "num"],
    ["Probability", "prob-col"],
    ["Calculation (Count / Total)", ""],
  ]) {
    const th = el("th", cls, label);
    th.scope = "col";
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  dist.candidates.forEach((candidate, index) => {
    const tr = document.createElement("tr");
    tr.appendChild(el("td", "word-cell", candidate.word));
    tr.appendChild(el("td", "num", candidate.count));

    const barTd = el("td", "prob-col");
    const barWrap = el("div", "prob-bar-wrap");
    const track = el("div", "prob-track");
    track.setAttribute("role", "progressbar");
    track.setAttribute("aria-label", `Probability of ${candidate.word}`);
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "100");
    track.setAttribute("aria-valuenow", (candidate.probability * 100).toFixed(1));

    const fill = el("div", index === 0 ? "prob-fill" : "prob-fill is-secondary");
    fill.style.width = `${Math.max(2, candidate.probability * 100).toFixed(2)}%`;
    track.appendChild(fill);

    barWrap.append(track, el("span", "prob-value", candidate.percentage));
    barTd.appendChild(barWrap);
    tr.appendChild(barTd);

    tr.appendChild(el("td", "formula-cell", candidate.formula));
    tbody.appendChild(tr);
  });

  table.appendChild(tbody);
  tableWrap.appendChild(table);
  elements.explorerOutput.appendChild(tableWrap);
}

/* ---------- Text Generation ---------- */

function handleGenerate() {
  const model = getActiveModel();
  if (!model) {
    renderGenerationError("Train a model first before generating text.");
    return;
  }

  const rawLength = elements.genLengthInput.value.trim();
  const parsedLength = rawLength === "" ? NaN : Number(rawLength);
  const result = generateText(model, elements.promptInput.value, parsedLength);
  state.lastGeneration = result;

  if (!result.ok) {
    renderGenerationError(result.error);
    return;
  }

  renderGenerationResult(result, model);
}

function renderGenerationError(message) {
  clearNode(elements.generatorOutput);
  elements.generatorOutput.appendChild(createCallout("error", message));
}

function renderGenerationResult(result, model) {
  clearNode(elements.generatorOutput);

  const outputBox = el("div", "gen-output-box");
  outputBox.appendChild(el("span", "gen-prompt", result.promptTokens.join(" ")));
  if (result.generatedWords.length > 0) {
    outputBox.append(" ");
    outputBox.appendChild(el("span", "gen-generated", result.generatedWords.join(" ")));
  }
  elements.generatorOutput.appendChild(outputBox);

  const legend = el("div", "gen-legend");
  const promptItem = document.createElement("span");
  promptItem.append(el("span", "legend-swatch is-prompt"), "Starting prompt");
  const genItem = document.createElement("span");
  genItem.append(
    el("span", "legend-swatch is-generated"),
    `Generated (${result.generatedWords.length} / ${result.requestedLength} requested)`,
  );
  legend.append(promptItem, genItem);
  elements.generatorOutput.appendChild(legend);

  if (result.stoppedReason === "unseen_context") {
    const unseenStr = result.unseenContext ? result.unseenContext.join(" ") : "";
    const msg =
      `Stopped after ${result.generatedWords.length} of ${result.requestedLength} requested ${pluralize(result.requestedLength, "word")}: ` +
      `the ${model.label} model reached the unseen context "${unseenStr}", which never appeared before another word in your corpus. ` +
      `Generation stops here rather than inventing a random prediction.`;
    elements.generatorOutput.appendChild(createCallout("warning", msg));
  } else {
    elements.generatorOutput.appendChild(
      createCallout(
        "success",
        `Generated all ${result.generatedWords.length} requested ${pluralize(result.generatedWords.length, "word")} using ${model.label} (N=${model.n}).`,
      ),
    );
  }

  if (result.steps.length > 0) {
    const details = el("details", "trace-details");
    const summary = el(
      "summary",
      "",
      `View step-by-step sampling trace (${result.steps.length} ${pluralize(result.steps.length, "step")})`,
    );
    details.appendChild(summary);

    const wrap = el("div", "table-scroll");
    const table = el("table", "data-table");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const [label, cls] of [
      ["Step", "num"],
      ["Context used", ""],
      ["Sampled word", ""],
      ["Count / Total", "num"],
      ["Probability", "num"],
      ["Options", "num"],
    ]) {
      const th = el("th", cls, label);
      th.scope = "col";
      headRow.appendChild(th);
    }
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    for (const step of result.steps) {
      const tr = document.createElement("tr");
      tr.appendChild(el("td", "num", step.step));
      tr.appendChild(el("td", "formula-cell", step.context.join(" ")));
      tr.appendChild(el("td", "word-cell", step.chosenWord));
      tr.appendChild(el("td", "num", `${step.count} / ${step.contextTotal}`));
      tr.appendChild(el("td", "num", step.percentage));
      tr.appendChild(el("td", "num", step.candidateCount));
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    wrap.appendChild(table);
    details.appendChild(wrap);
    elements.generatorOutput.appendChild(details);
  }
}

function resetGeneration() {
  state.lastGeneration = null;
  elements.genLengthInput.value = "10";
  clearNode(elements.generatorOutput);
  const p = el("p", "empty-state");
  p.append("Click ", el("strong", "", "Generate"), " to sample a continuation from the trained model.");
  elements.generatorOutput.appendChild(p);
}

/* ---------- Compare Models ---------- */

function renderCompare() {
  clearNode(elements.compareTbody);

  if (!state.modelsByN) {
    elements.compareInsight.textContent =
      "Train a model first to compare Bigram, Trigram, 4-Gram, and 5-Gram side by side.";
    return;
  }

  const probeTokens = tokenizeText(elements.compareInput.value);
  const { rows, insight } = compareModels(state.modelsByN, probeTokens);
  elements.compareInsight.textContent = insight;

  for (const row of rows) {
    const tr = document.createElement("tr");
    tr.appendChild(el("td", "word-cell", `${row.label} (N=${row.n})`));
    tr.appendChild(el("td", "", `${row.contextSize} ${pluralize(row.contextSize, "word")}`));
    tr.appendChild(el("td", "num", row.uniqueNGrams.toLocaleString()));
    tr.appendChild(el("td", "num", row.observedContexts.toLocaleString()));

    const dist = row.distribution;
    const ctxTd = el("td", "formula-cell");
    if (dist.status === "empty") {
      ctxTd.textContent = "—";
    } else if (dist.status === "too_short") {
      ctxTd.appendChild(el("span", "badge-short", `needs ${row.contextSize} words`));
    } else {
      ctxTd.textContent = dist.key;
    }
    tr.appendChild(ctxTd);

    const predTd = el("td", "");
    const probTd = el("td", "prob-col");
    const optTd = el("td", "num");

    if (dist.status === "ok" && row.topCandidate) {
      predTd.className = "word-cell";
      predTd.textContent = row.topCandidate.word;

      const barWrap = el("div", "prob-bar-wrap");
      const track = el("div", "prob-track");
      const fill = el("div", "prob-fill");
      fill.style.width = `${Math.max(2, row.topCandidate.probability * 100).toFixed(2)}%`;
      track.appendChild(fill);
      barWrap.append(track, el("span", "prob-value", row.topCandidate.percentage));
      probTd.appendChild(barWrap);

      optTd.textContent = String(dist.candidates.length);
    } else if (dist.status === "unseen") {
      predTd.appendChild(el("span", "badge-unseen", "unseen"));
      probTd.textContent = "0 / 0 (undefined)";
      probTd.className = "formula-cell";
      optTd.textContent = "0";
    } else if (dist.status === "too_short") {
      predTd.appendChild(el("span", "badge-short", "too short"));
      probTd.textContent = "—";
      optTd.textContent = "—";
    } else {
      predTd.textContent = "—";
      probTd.textContent = "—";
      optTd.textContent = "—";
    }

    tr.append(predTd, probTd, optTd);
    elements.compareTbody.appendChild(tr);
  }
}

/* ---------- Live Sparsity Table in Educational Section ---------- */

function renderSparsitySnapshot() {
  clearNode(elements.liveSparsity);
  if (!state.modelsByN) {
    return;
  }

  const wrap = el("div", "table-scroll");
  const table = el("table", "data-table");
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const [label, cls] of [
    ["Current corpus model", ""],
    ["Unique N-grams", "num"],
    ["Observed contexts", "num"],
    ["Single-option contexts", "num"],
    ["Short sentences skipped", "num"],
  ]) {
    const th = el("th", cls, label);
    th.scope = "col";
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  for (const n of SUPPORTED_N_VALUES) {
    const model = state.modelsByN[n];
    const singleOption = model.topContexts.filter((c) => c.uniqueNext === 1).length;
    const share =
      model.observedContexts > 0
        ? ` (${formatPercent(singleOption / model.observedContexts)})`
        : "";
    const tr = document.createElement("tr");
    tr.appendChild(el("td", "word-cell", `${model.label} (N=${n})`));
    tr.appendChild(el("td", "num", model.uniqueNGrams.toLocaleString()));
    tr.appendChild(el("td", "num", model.observedContexts.toLocaleString()));
    tr.appendChild(el("td", "num", `${singleOption}${share}`));
    tr.appendChild(el("td", "num", model.skippedShortSentences.toLocaleString()));
    tbody.appendChild(tr);
  }

  table.appendChild(tbody);
  wrap.appendChild(table);
  elements.liveSparsity.appendChild(wrap);
}

/* ---------- Preset Loading & Event Wiring ---------- */

function loadCorpusPreset(presetId) {
  const corpus = getCorpusById(presetId);
  elements.corpusInput.value = corpus.text;
  elements.presetDescription.textContent = corpus.description;
  elements.promptInput.value = corpus.defaultPrompt;

  // Pick sensible default Explorer and Compare phrases from the preset itself.
  if (corpus.id === "royal") {
    elements.contextInput.value = "loved";
    elements.compareInput.value = "in the royal garden";
  } else if (corpus.id === "routines") {
    elements.contextInput.value = "in";
    elements.compareInput.value = "in the morning i";
  } else {
    elements.contextInput.value = "language";
    elements.compareInput.value = "a language model";
  }

  trainModels();
  resetGeneration();
}

function wireEvents() {
  elements.themeToggle.addEventListener("click", toggleTheme);

  elements.presetSelect.addEventListener("change", updatePresetDescription);

  elements.loadPresetBtn.addEventListener("click", () => {
    loadCorpusPreset(elements.presetSelect.value);
  });

  elements.clearCorpusBtn.addEventListener("click", () => {
    elements.corpusInput.value = "";
    elements.contextInput.value = "";
    elements.promptInput.value = "";
    elements.compareInput.value = "";
    updateLiveCorpusMetrics();
    state.modelsByN = null;
    state.isDirty = false;
    state.lastTrainedText = "";
    elements.corpusMessage.hidden = true;
    setTrainStatus("Cleared", "empty");
    renderTrainingStats();
    renderExplorerChips();
    renderExplorer();
    renderCompare();
    renderSparsitySnapshot();
    resetGeneration();
  });

  elements.corpusInput.addEventListener("input", () => {
    updateLiveCorpusMetrics();
    if (elements.corpusInput.value !== state.lastTrainedText) {
      state.isDirty = true;
      setTrainStatus("Unsaved changes — retrain", "dirty");
    } else if (state.modelsByN) {
      state.isDirty = false;
      setTrainStatus("Models trained", "ok");
    }
  });

  elements.ngramRadios.forEach((radio) => {
    radio.addEventListener("change", () => {
      if (!radio.checked) {
        return;
      }
      state.selectedN = Number(radio.value);
      updateContextDiagram();

      const model = getActiveModel();
      if (model && model.topContexts.length > 0) {
        // Keep user's context if it is already long enough; otherwise seed a helpful example.
        const currentTokens = tokenizeText(elements.contextInput.value);
        if (currentTokens.length < model.contextSize) {
          elements.contextInput.value = model.topContexts[0].key;
        }
        const promptTokens = tokenizeText(elements.promptInput.value);
        if (promptTokens.length < model.contextSize) {
          elements.promptInput.value = model.topContexts[0].key;
        }
      }

      renderTrainingStats();
      renderExplorerChips();
      renderExplorer();
      resetGeneration();
    });
  });

  elements.trainBtn.addEventListener("click", trainModels);

  elements.explorerForm.addEventListener("submit", (event) => {
    event.preventDefault();
    renderExplorer();
  });

  elements.generatorForm.addEventListener("submit", (event) => {
    event.preventDefault();
    handleGenerate();
  });

  elements.regenerateBtn.addEventListener("click", handleGenerate);
  elements.resetGenBtn.addEventListener("click", resetGeneration);

  elements.compareForm.addEventListener("submit", (event) => {
    event.preventDefault();
    renderCompare();
  });

  // Enforce clean bounds display for generation length.
  elements.genLengthInput.setAttribute("min", String(MIN_GENERATION_LENGTH));
  elements.genLengthInput.setAttribute("max", String(MAX_GENERATION_LENGTH));
}

function init() {
  initTheme();
  initNavigation();
  populatePresetOptions();
  updateContextDiagram();
  wireEvents();
  loadCorpusPreset(DEFAULT_CORPUS_ID);
}

init();
