const API_BASE = (
  window.INAT_API_BASE ||
  document.querySelector('meta[name="inat-api-base"]')?.content ||
  ""
).replace(/\/+$/, "");

function apiUrl(path) {
  if (!path) return path;
  if (/^https?:\/\//i.test(path)) return path;
  return `${API_BASE}${path}`;
}

const CLASS_LABELS = {
  Flowering: "Flowering",
  Fruiting: "Fruiting",
  Flower_Budding: "Flower budding"
};

const MONTH_NAMES = [
  "Jan", "Feb", "Mar", "Apr", "May", "Jun",
  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
];

const state = {
  models: [],
  activeModelName: "",
  activeModelVersion: null,
  loadedModelKey: null,
  modelLoadPromise: null,
  batchResults: [],
  activeTab: "single",
  returnTab: null,
  singleController: null,
  batchController: null,
  fullResCache: new Map()
};

// Elements
const modelSelect = document.querySelector("#model-select");
const versionSelect = document.querySelector("#version-select");
const modelDescription = document.querySelector("#model-description");
const modelStatusBanner = document.querySelector("#model-status-banner");
const modelLoadSpinner = document.querySelector("#model-load-spinner");
const modelStatusDot = document.querySelector("#model-status-dot");
const modelStatusText = document.querySelector("#model-status-text");
const tabButtons = document.querySelectorAll(".tab-btn");
const tabPanels = {
  single: document.querySelector("#tab-single"),
  batch: document.querySelector("#tab-batch"),
  history: document.querySelector("#tab-history"),
  settings: document.querySelector("#tab-settings")
};

// Single view elements
const form = document.querySelector("#prediction-form");
const submitButton = document.querySelector("#submit-button");
const singleHaltButton = document.querySelector("#single-halt");
const singleSpinner = document.querySelector("#single-spinner");
const statusElement = document.querySelector("#status");
const errorElement = document.querySelector("#error");
const resultsElement = document.querySelector("#results");
const backButton = document.querySelector("#back-button");
const metadataSection = document.querySelector("#metadata-section");
const histogramSection = document.querySelector("#histogram-section");

// Batch view elements
const batchForm = document.querySelector("#batch-form");
const batchUrlsInput = document.querySelector("#batch-urls");
const batchFileInput = document.querySelector("#batch-file");
const batchSubmitButton = document.querySelector("#batch-submit");
const batchHaltButton = document.querySelector("#batch-halt");
const batchSpinner = document.querySelector("#batch-spinner");
const batchProgressWrap = document.querySelector("#batch-progress-wrap");
const batchProgressText = document.querySelector("#batch-progress-text");
const batchProgressCounts = document.querySelector("#batch-progress-counts");
const batchProgressFill = document.querySelector("#batch-progress-fill");
const batchErrorElement = document.querySelector("#batch-error");
const batchResultsPanel = document.querySelector("#batch-results-panel");
const batchMetrics = document.querySelector("#batch-metrics");
const batchTableBody = document.querySelector("#batch-table-body");
const exportCsvButton = document.querySelector("#export-csv");
const exportJsonButton = document.querySelector("#export-json");

// History view elements
const historyRefreshButton = document.querySelector("#history-refresh");
const historyFilterClearButton = document.querySelector("#history-filter-clear");
const historyFilterModel = document.querySelector("#history-filter-model");
const historyFilterTime = document.querySelector("#history-filter-time");
const historyFilterTaxon = document.querySelector("#history-filter-taxon");
const historyFilterLabelInputs = document.querySelectorAll(
  'input[name="history-label"]'
);
const historyStatus = document.querySelector("#history-status");
const historyTableBody = document.querySelector("#history-table-body");

// Modal elements
const photoModal = document.querySelector("#photo-modal");
const modalTitle = document.querySelector("#modal-title");
const modalImage = document.querySelector("#modal-image");
const modalAttention = document.querySelector("#modal-attention");
const modalClose = document.querySelector("#modal-close");

// Tab management
function switchTab(tabName) {
  state.activeTab = tabName;
  for (const btn of tabButtons) {
    const isActive = btn.dataset.tab === tabName;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  }
  for (const [name, panel] of Object.entries(tabPanels)) {
    panel.classList.toggle("hidden", name !== tabName);
  }
  if (tabName === "history") {
    loadHistory();
  }
}

for (const btn of tabButtons) {
  btn.addEventListener("click", () => {
    state.returnTab = null;
    updateBackButton();
    switchTab(btn.dataset.tab);
  });
}

function updateBackButton() {
  if (state.returnTab === "batch") {
    backButton.textContent = "← Back to Batch";
    backButton.classList.remove("hidden");
  } else if (state.returnTab === "history") {
    backButton.textContent = "← Back to History";
    backButton.classList.remove("hidden");
  } else {
    backButton.classList.add("hidden");
  }
}

backButton.addEventListener("click", () => {
  const target = state.returnTab || "batch";
  state.returnTab = null;
  updateBackButton();
  switchTab(target);
});

// Model selector
function getSelectedModel() {
  const modelName = modelSelect.value || state.activeModelName || null;
  const rawVersion = versionSelect.value;
  const modelVersion = rawVersion ? Number(rawVersion) : null;
  return { model_name: modelName, model_version: modelVersion };
}

function getModelDisplayInfo(modelName) {
  const found = state.models.find((m) => m.name === modelName);
  const hfRepoId = found?.hf_repo_id || null;
  const hfUrl =
    found?.hf_url || (hfRepoId ? `https://huggingface.co/${hfRepoId}` : null);
  const displayName = hfRepoId
    ? hfRepoId.split("/").pop()
    : modelName || "model";
  return { found, hfRepoId, hfUrl, displayName };
}

function populateVersionSelect(modelName, preferredVersion = null) {
  versionSelect.replaceChildren();
  const { found, hfUrl, displayName } = getModelDisplayInfo(modelName);
  if (modelDescription) {
    if (found && (found.description || hfUrl)) {
      modelDescription.replaceChildren();
      if (found.description) {
        modelDescription.append(document.createTextNode(found.description));
      }
      if (hfUrl) {
        if (found.description) {
          modelDescription.append(document.createTextNode(" · "));
        }
        const link = document.createElement("a");
        link.href = hfUrl;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = `${displayName} on Hugging Face ↗`;
        modelDescription.append(link);
      }
      modelDescription.classList.remove("hidden");
    } else {
      modelDescription.textContent = "";
      modelDescription.classList.add("hidden");
    }
  }
  if (!found || found.versions.length === 0) {
    const opt = document.createElement("option");
    opt.value = preferredVersion ? String(preferredVersion) : "";
    opt.textContent = preferredVersion ? `v${preferredVersion}` : "Latest";
    versionSelect.append(opt);
    return;
  }
  for (const v of found.versions) {
    const opt = document.createElement("option");
    opt.value = String(v.version);
    const aliasText = v.aliases && v.aliases.length > 0 ? ` (${v.aliases.join(", ")})` : "";
    opt.textContent = `v${v.version}${aliasText}`;
    if (preferredVersion !== null && v.version === preferredVersion) {
      opt.selected = true;
    }
    versionSelect.append(opt);
  }
}

function modelKey(modelName, modelVersion) {
  return `${modelName || ""}:${modelVersion ?? ""}`;
}

function setModelStatus(kind, text, linkHref = null, linkLabel = null) {
  if (!modelStatusBanner) return;
  modelStatusBanner.classList.remove("is-loading", "is-ready", "is-error");
  modelStatusBanner.classList.add(`is-${kind}`);
  modelLoadSpinner.classList.toggle("hidden", kind !== "loading");
  modelStatusDot.classList.toggle("hidden", kind === "loading");
  modelStatusText.replaceChildren();
  if (linkHref && linkLabel) {
    modelStatusText.append(document.createTextNode(text));
    const link = document.createElement("a");
    link.className = "model-status-link";
    link.href = linkHref;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = `${linkLabel} ↗`;
    modelStatusText.append(link);
  } else {
    modelStatusText.textContent = text;
  }
}

async function ensureModelLoaded(modelName, modelVersion) {
  const key = modelKey(modelName, modelVersion);
  if (state.loadedModelKey === key && !state.modelLoadPromise) {
    return;
  }
  const { displayName, hfUrl } = getModelDisplayInfo(modelName);
  const label = modelName
    ? `${displayName}${modelVersion ? ` (v${modelVersion})` : ""}`
    : "model";
  setModelStatus("loading", `Loading ${label}…`);

  const loadTask = (async () => {
    try {
      const res = await fetch(apiUrl("/api/models/load"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_name: modelName || null,
          model_version: modelVersion ?? null
        })
      });
      if (res.status === 404) {
        // Older backend without /api/models/load: degrade gracefully
        state.loadedModelKey = key;
        setModelStatus("ready", "Ready: ", hfUrl, label);
        return;
      }
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Failed to load model.");
      }
      const data = await res.json();
      const resolvedInfo = getModelDisplayInfo(data.model_name);
      const resolvedLabel = `${resolvedInfo.displayName}${data.model_version ? ` (v${data.model_version})` : ""}`;
      state.loadedModelKey = modelKey(data.model_name, data.model_version);
      if (resolvedInfo.hfUrl) {
        setModelStatus("ready", "Ready: ", resolvedInfo.hfUrl, resolvedLabel);
      } else {
        setModelStatus("ready", `Ready: ${resolvedLabel}`);
      }
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Could not load model.";
      setModelStatus("error", msg);
      throw error;
    }
  })();

  state.modelLoadPromise = loadTask;
  try {
    await loadTask;
  } finally {
    if (state.modelLoadPromise === loadTask) {
      state.modelLoadPromise = null;
    }
  }
}

async function loadModels() {
  setModelStatus("loading", "Waking backend and loading model…");
  try {
    const res = await fetch(apiUrl("/api/models"));
    if (!res.ok) {
      setModelStatus("error", "Backend unavailable");
      return;
    }
    const data = await res.json();
    state.activeModelName = data.active_model_name;
    state.activeModelVersion = data.active_model_version;
    state.models = data.models || [];

    modelSelect.replaceChildren();
    const names = state.models.map((m) => m.name);
    if (state.activeModelName && !names.includes(state.activeModelName)) {
      state.models.unshift({
        name: state.activeModelName,
        versions: state.activeModelVersion
          ? [{ version: state.activeModelVersion, aliases: [] }]
          : []
      });
    }

    for (const model of state.models) {
      const opt = document.createElement("option");
      opt.value = model.name;
      opt.textContent = model.hf_repo_id
        ? model.hf_repo_id.split("/").pop()
        : model.name;
      if (model.name === state.activeModelName) {
        opt.selected = true;
      }
      modelSelect.append(opt);
    }
    populateVersionSelect(modelSelect.value, state.activeModelVersion);
    const selected = getSelectedModel();
    await ensureModelLoaded(selected.model_name, selected.model_version);
  } catch {
    setModelStatus("error", "Could not connect to backend");
  }
}

modelSelect.addEventListener("change", () => {
  populateVersionSelect(modelSelect.value, null);
  const selected = getSelectedModel();
  ensureModelLoaded(selected.model_name, selected.model_version).catch(() => {});
});

versionSelect.addEventListener("change", () => {
  const selected = getSelectedModel();
  ensureModelLoaded(selected.model_name, selected.model_version).catch(() => {});
});

// Metrics pill helper
function createMetricPill(label, value) {
  const pill = document.createElement("span");
  pill.className = "metric-pill";
  const lbl = document.createElement("span");
  lbl.textContent = `${label}:`;
  const val = document.createElement("strong");
  val.textContent = value;
  pill.append(lbl, val);
  return pill;
}

// Photo Lightbox Modal
let isModalZooming = false;
let modalZoomRect = null;

function resetModalZoom() {
  isModalZooming = false;
  modalZoomRect = null;
  modalImage.classList.remove("is-zoomed");
  modalImage.style.transformOrigin = "50% 50%";
  modalImage.style.transform = "scale(1)";
}

function updateModalZoomOrigin(clientX, clientY) {
  if (!modalZoomRect || !modalZoomRect.width || !modalZoomRect.height) return;
  const xPct = Math.max(
    0,
    Math.min(100, ((clientX - modalZoomRect.left) / modalZoomRect.width) * 100)
  );
  const yPct = Math.max(
    0,
    Math.min(100, ((clientY - modalZoomRect.top) / modalZoomRect.height) * 100)
  );
  modalImage.style.transformOrigin = `${xPct.toFixed(1)}% ${yPct.toFixed(1)}%`;
}

modalImage.addEventListener("pointerdown", (event) => {
  if (event.pointerType === "mouse" && event.button !== 0) return;
  event.preventDefault();
  modalZoomRect = modalImage.getBoundingClientRect();
  if (!modalZoomRect.width || !modalZoomRect.height) return;
  isModalZooming = true;
  modalImage.setPointerCapture?.(event.pointerId);
  updateModalZoomOrigin(event.clientX, event.clientY);
  modalImage.style.transform = "scale(2.5)";
  modalImage.classList.add("is-zoomed");
});

modalImage.addEventListener("pointermove", (event) => {
  if (!isModalZooming) return;
  updateModalZoomOrigin(event.clientX, event.clientY);
});

modalImage.addEventListener("pointerup", resetModalZoom);
modalImage.addEventListener("pointercancel", resetModalZoom);
modalImage.addEventListener("lostpointercapture", resetModalZoom);

function prefetchFullResPhoto(photo) {
  const cached = state.fullResCache.get(photo.photo_id);
  if (cached) return cached.promise;

  const fullResUrl = apiUrl(`/api/photos/${photo.photo_id}/original`);
  const entry = {
    url: apiUrl(photo.image_url),
    width: null,
    height: null,
    promise: null
  };
  entry.promise = new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      entry.url = fullResUrl;
      entry.width = img.naturalWidth;
      entry.height = img.naturalHeight;
      resolve(entry);
    };
    img.onerror = () => {
      resolve(entry);
    };
    img.src = fullResUrl;
  });
  state.fullResCache.set(photo.photo_id, entry);
  return entry.promise;
}

async function openPhotoModal(photo, index) {
  const baseTitle = `Photo ${index + 1} (#${photo.photo_id})`;
  const resolved = await prefetchFullResPhoto(photo);
  modalTitle.textContent = baseTitle;
  modalImage.src = resolved.url;
  resetModalZoom();

  modalAttention.replaceChildren();
  for (const [name, weight] of Object.entries(photo.attention)) {
    const item = document.createElement("div");
    item.className = "attention-row";
    const title = document.createElement("div");
    title.className = "score-line";
    const labelSpan = document.createElement("span");
    labelSpan.textContent = CLASS_LABELS[name] ?? name;
    const pctSpan = document.createElement("strong");
    pctSpan.textContent = `${(weight * 100).toFixed(1)}%`;
    title.append(labelSpan, pctSpan);
    const meter = document.createElement("div");
    meter.className = "attention-meter";
    const fill = document.createElement("div");
    fill.className = "attention-fill";
    fill.style.width = `${Math.max(0, Math.min(100, weight * 100))}%`;
    meter.append(fill);
    item.append(title, meter);
    modalAttention.append(item);
  }
  photoModal.classList.remove("hidden");
}

function closePhotoModal() {
  resetModalZoom();
  photoModal.classList.add("hidden");
  modalImage.src = "";
}

modalClose.addEventListener("click", closePhotoModal);
photoModal.addEventListener("click", (event) => {
  if (event.target === photoModal) closePhotoModal();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !photoModal.classList.contains("hidden")) {
    closePhotoModal();
  }
});

// Observation Metadata & Phenology Histogram
function renderHistogramSvg(histogram, observedMonth) {
  const container = document.querySelector("#histogram-container");
  if (!histogram) {
    const msg = document.createElement("p");
    msg.className = "hint";
    msg.textContent = "Phenology histogram unavailable for this observation.";
    container.replaceChildren(msg);
    return;
  }

  const width = 840;
  const height = 116;
  const padLeft = 38;
  const padRight = 10;
  const padTop = 16;
  const padBottom = 22;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const maxVal = Math.max(
    1,
    ...histogram.flowering,
    ...histogram.fruiting,
    ...histogram.flower_budding
  );

  const svgNS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

  const monthWidth = plotW / 12;
  const barWidth = Math.min(9, Math.max(3, (monthWidth - 22) / 3));
  const groupWidth = barWidth * 3;

  // Highlight observed month band
  if (observedMonth && observedMonth >= 1 && observedMonth <= 12) {
    const mx = padLeft + (observedMonth - 1) * monthWidth;
    const highlight = document.createElementNS(svgNS, "rect");
    highlight.setAttribute("x", String(mx + 2));
    highlight.setAttribute("y", String(padTop - 3));
    highlight.setAttribute("width", String(monthWidth - 4));
    highlight.setAttribute("height", String(plotH + 5));
    highlight.setAttribute("rx", "4");
    highlight.setAttribute("fill", "var(--accent-soft)");
    highlight.setAttribute("stroke", "var(--accent)");
    highlight.setAttribute("stroke-width", "1");
    svg.append(highlight);

    const markerText = document.createElementNS(svgNS, "text");
    markerText.setAttribute("x", String(mx + monthWidth / 2));
    markerText.setAttribute("y", "10");
    markerText.setAttribute("text-anchor", "middle");
    markerText.setAttribute("font-size", "9");
    markerText.setAttribute("font-weight", "700");
    markerText.setAttribute("fill", "var(--accent-text)");
    markerText.textContent = "Taken";
    svg.append(markerText);
  }

  // Baseline & max label
  const baseline = document.createElementNS(svgNS, "line");
  baseline.setAttribute("x1", String(padLeft));
  baseline.setAttribute("x2", String(width - padRight));
  baseline.setAttribute("y1", String(padTop + plotH));
  baseline.setAttribute("y2", String(padTop + plotH));
  baseline.setAttribute("stroke", "var(--border-strong)");
  svg.append(baseline);

  const maxLabel = document.createElementNS(svgNS, "text");
  maxLabel.setAttribute("x", String(padLeft - 5));
  maxLabel.setAttribute("y", String(padTop + 8));
  maxLabel.setAttribute("text-anchor", "end");
  maxLabel.setAttribute("font-size", "10");
  maxLabel.setAttribute("fill", "var(--text-muted)");
  maxLabel.textContent = String(maxVal);
  svg.append(maxLabel);

  const series = [
    { values: histogram.flowering, color: "#2e9e5b" },
    { values: histogram.fruiting, color: "#d9822b" },
    { values: histogram.flower_budding, color: "#9b59b6" }
  ];

  for (let m = 0; m < 12; m++) {
    const groupX = padLeft + m * monthWidth + (monthWidth - groupWidth) / 2;
    series.forEach((s, sIdx) => {
      const val = s.values[m] || 0;
      const barH = (val / maxVal) * plotH;
      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("x", String(groupX + sIdx * barWidth));
      rect.setAttribute("y", String(padTop + plotH - barH));
      rect.setAttribute("width", String(Math.max(2, barWidth - 1.5)));
      rect.setAttribute("height", String(barH));
      rect.setAttribute("rx", "1.5");
      rect.setAttribute("fill", s.color);
      svg.append(rect);
    });

    const label = document.createElementNS(svgNS, "text");
    label.setAttribute("x", String(padLeft + m * monthWidth + monthWidth / 2));
    label.setAttribute("y", String(height - 6));
    label.setAttribute("text-anchor", "middle");
    label.setAttribute("font-size", "10.5");
    label.setAttribute("fill", "var(--text-muted)");
    label.textContent = MONTH_NAMES[m];
    svg.append(label);
  }

  container.replaceChildren(svg);
}

async function loadObservationMetadata(observationId) {
  metadataSection.classList.remove("hidden");
  histogramSection?.classList.remove("hidden");
  document.querySelector("#meta-species").textContent = "Loading species info…";
  document.querySelector("#meta-common").textContent = "";
  document.querySelector("#meta-observer").textContent = "—";
  document.querySelector("#meta-date").textContent = "—";
  document.querySelector("#meta-place").textContent = "—";
  document.querySelector("#histogram-container").replaceChildren();

  try {
    const res = await fetch(apiUrl(`/api/observations/${observationId}/metadata`));
    if (!res.ok) throw new Error("Metadata unavailable");
    const meta = await res.json();
    document.querySelector("#meta-species").textContent =
      meta.species_name || "Unknown species";
    document.querySelector("#meta-common").textContent = meta.common_name || "";
    document.querySelector("#meta-observer").textContent =
      meta.observer || "Unknown";
    document.querySelector("#meta-date").textContent = meta.observed_on || "Unknown";
    document.querySelector("#meta-place").textContent = meta.place_guess || "Unknown";
    renderHistogramSvg(meta.histogram, meta.observed_month);
  } catch {
    document.querySelector("#meta-species").textContent = "Metadata unavailable";
    renderHistogramSvg(null, null);
  }
}

// Shared rendering for one observation
function createLabelCard(label) {
  const card = document.createElement("article");
  card.className = "label-card";

  const title = document.createElement("h3");
  const titleText = document.createElement("span");
  titleText.textContent = CLASS_LABELS[label.name] ?? label.name;
  const badge = document.createElement("span");
  badge.className = `badge ${label.predicted ? "badge-present" : "badge-absent"}`;
  badge.textContent = label.predicted ? "Predicted" : "Not predicted";
  title.append(titleText, badge);

  const scoreLine = document.createElement("div");
  scoreLine.className = "score-line";
  const scoreTitle = document.createElement("span");
  scoreTitle.textContent = "Model score";
  const scoreValue = document.createElement("strong");
  scoreValue.textContent = `${(label.score * 100).toFixed(1)}%`;
  scoreLine.append(scoreTitle, scoreValue);

  const meter = document.createElement("div");
  meter.className = "meter";
  meter.setAttribute("role", "img");
  meter.setAttribute("aria-label", `Model score ${(label.score * 100).toFixed(1)} percent`);
  const fill = document.createElement("div");
  fill.className = "meter-fill";
  fill.style.width = `${Math.max(0, Math.min(100, label.score * 100))}%`;
  meter.append(fill);

  const threshold = document.createElement("div");
  threshold.className = "threshold-line";
  threshold.style.marginLeft = `${Math.max(0, Math.min(100, label.threshold * 100))}%`;

  const thresholdText = document.createElement("p");
  thresholdText.className = "hint";
  thresholdText.textContent = `Decision threshold: ${(label.threshold * 100).toFixed(1)}%`;

  card.append(title, scoreLine, meter, threshold, thresholdText);
  return card;
}

function createPhotoCard(photo, index) {
  prefetchFullResPhoto(photo);
  const card = document.createElement("article");
  card.className = "photo-card";

  const thumbWrap = document.createElement("div");
  thumbWrap.className = "photo-thumb-wrap";
  const image = document.createElement("img");
  image.src = apiUrl(photo.image_url);
  image.alt = `Observation photo ${index + 1}`;
  image.loading = "lazy";
  image.addEventListener("click", () => openPhotoModal(photo, index));

  const enhanceBtn = document.createElement("button");
  enhanceBtn.type = "button";
  enhanceBtn.className = "enhance-btn";
  enhanceBtn.textContent = "Enhance";
  enhanceBtn.addEventListener("click", () => openPhotoModal(photo, index));

  thumbWrap.append(image, enhanceBtn);
  card.append(thumbWrap);

  const attention = document.createElement("div");
  attention.className = "attention";
  for (const [name, weight] of Object.entries(photo.attention)) {
    const row = document.createElement("div");
    row.className = "attention-row";
    const title = document.createElement("div");
    title.className = "score-line";
    const labelSpan = document.createElement("span");
    labelSpan.textContent = CLASS_LABELS[name] ?? name;
    const pctSpan = document.createElement("strong");
    pctSpan.textContent = `${(weight * 100).toFixed(1)}%`;
    title.append(labelSpan, pctSpan);

    const meter = document.createElement("div");
    meter.className = "attention-meter";
    const fill = document.createElement("div");
    fill.className = "attention-fill";
    fill.style.width = `${Math.max(0, Math.min(100, weight * 100))}%`;
    meter.append(fill);
    row.append(title, meter);
    attention.append(row);
  }
  card.append(attention);
  return card;
}

function selectPrimaryPhoto(data) {
  if (!data.photos || data.photos.length === 0) return null;
  const predictedNames = (data.labels || [])
    .filter((l) => l.predicted)
    .map((l) => l.name);
  const targetNames =
    predictedNames.length > 0
      ? predictedNames
      : (data.labels || []).map((l) => l.name);

  let bestIndex = 0;
  let bestWeight = -1;
  let bestLabel = null;
  data.photos.forEach((photo, idx) => {
    const attention = photo.attention || {};
    for (const name of targetNames) {
      const weight = Number(attention[name] ?? -1);
      if (weight > bestWeight) {
        bestWeight = weight;
        bestIndex = idx;
        bestLabel = name;
      }
    }
  });
  return {
    photo: data.photos[bestIndex],
    index: bestIndex,
    topLabel: bestLabel,
    topWeight: bestWeight
  };
}

function renderFeaturedPhoto(data) {
  const container = document.querySelector("#featured-photo");
  if (!container) return;
  const primary = selectPrimaryPhoto(data);
  if (!primary) {
    container.replaceChildren();
    container.classList.add("hidden");
    return;
  }

  const { photo, index, topLabel, topWeight } = primary;
  const card = document.createElement("article");
  card.className = "featured-photo-card";

  const header = document.createElement("div");
  header.className = "featured-photo-header";
  const heading = document.createElement("h3");
  heading.textContent =
    data.photos.length > 1 ? "Key deciding photo" : "Observation photo";
  header.append(heading);
  if (data.photos.length > 1 && topLabel && topWeight >= 0) {
    const badge = document.createElement("span");
    badge.className = "badge badge-present";
    const labelText = CLASS_LABELS[topLabel] ?? topLabel;
    badge.textContent = `Photo ${index + 1} · ${(topWeight * 100).toFixed(0)}% ${labelText} attention`;
    header.append(badge);
  }
  card.append(header);

  const thumbWrap = document.createElement("div");
  thumbWrap.className = "photo-thumb-wrap";
  const image = document.createElement("img");
  image.src = apiUrl(photo.image_url);
  image.alt = `Key observation photo ${index + 1}`;
  image.addEventListener("click", () => openPhotoModal(photo, index));

  const enhanceBtn = document.createElement("button");
  enhanceBtn.type = "button";
  enhanceBtn.className = "enhance-btn";
  enhanceBtn.textContent = "Enhance";
  enhanceBtn.addEventListener("click", () => openPhotoModal(photo, index));

  thumbWrap.append(image, enhanceBtn);
  card.append(thumbWrap);

  container.replaceChildren(card);
  container.classList.remove("hidden");
}

function renderPredictionResult(data) {
  document.querySelector("#observation-id").textContent = `#${data.observation_id}`;
  const observationLink = document.querySelector("#observation-link");
  observationLink.href = data.observation_url;

  const photoCount = data.photos ? data.photos.length : 0;

  const labels = document.querySelector("#labels");
  labels.replaceChildren(...data.labels.map(createLabelCard));

  renderFeaturedPhoto(data);

  const photos = document.querySelector("#photos");
  if (photoCount > 0) {
    photos.replaceChildren(...data.photos.map(createPhotoCard));
  } else {
    const emptyMsg = document.createElement("p");
    emptyMsg.className = "hint";
    emptyMsg.textContent = "No cached photos available for this observation.";
    photos.replaceChildren(emptyMsg);
  }

  updateBackButton();
  resultsElement.classList.remove("hidden");
  loadObservationMetadata(data.observation_id);
}

// Single prediction handler
singleHaltButton.addEventListener("click", () => {
  state.singleController?.abort();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  state.returnTab = null;
  errorElement.textContent = "";
  errorElement.classList.add("hidden");
  resultsElement.classList.add("hidden");
  submitButton.disabled = true;
  singleHaltButton.classList.remove("hidden");

  const controller = new AbortController();
  state.singleController = controller;

  const { model_name, model_version } = getSelectedModel();
  try {
    if (state.loadedModelKey !== modelKey(model_name, model_version)) {
      statusElement.textContent = "Waiting for model to finish loading…";
      await ensureModelLoaded(model_name, model_version);
    }

    statusElement.textContent = "Fetching observation photos and running inference…";
    singleSpinner.classList.remove("hidden");
    const t0 = performance.now();

    const response = await fetch(apiUrl("/api/predict"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        url: form.elements.url.value,
        model_name,
        model_version
      })
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail ?? "Prediction failed. Please try again.");
    }
    renderPredictionResult(data);
    statusElement.textContent = "Prediction complete.";
  } catch (error) {
    if (error.name === "AbortError") {
      statusElement.textContent = "Prediction halted.";
    } else {
      statusElement.textContent = "";
      errorElement.textContent = error instanceof Error ? error.message : "Prediction failed.";
      errorElement.classList.remove("hidden");
    }
  } finally {
    state.singleController = null;
    singleSpinner.classList.add("hidden");
    singleHaltButton.classList.add("hidden");
    submitButton.disabled = false;
  }
});

// Batch file upload parsing
batchFileInput.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const text = await file.text();
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  const extracted = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (file.name.toLowerCase().endsWith(".csv")) {
      const cells = line.split(",").map((c) => c.trim().replace(/^["']|["']$/g, ""));
      if (i === 0 && cells.some((c) => /^(url|observation_url|observation_id|id)$/i.test(c))) {
        continue;
      }
      const matchCell = cells.find((c) => c.includes("inaturalist") || /^\d+$/.test(c));
      if (matchCell) extracted.push(matchCell);
    } else {
      extracted.push(line);
    }
  }
  batchUrlsInput.value = extracted.join("\n");
});

function createLabelBadges(labels) {
  const wrap = document.createElement("div");
  wrap.className = "badge-list";
  for (const label of labels) {
    const badge = document.createElement("span");
    badge.className = `badge ${label.predicted ? "badge-present" : "badge-absent"}`;
    const shortName = CLASS_LABELS[label.name] ?? label.name;
    badge.textContent = `${shortName}: ${(label.score * 100).toFixed(0)}%`;
    wrap.append(badge);
  }
  return wrap;
}

function updateBatchMetrics(total, completed, succeeded, failed, totalPhotos, elapsedSec) {
  batchMetrics.replaceChildren(
    createMetricPill("Processed", `${completed} / ${total}`),
    createMetricPill("Succeeded", String(succeeded)),
    createMetricPill("Failed", String(failed)),
    createMetricPill("Total photos", String(totalPhotos)),
    createMetricPill("Elapsed", `${elapsedSec.toFixed(1)}s`)
  );
}

function appendBatchRow(item) {
  const tr = document.createElement("tr");

  const inputTd = document.createElement("td");
  if (item.status === "ok") {
    const obsWrap = document.createElement("div");
    obsWrap.className = "history-obs-cell";
    const thumbPhoto =
      selectPrimaryPhoto(item.result)?.photo ?? item.result.photos?.[0];
    if (thumbPhoto?.image_url) {
      const thumb = document.createElement("img");
      thumb.className = "history-thumb";
      thumb.src = apiUrl(thumbPhoto.image_url);
      thumb.alt = `Observation ${item.result.observation_id}`;
      thumb.loading = "lazy";
      thumb.onerror = () => thumb.remove();
      obsWrap.append(thumb);
    }
    const obsText = document.createElement("span");
    obsText.textContent = `#${item.result.observation_id}`;
    obsWrap.append(obsText);
    inputTd.append(obsWrap);
  } else {
    inputTd.textContent = item.input;
  }

  const statusTd = document.createElement("td");
  const statusBadge = document.createElement("span");
  statusBadge.className = `badge ${item.status === "ok" ? "badge-present" : "badge-error"}`;
  statusBadge.textContent = item.status === "ok" ? "OK" : "Error";
  statusTd.append(statusBadge);

  const photosTd = document.createElement("td");
  photosTd.textContent = item.status === "ok" ? String(item.result.photos.length) : "—";

  const predsTd = document.createElement("td");
  if (item.status === "ok") {
    predsTd.append(createLabelBadges(item.result.labels));
  } else {
    predsTd.textContent = item.error || "Failed";
    predsTd.className = "hint";
  }

  const actionTd = document.createElement("td");
  if (item.status === "ok") {
    const inspectBtn = document.createElement("button");
    inspectBtn.type = "button";
    inspectBtn.className = "ghost small";
    inspectBtn.textContent = "Inspect";
    inspectBtn.addEventListener("click", () => {
      state.returnTab = "batch";
      switchTab("single");
      renderPredictionResult(item.result);
      statusElement.textContent = `Showing batch result for observation #${item.result.observation_id}.`;
    });
    actionTd.append(inspectBtn);
  }

  tr.append(inputTd, statusTd, photosTd, predsTd, actionTd);
  batchTableBody.append(tr);
}

batchHaltButton.addEventListener("click", () => {
  state.batchController?.abort();
});

batchForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  batchErrorElement.classList.add("hidden");
  batchErrorElement.textContent = "";

  const rawUrls = batchUrlsInput.value
    .split(/[\r\n,]+/)
    .map((u) => u.trim())
    .filter(Boolean);

  if (rawUrls.length === 0) {
    batchErrorElement.textContent = "Enter at least one observation URL or ID.";
    batchErrorElement.classList.remove("hidden");
    return;
  }

  state.batchResults = [];
  batchTableBody.replaceChildren();
  batchResultsPanel.classList.remove("hidden");
  batchProgressWrap.classList.remove("hidden");
  batchSpinner.classList.remove("hidden");
  batchProgressFill.style.width = "0%";
  batchProgressText.textContent = "Starting batch inference…";
  batchProgressCounts.textContent = `0 / ${rawUrls.length}`;
  batchSubmitButton.disabled = true;
  batchHaltButton.classList.remove("hidden");
  exportCsvButton.disabled = true;
  exportJsonButton.disabled = true;

  const controller = new AbortController();
  state.batchController = controller;

  const { model_name, model_version } = getSelectedModel();
  let completed = 0;
  let succeeded = 0;
  let failed = 0;
  let totalPhotos = 0;
  updateBatchMetrics(rawUrls.length, 0, 0, 0, 0, 0);

  try {
    if (state.loadedModelKey !== modelKey(model_name, model_version)) {
      batchProgressText.textContent = "Waiting for model to finish loading…";
      await ensureModelLoaded(model_name, model_version);
    }

    batchProgressText.textContent = "Running batch inference…";
    const t0 = performance.now();

    const response = await fetch(apiUrl("/api/predict/batch"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({ urls: rawUrls, model_name, model_version })
    });

    if (!response.ok) {
      const errData = await response.json();
      throw new Error(errData.detail ?? "Batch prediction failed.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";

      for (const line of lines) {
        if (!line.trim()) continue;
        const msg = JSON.parse(line);
        if (msg.type === "item") {
          completed += 1;
          if (msg.status === "ok") {
            succeeded += 1;
            totalPhotos += msg.result.photos?.length || 0;
          } else {
            failed += 1;
          }
          state.batchResults.push(msg);
          appendBatchRow(msg);
          const pct = Math.round((completed / rawUrls.length) * 100);
          batchProgressFill.style.width = `${pct}%`;
          batchProgressText.textContent = "Processing observations…";
          batchProgressCounts.textContent =
            `${completed} / ${rawUrls.length} (${succeeded} ok, ${failed} failed)`;
          updateBatchMetrics(
            rawUrls.length,
            completed,
            succeeded,
            failed,
            totalPhotos,
            (performance.now() - t0) / 1000
          );
        } else if (msg.type === "done") {
          batchProgressText.textContent = "Batch complete.";
        }
      }
    }
  } catch (error) {
    if (error.name === "AbortError") {
      batchProgressText.textContent = "Batch halted by user.";
    } else {
      batchErrorElement.textContent = error instanceof Error ? error.message : "Batch failed.";
      batchErrorElement.classList.remove("hidden");
    }
  } finally {
    state.batchController = null;
    batchSpinner.classList.add("hidden");
    batchHaltButton.classList.add("hidden");
    batchSubmitButton.disabled = false;
    exportCsvButton.disabled = state.batchResults.length === 0;
    exportJsonButton.disabled = state.batchResults.length === 0;
  }
});

// Exports
function downloadFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

exportJsonButton.addEventListener("click", () => {
  downloadFile(
    "phenology_batch_results.json",
    JSON.stringify(state.batchResults, null, 2),
    "application/json"
  );
});

exportCsvButton.addEventListener("click", () => {
  const headers = [
    "input",
    "status",
    "observation_id",
    "photo_count",
    "model_name",
    "model_version",
    "Flowering_score",
    "Flowering_pred",
    "Fruiting_score",
    "Fruiting_pred",
    "Flower_Budding_score",
    "Flower_Budding_pred",
    "error"
  ];
  const rows = [headers.join(",")];
  for (const item of state.batchResults) {
    if (item.status === "ok") {
      const r = item.result;
      const byName = Object.fromEntries(r.labels.map((l) => [l.name, l]));
      const cols = [
        JSON.stringify(item.input),
        "ok",
        r.observation_id,
        r.photos.length,
        JSON.stringify(r.model_name),
        r.model_version,
        byName.Flowering?.score?.toFixed(4) ?? "",
        byName.Flowering?.predicted ?? "",
        byName.Fruiting?.score?.toFixed(4) ?? "",
        byName.Fruiting?.predicted ?? "",
        byName.Flower_Budding?.score?.toFixed(4) ?? "",
        byName.Flower_Budding?.predicted ?? "",
        ""
      ];
      rows.push(cols.join(","));
    } else {
      const cols = [
        JSON.stringify(item.input),
        "error",
        "", "", "", "", "", "", "", "", "", "",
        JSON.stringify(item.error ?? "Failed")
      ];
      rows.push(cols.join(","));
    }
  }
  downloadFile("phenology_batch_results.csv", rows.join("\n"), "text/csv");
});

// History
function getHistoryFilterParams() {
  const params = new URLSearchParams({ limit: "50" });
  const modelName = historyFilterModel?.value.trim() || "";
  const timeRange = historyFilterTime?.value || "";
  const taxonRaw = historyFilterTaxon?.value.trim() || "";
  const selectedLabels = Array.from(historyFilterLabelInputs)
    .filter((input) => input.checked)
    .map((input) => input.value);

  if (modelName) {
    params.set("model_name", modelName);
  }
  if (taxonRaw && /^\d+$/.test(taxonRaw)) {
    params.set("taxon_id", taxonRaw);
  }
  if (timeRange) {
    const hoursMap = { "24h": 24, "7d": 24 * 7, "30d": 24 * 30 };
    const hours = hoursMap[timeRange];
    if (hours) {
      const cutoff = new Date(Date.now() - hours * 60 * 60 * 1000);
      params.set("since", cutoff.toISOString().slice(0, 19).replace("T", " "));
    }
  }
  for (const lbl of selectedLabels) {
    params.append("label", lbl);
  }

  const hasFilters = Boolean(
    modelName || timeRange || taxonRaw || selectedLabels.length > 0
  );
  if (historyFilterClearButton) {
    historyFilterClearButton.classList.toggle("hidden", !hasFilters);
  }
  return { params, hasFilters };
}

function updateHistoryModelOptions(availableModels) {
  if (!historyFilterModel || !Array.isArray(availableModels)) return;
  const currentValue = historyFilterModel.value;
  const allOption = document.createElement("option");
  allOption.value = "";
  allOption.textContent = "All models";
  const options = [allOption];
  for (const name of availableModels) {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    if (name === currentValue) {
      opt.selected = true;
    }
    options.push(opt);
  }
  historyFilterModel.replaceChildren(...options);
}

async function loadHistory() {
  historyStatus.textContent = "Loading recent predictions…";
  const { params, hasFilters } = getHistoryFilterParams();
  try {
    const res = await fetch(apiUrl(`/api/history?${params.toString()}`));
    if (!res.ok) throw new Error("Failed to load history.");
    const data = await res.json();
    updateHistoryModelOptions(data.available_models);
    historyTableBody.replaceChildren();
    if (!data.entries || data.entries.length === 0) {
      historyStatus.textContent = hasFilters
        ? "No predictions match the active filters."
        : "No predictions recorded yet.";
      return;
    }
    historyStatus.textContent = hasFilters
      ? `Showing ${data.entries.length} filtered predictions.`
      : `Showing ${data.entries.length} recent predictions.`;

    for (const entry of data.entries) {
      const tr = document.createElement("tr");

      const obsTd = document.createElement("td");
      const obsWrap = document.createElement("div");
      obsWrap.className = "history-obs-cell";
      if (entry.thumbnail_url) {
        const thumb = document.createElement("img");
        thumb.className = "history-thumb";
        thumb.src = apiUrl(entry.thumbnail_url);
        thumb.alt = `Observation ${entry.observation_id}`;
        thumb.loading = "lazy";
        thumb.onerror = () => thumb.remove();
        obsWrap.append(thumb);
      }
      const obsMeta = document.createElement("div");
      obsMeta.className = "history-obs-meta";
      const obsText = document.createElement("span");
      obsText.textContent = `#${entry.observation_id}`;
      obsMeta.append(obsText);
      if (entry.taxon_id !== null && entry.taxon_id !== undefined) {
        const taxonText = document.createElement("span");
        taxonText.className = "history-taxon-id";
        taxonText.textContent = `Taxon ${entry.taxon_id}`;
        obsMeta.append(taxonText);
      }
      obsWrap.append(obsMeta);
      obsTd.append(obsWrap);

      const modelTd = document.createElement("td");
      modelTd.textContent = `${entry.model_name} (v${entry.model_version ?? "?"})`;

      const labelsTd = document.createElement("td");
      labelsTd.append(createLabelBadges(entry.labels));

      const timeTd = document.createElement("td");
      timeTd.className = "hint";
      timeTd.textContent = entry.predicted_at.slice(0, 19).replace("T", " ");

      const actionTd = document.createElement("td");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ghost small";
      btn.textContent = "View";
      btn.addEventListener("click", async () => {
        const detailUrl = apiUrl(
          `/api/history/${entry.observation_id}?model_uri=${encodeURIComponent(entry.model_uri)}`
        );
        const detailRes = await fetch(detailUrl);
        if (!detailRes.ok) return;
        const detail = await detailRes.json();
        state.returnTab = "history";
        switchTab("single");
        renderPredictionResult(detail);
        statusElement.textContent = `Loaded saved prediction for observation #${entry.observation_id}.`;
      });
      actionTd.append(btn);

      tr.append(obsTd, modelTd, labelsTd, timeTd, actionTd);
      historyTableBody.append(tr);
    }
  } catch {
    historyStatus.textContent = "Could not load prediction history.";
  }
}

historyRefreshButton.addEventListener("click", loadHistory);
historyFilterModel?.addEventListener("change", loadHistory);
historyFilterTime?.addEventListener("change", loadHistory);

let taxonFilterTimer = null;
historyFilterTaxon?.addEventListener("input", () => {
  clearTimeout(taxonFilterTimer);
  taxonFilterTimer = setTimeout(loadHistory, 250);
});

for (const input of historyFilterLabelInputs) {
  input.addEventListener("change", loadHistory);
}

historyFilterClearButton?.addEventListener("click", () => {
  if (historyFilterModel) historyFilterModel.value = "";
  if (historyFilterTime) historyFilterTime.value = "";
  if (historyFilterTaxon) historyFilterTaxon.value = "";
  for (const input of historyFilterLabelInputs) {
    input.checked = false;
  }
  loadHistory();
});

// Initial load
loadModels();
