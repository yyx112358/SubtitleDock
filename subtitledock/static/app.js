"use strict";

const $ = (selector) => document.querySelector(selector);

const STAGE_LABELS = {
  queued: "排队中",
  probing: "读取媒体信息",
  extracting: "提取音频",
  transcribing: "语音识别",
  segmenting: "切分字幕",
  translating: "翻译",
  rendering: "生成字幕",
  muxing: "封装字幕",
  done: "完成",
  failed: "失败",
  canceled: "已取消",
  skipped: "已跳过",
};

const STATUS_LABELS = {
  queued: "排队中",
  running: "处理中",
  done: "完成",
  failed: "失败",
  canceled: "已取消",
  skipped: "已跳过",
};

const LANGUAGE_LABELS = {
  auto: "自动检测",
  zh: "简体中文",
  en: "English",
  ja: "日本語",
  ko: "한국어",
  es: "Español",
  fr: "Français",
  de: "Deutsch",
  ru: "Русский",
  pt: "Português",
  it: "Italiano",
};

const PREF_KEY = "subtitledock.preferences.v1";
// v2: VAD defaults to a conservative preset on the server; old saved
// "vadFilter: false" / VAD tuning overrides belonged to the old off default.
const PREF_VERSION = 2;
const PREF_VAD_ASR_KEYS = [
  "vad_threshold",
  "vad_min_silence_ms",
  "vad_speech_pad_ms",
];
const PREF_FIELDS = {
  targetLang: "#targetLang",
  sourceLang: "#sourceLang",
  outputMode: "#outputMode",
};
const STAGE_RANGES = {
  probing: [1, 2],
  extracting: [2, 12],
  transcribing: [12, 65],
  translating: [68, 88],
  rendering: [88, 92],
  muxing: [92, 100],
};

const MODEL_OPTIONS = [
  ["large-v3", "large-v3（质量优先）"],
  ["large-v3-turbo", "large-v3-turbo（速度优先）"],
  ["medium", "medium（更省显存）"],
  ["small", "small（低配/测试）"],
];

const ARTIFACT_LABELS = {
  subtitle: "下载 SRT",
  video: "下载 MP4",
  transcript: "下载 JSON",
};

const TRACK_LABELS = {
  source: "原文",
  translation: "译文",
  bilingual: "双语",
};

function trackLabel(artifact, job) {
  if (!artifact || artifact.kind !== "subtitle") return "";
  if (artifact.track) return TRACK_LABELS[artifact.track] || "";
  // Older API payloads omit `track`; recover the role from the file name so
  // the three subtitle tracks stay distinguishable.
  const name = String(artifact.name || "").toLowerCase();
  if (/\.bilingual\.srt$/.test(name)) return TRACK_LABELS.bilingual;
  if (!job) return "";
  if (job.translated === false) return TRACK_LABELS.source;
  if (/\.source\.srt$/.test(name)) return TRACK_LABELS.source;
  const target = String(job.params && job.params.target_lang ? job.params.target_lang : "").toLowerCase();
  if (target && name.endsWith(`.${target}.srt`)) return TRACK_LABELS.translation;
  return TRACK_LABELS.source;
}

function artifactDownloadLabel(artifact, job) {
  if (artifact.kind === "subtitle") {
    const label = trackLabel(artifact, job);
    return label ? `下载${label} SRT` : "下载 SRT";
  }
  return ARTIFACT_LABELS[artifact.kind] || "下载文件";
}

function artifactViewLabel(artifact, job) {
  if (artifact.kind === "subtitle") {
    const label = trackLabel(artifact, job);
    return label ? `查看${label}` : "查看字幕";
  }
  return artifact.kind === "transcript" ? "查看原文" : "查看";
}

const previewState = {
  token: 0,
  text: "",
  artifact: null,
  job: null,
};

let health = null;
let nasInfo = null;
let editJobState = null;
let nasFolderState = { path: "", parent: null };
let uploading = false;
let toastTimer = null;
let refreshingJobs = false;
let lastJobsSignature = "";
let lastJobsSnapshot = [];
let lastActiveJobKey = "";
const JOB_FILTER_STORAGE_KEY = "subtitledock.jobFilter.v1";
const JOB_STATUS_FILTERS = ["all", "running", "queued", "done", "failed", "canceled", "skipped"];
const JOB_PAGE_SIZE = 100;
let jobPageIndex = 0;
let jobTotalCount = 0;
let jobCounts = { all: 0, running: 0, queued: 0, done: 0, failed: 0, canceled: 0, skipped: 0 };
let jobFooterKey = "";
let jobSearchTimer = null;
let jobRefreshPending = false;
let jobStatusFilter = "all";
let jobSearchQuery = "";
let queuePaused = false;
let queuePausedAt = null;
let pauseBusy = false;
let bwActive = true;
let bwLastLimit = 400;
let excludeFolders = [];
let excludeBusy = false;
let excludeBrowser = { path: "", parent: null };
let skipChineseSource = false;
let skipChineseBusy = false;
let inboxLoading = false;
let inboxReloadPending = false;
let inboxGeneration = 0;
let inboxProbeAbort = null;
let nasStatusPollTimer = null;
const inboxRows = new Map();
const INBOX_PROBE_CONCURRENCY = 3;
const lyricHistory = new Map();
const LYRIC_IDLE_MS = 10000;
const progressRates = new Map();
const skipPending = new Set();
const RATE_WINDOW_MS = 120000;
const MIN_RATE_SPAN_MS = 6000;
const RATE_SMOOTH_INTERVAL_MS = 4000;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function showToast(message, kind) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.className = `toast ${kind || "error"}`;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.className = "toast hidden";
  }, kind === "success" ? 2600 : 6500);
}

let confirmResolver = null;

function closeConfirm(result) {
  const overlay = $("#confirmOverlay");
  if (!overlay || overlay.classList.contains("hidden")) return;
  overlay.classList.add("hidden");
  const resolve = confirmResolver;
  confirmResolver = null;
  if (resolve) resolve(Boolean(result));
}

function askConfirm(options) {
  const overlay = $("#confirmOverlay");
  const config = options || {};
  if (!overlay) return Promise.resolve(false);
  if (confirmResolver) closeConfirm(false);
  $("#confirmTitle").textContent = config.title || "请确认";
  $("#confirmMessage").textContent = config.message || "";
  const ok = $("#confirmOk");
  const cancel = $("#confirmCancel");
  ok.textContent = config.confirmText || "确定";
  ok.className = config.danger ? "danger" : "primary";
  cancel.textContent = config.cancelText || "取消";
  overlay.classList.remove("hidden");
  window.setTimeout(() => ok.focus(), 0);
  return new Promise((resolve) => {
    confirmResolver = resolve;
  });
}

function initConfirmDialog() {
  const overlay = $("#confirmOverlay");
  if (!overlay) return;
  $("#confirmCancel").addEventListener("click", () => closeConfirm(false));
  $("#confirmOk").addEventListener("click", () => closeConfirm(true));
  overlay.addEventListener("click", (event) => {
    if (event.target === overlay) closeConfirm(false);
  });
  document.addEventListener("keydown", (event) => {
    if (overlay.classList.contains("hidden")) return;
    if (event.key === "Escape") {
      event.preventDefault();
      closeConfirm(false);
    } else if (event.key === "Enter" && document.activeElement !== $("#confirmCancel")) {
      event.preventDefault();
      closeConfirm(true);
    }
  });
}

function formatBytes(bytes) {
  const value = Number(bytes) || 0;
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  if (value < 1024 * 1024 * 1024) return `${(value / (1024 * 1024)).toFixed(1)} MB`;
  return `${(value / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("zh-CN", { hour12: false });
}

function formatSubtitleTime(seconds, forceHours) {
  const value = Number(seconds);
  if (!Number.isFinite(value) || value < 0) return "";
  const totalSeconds = Math.floor(value);
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const secs = totalSeconds % 60;
  const mm = String(minutes).padStart(2, "0");
  const ss = String(secs).padStart(2, "0");
  if (hours > 0 || forceHours) {
    return `${hours}:${mm}:${ss}`;
  }
  return `${mm}:${ss}`;
}

function formatSubtitleRange(startSec, endSec) {
  const startValue = Number(startSec);
  const endValue = Number(endSec);
  const forceHours = startValue >= 3600 || endValue >= 3600;
  const start = formatSubtitleTime(startValue, forceHours);
  const end = formatSubtitleTime(endValue, forceHours);
  if (start && end) return `${start} → ${end}`;
  return start || end;
}

function formatDuration(milliseconds) {
  let totalSeconds = Math.max(0, Math.floor((Number(milliseconds) || 0) / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  totalSeconds -= hours * 3600;
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds - minutes * 60;
  if (hours > 0) {
    return `${hours}小时${String(minutes).padStart(2, "0")}分${String(seconds).padStart(2, "0")}秒`;
  }
  if (minutes > 0) {
    return `${minutes}分${String(seconds).padStart(2, "0")}秒`;
  }
  return `${seconds}秒`;
}

function timerElapsedMs(node, now) {
  const start = Date.parse(node.dataset.start);
  if (Number.isNaN(start)) return NaN;
  const fixedEnd = node.dataset.end ? Date.parse(node.dataset.end) : NaN;
  let end = Number.isNaN(fixedEnd) ? now : fixedEnd;
  const pauseStart = node.dataset.pauseStart ? Date.parse(node.dataset.pauseStart) : NaN;
  if (Number.isNaN(fixedEnd) && !Number.isNaN(pauseStart)) {
    // Waiting for another job's stage lock: freeze the timer instead of
    // counting paused time.
    end = Math.min(end, pauseStart);
  }
  const paused = Math.max(0, Number(node.dataset.pausedMs) || 0);
  return Math.max(0, end - start - paused);
}

function setTimerData(node, startIso, endIso, pausedMs, pauseStartIso) {
  node.dataset.start = startIso;
  if (endIso) node.dataset.end = endIso;
  else delete node.dataset.end;
  node.dataset.pausedMs = String(Math.max(0, Math.round(Number(pausedMs) || 0)));
  if (pauseStartIso) node.dataset.pauseStart = pauseStartIso;
  else delete node.dataset.pauseStart;
}

function updateTimerNode(node, now) {
  const value = timerElapsedMs(node, now);
  node.textContent = Number.isNaN(value) ? "—" : formatDuration(value);
}

function effectivePauseStart(waitStartIso) {
  const waitIso = waitStartIso || "";
  const pausedIso = queuePaused ? queuePausedAt : null;
  if (!waitIso) return pausedIso || "";
  if (!pausedIso) return waitIso;
  const waitMs = Date.parse(waitIso);
  const pausedMs = Date.parse(pausedIso);
  if (Number.isNaN(waitMs)) return pausedIso;
  if (Number.isNaN(pausedMs)) return waitIso;
  return pausedMs < waitMs ? pausedIso : waitIso;
}

function refreshTimerPauseStarts() {
  document.querySelectorAll(".timer[data-wait-start]").forEach((node) => {
    const pauseStart = effectivePauseStart(node.dataset.waitStart);
    if (pauseStart) node.dataset.pauseStart = pauseStart;
    else delete node.dataset.pauseStart;
    updateTimerNode(node, Date.now());
  });
}

function makeTimer(startIso, endIso, options = {}) {
  const span = el("span", "metric-value timer");
  if (options.role) span.dataset.role = options.role;
  const waitStart = options.waitStartIso || "";
  span.dataset.waitStart = waitStart;
  setTimerData(
    span,
    startIso,
    endIso || "",
    options.pausedMs || 0,
    effectivePauseStart(waitStart)
  );
  updateTimerNode(span, Date.now());
  return span;
}

function updateTimers() {
  const now = Date.now();
  document.querySelectorAll(".timer[data-start]").forEach((node) => {
    updateTimerNode(node, now);
  });
  for (const job of lastJobsSnapshot) {
    if (job.status !== "running") continue;
    const card = document.querySelector(`.job[data-job-id="${job.id}"]`);
    if (card) updateJobProgressDetail(card, job, now);
  }
  checkLyricAutoBottom();
}

function formatEta(seconds) {
  const value = Number(seconds);
  if (!Number.isFinite(value) || value <= 0) return "";
  if (value < 60) return `${Math.max(1, Math.round(value))} 秒`;
  if (value < 3600) return `${Math.max(1, Math.round(value / 60))} 分钟`;
  const hours = Math.floor(value / 3600);
  const minutes = Math.round((value % 3600) / 60);
  if (minutes >= 60) return `${hours + 1} 小时`;
  return minutes > 0 ? `${hours} 小时 ${minutes} 分钟` : `${hours} 小时`;
}

function stageMetric(job) {
  const progress = Number(job.progress) || 0;
  const range = STAGE_RANGES[job.stage];
  if (
    job.stage === "transcribing" &&
    Number(job.duration) > 0 &&
    job.latest_end !== null &&
    job.latest_end !== undefined
  ) {
    const total = Number(job.duration);
    return {
      kind: "audio",
      value: Math.max(0, Math.min(total, Number(job.latest_end) || 0)),
      total,
    };
  }
  if (!range) return null;
  const fraction = Math.max(0, Math.min(1, (progress - range[0]) / (range[1] - range[0])));
  return { kind: "progress", value: fraction, total: 1 };
}

function updateProgressRate(job) {
  const now = Date.now();
  const metric = stageMetric(job);
  let state = progressRates.get(job.id);
  if (
    !state ||
    state.stage !== job.stage ||
    job.status !== "running" ||
    !metric ||
    state.kind !== metric.kind
  ) {
    state = {
      stage: job.stage,
      kind: metric ? metric.kind : null,
      samples: [],
      rate: null,
      updatedAt: 0,
    };
    progressRates.set(job.id, state);
  }
  if (!metric) return state;
  const samples = state.samples;
  const last = samples[samples.length - 1];
  if (!last) {
    samples.push({ t: now, v: metric.value });
  } else if (now - last.t < 250) {
    last.v = metric.value;
  } else if (Math.abs(metric.value - last.v) > 1e-4 || now - last.t >= 1500) {
    // Record actual progress changes, plus an occasional flat sample so the
    // rate window ages out stale speed if decoding stalls.
    samples.push({ t: now, v: metric.value });
  }
  while (samples.length > 2 && samples[0].t < now - RATE_WINDOW_MS) {
    samples.shift();
  }
  if (state.rate === null && samples.length >= 2) {
    const slope = observedRate(samples, now);
    if (slope !== null) {
      state.rate = slope;
      state.updatedAt = now;
    }
  } else if (state.rate !== null && now - state.updatedAt >= RATE_SMOOTH_INTERVAL_MS) {
    state.updatedAt = now;
    const slope = observedRate(samples, now);
    if (slope !== null) {
      // Clamp each new observation against the smoothed rate before mixing so
      // a single burst of yielded segments cannot collapse the ETA, and a
      // silent decode gap cannot send it to infinity.
      const bounded = Math.max(state.rate * 0.67, Math.min(state.rate * 1.5, slope));
      state.rate = state.rate * 0.75 + bounded * 0.25;
    } else {
      // No measurable progress in the whole window: decay gently instead of
      // keeping a stale optimistic rate forever.
      state.rate *= 0.85;
    }
  }
  return state;
}

function observedRate(samples, now) {
  if (!samples || samples.length < 2) return null;
  const t0 = samples[0].t;
  const spanMs = samples[samples.length - 1].t - t0;
  if (spanMs < MIN_RATE_SPAN_MS) return null;
  // Theil-Sen median pairwise slope: robust against step-wise progress
  // (Whisper yields segments in bursts) and single outlier jumps.
  const slopes = [];
  for (let i = 0; i < samples.length; i += 1) {
    for (let j = i + 1; j < samples.length; j += 1) {
      const dt = (samples[j].t - samples[i].t) / 1000;
      if (dt <= 0) continue;
      slopes.push((samples[j].v - samples[i].v) / dt);
    }
  }
  if (!slopes.length) return null;
  slopes.sort((a, b) => a - b);
  const median = slopes[Math.floor(slopes.length / 2)];
  if (!Number.isFinite(median) || median <= 0) return null;
  return median;
}

function stageRate(state) {
  if (!state || state.rate === null) return null;
  if (!Number.isFinite(state.rate) || state.rate <= 0) return null;
  return state.rate;
}

function pruneProgressRates(jobs) {
  const keep = new Set(jobs.map((job) => job.id));
  for (const id of Array.from(progressRates.keys())) {
    if (!keep.has(id)) progressRates.delete(id);
  }
  const active = new Map(
    jobs
      .filter((job) => job.status === "queued" || job.status === "running")
      .map((job) => [job.id, job])
  );
  // A skip request on a running job is accepted immediately but the worker
  // reports "skipped" only after its current step unwinds.
  for (const id of Array.from(skipPending)) {
    if (!active.has(id)) skipPending.delete(id);
  }
}

function updateJobProgressDetail(card, job, now) {
  if (!card) return;
  const meta = card.querySelector('[data-role="progress-meta"]');
  if (!meta) return;
  meta.replaceChildren();
  if (job.status !== "running") return;
  const progress = Number(job.progress) || 0;
  const range = STAGE_RANGES[job.stage];
  const add = (text, cls) => meta.append(el("span", cls || "", text));

  if (job.waiting_for) {
    const waitLabel = STAGE_LABELS[job.waiting_for] || job.waiting_for;
    add(`等待其他任务完成「${waitLabel}」（轮到后自动继续）`, "waiting");
    return;
  }

  if (job.stage === "transcribing" && Number(job.duration) > 0 && job.latest_end !== null && job.latest_end !== undefined) {
    const total = Number(job.duration);
    const position = Math.max(0, Math.min(total, Number(job.latest_end) || 0));
    const forceHours = total >= 3600;
    add(
      `已识别音频 ${formatSubtitleTime(position, forceHours)} / ${formatSubtitleTime(total, forceHours)}（${Math.round((position / total) * 100)}%）`,
      "audio-pos"
    );
  } else if (range) {
    const fraction = Math.max(0, Math.min(1, (progress - range[0]) / (range[1] - range[0])));
    if (job.stage === "extracting") add(`提取音频进度 ${Math.round(fraction * 100)}%`);
    if (job.stage === "translating") add(`翻译进度 ${Math.round(fraction * 100)}%`);
    if (job.stage === "muxing") {
      if (job.params && job.params.output_mode === "replace") {
        if (progress >= 96.0) {
          const publishFraction = Math.max(0, Math.min(1, (progress - 96.0) / 3.5));
          add(`正在写入 NAS 暂存并校验（${Math.round(publishFraction * 100)}%）`);
        } else if (progress >= 95.0) {
          add("正在本地校验封装结果");
        } else {
          const muxFraction = Math.max(0, Math.min(1, (progress - 92.0) / 2.8));
          add(`正在本地封装字幕（${Math.round(muxFraction * 100)}%）`);
        }
      } else {
        const muxFraction = Math.max(0, Math.min(1, (progress - 92.0) / 8.0));
        add(`正在封装字幕（流复制，不重编码，${Math.round(muxFraction * 100)}%）`);
      }
    }
  }

  const metric = stageMetric(job);
  const rate = stageRate(progressRates.get(job.id));
  if (metric && rate) {
    const remaining = Math.max(0, metric.total - metric.value);
    const eta = remaining / rate;
    if (remaining > 0 && eta > 0 && eta < 86400 * 3) {
      add(`预计本阶段还需约 ${formatEta(eta)}`, "eta");
    }
    if (job.stage === "transcribing") {
      const speed = rate;
      if (speed > 0 && Number.isFinite(speed)) {
        add(`速度 ${speed >= 1 ? speed.toFixed(1) : speed.toFixed(2)}× 实时`, "speed");
      }
    }
  } else if (job.stage === "transcribing") {
    add(
      metric && metric.kind === "audio"
        ? "正在估算剩余时间…"
        : "正在加载模型 / 检测语言，首次识别需要一些时间…",
      "calm"
    );
  }

  if (job.stage === "transcribing") {
    const vadOn = job.params.vad_filter ?? (health ? health.asr_vad_filter : false);
    add(
      vadOn ? "快速模式（VAD 开 + 批量识别）" : "标准模式（完整音频顺序识别）",
      "calm"
    );
  }
}

function errorDetail(data, status) {
  if (data && data.detail) {
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) {
      return data.detail
        .map((item) => item.msg || JSON.stringify(item))
        .join("；");
    }
    return JSON.stringify(data.detail);
  }
  return `请求失败（HTTP ${status}）`;
}

async function apiFetch(url, options) {
  const response = await fetch(url, options || {});
  let data = null;
  try {
    data = await response.json();
  } catch (err) {
    data = null;
  }
  if (response.status === 423) {
    handleNasLocked();
  }
  if (!response.ok) {
    const error = new Error(errorDetail(data, response.status));
    error.status = response.status;
    error.code = data && data.code;
    error.existing = data && data.existing;
    throw error;
  }
  return data;
}

function asrInputNodes() {
  return Array.from(document.querySelectorAll("[data-asr-key]"));
}

function collectAsrOptions() {
  const result = {};
  for (const node of asrInputNodes()) {
    const key = node.dataset.asrKey;
    if (!key) continue;
    const raw = (node.value || "").trim();
    if (raw === "") continue;
    if (key === "initial_prompt") {
      result[key] = raw;
      continue;
    }
    const value = Number(raw);
    if (Number.isFinite(value)) result[key] = value;
  }
  return result;
}

function applyAsrValues(values) {
  const source = values && typeof values === "object" ? values : {};
  for (const node of asrInputNodes()) {
    const key = node.dataset.asrKey;
    const value = source[key];
    node.value = value === undefined || value === null ? "" : String(value);
  }
}

function updateAsrPlaceholders() {
  const defaults = (health && health.asr_options) || {};
  for (const node of asrInputNodes()) {
    if (node.dataset.defaultPlaceholder === undefined) {
      node.dataset.defaultPlaceholder = node.placeholder || "";
    }
    const key = node.dataset.asrKey;
    const fallback = node.dataset.defaultPlaceholder || "";
    if (key === "initial_prompt") {
      const serverDefault = defaults.initial_prompt;
      node.placeholder = serverDefault
        ? `服务端默认：${serverDefault}`
        : fallback;
      continue;
    }
    const value = defaults[key];
    node.placeholder =
      value !== undefined && value !== null ? `服务端默认 ${value}` : fallback;
  }
}

function hasAsrOverrides(asr) {
  if (!asr || typeof asr !== "object") return false;
  return Object.values(asr).some(
    (value) => value !== null && value !== undefined && value !== ""
  );
}

function collectOptions() {
  const outputMode = $("#outputMode").value;
  return {
    target_lang: $("#targetLang").value,
    source_lang: $("#sourceLang").value,
    model: $("#modelSelect").value || null,
    vad_filter: $("#vadFilter").checked,
    preview_translation: Boolean($("#previewTranslation") && $("#previewTranslation").checked),
    mux: outputMode !== "sidecar",
    output_mode: outputMode,
    glossary: $("#glossary").value.trim(),
    asr: collectAsrOptions(),
  };
}

function collectPreferences() {
  const prefs = { version: PREF_VERSION };
  for (const [key, selector] of Object.entries(PREF_FIELDS)) {
    const node = $(selector);
    if (node) prefs[key] = node.value;
  }
  const modelSelect = $("#modelSelect");
  if (modelSelect && modelSelect.value) prefs.model = modelSelect.value;
  const vadFilter = $("#vadFilter");
  if (vadFilter) prefs.vadFilter = vadFilter.checked;
  const glossary = $("#glossary");
  if (glossary) prefs.glossary = glossary.value;
  const asrPrefs = {};
  for (const node of asrInputNodes()) {
    const key = node.dataset.asrKey;
    if (key && (node.value || "").trim() !== "") asrPrefs[key] = node.value;
  }
  prefs.asr = asrPrefs;
  prefs.previewTranslation = Boolean(
    $("#previewTranslation") && $("#previewTranslation").checked
  );
  prefs.skipProcessed = Boolean($("#skipProcessed") && $("#skipProcessed").checked);
  return prefs;
}

function writeLocalPreferences(prefs) {
  try {
    localStorage.setItem(PREF_KEY, JSON.stringify(prefs));
  } catch (err) {
    /* storage may be unavailable (private mode) */
  }
}

function readLocalPreferences() {
  try {
    const prefs = JSON.parse(localStorage.getItem(PREF_KEY) || "null");
    if (prefs && typeof prefs === "object" && !Array.isArray(prefs)) return prefs;
  } catch (err) {
    /* storage may be unavailable or contain invalid JSON */
  }
  return null;
}

function normalizePreferences(prefs) {
  if (!prefs || typeof prefs !== "object" || Array.isArray(prefs)) return null;
  if (Number(prefs.version) >= PREF_VERSION) return prefs;
  const migrated = { ...prefs, version: PREF_VERSION };
  // Let the newly enabled conservative VAD default apply once; after this
  // migration the saved switch is respected again (including explicit "off").
  delete migrated.vadFilter;
  if (migrated.asr && typeof migrated.asr === "object" && !Array.isArray(migrated.asr)) {
    const asr = { ...migrated.asr };
    for (const key of PREF_VAD_ASR_KEYS) delete asr[key];
    migrated.asr = asr;
  } else if (migrated.asr !== undefined) {
    delete migrated.asr;
  }
  return migrated;
}

let prefsSyncTimer = null;
let prefsSyncPending = null;
let prefsPageHideBound = false;

function flushPreferenceSync() {
  if (prefsSyncTimer) {
    clearTimeout(prefsSyncTimer);
    prefsSyncTimer = null;
  }
  const prefs = prefsSyncPending;
  prefsSyncPending = null;
  if (!prefs) return;
  try {
    fetch("/api/preferences", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preferences: prefs }),
      credentials: "same-origin",
      keepalive: true,
    }).catch(() => {});
  } catch (err) {
    /* keep localStorage; server backup is best-effort */
  }
}

function schedulePreferenceSync(prefs, delayMs) {
  prefsSyncPending = prefs;
  if (prefsSyncTimer) clearTimeout(prefsSyncTimer);
  prefsSyncTimer = setTimeout(flushPreferenceSync, delayMs == null ? 250 : delayMs);
}

function savePreferences() {
  const prefs = collectPreferences();
  writeLocalPreferences(prefs);
  schedulePreferenceSync(prefs, 250);
}

function restorePreferences(loaded) {
  const prefs = normalizePreferences(
    loaded !== undefined ? loaded : readLocalPreferences()
  );
  if (!prefs) return;
  for (const [key, selector] of Object.entries(PREF_FIELDS)) {
    const node = $(selector);
    const value = prefs[key];
    if (!node || typeof value !== "string") continue;
    if (Array.from(node.options).some((option) => option.value === value)) {
      node.value = value;
    }
  }
  const modelSelect = $("#modelSelect");
  if (modelSelect && typeof prefs.model === "string") {
    if (Array.from(modelSelect.options).some((option) => option.value === prefs.model)) {
      modelSelect.value = prefs.model;
    }
  }
  if (prefs.asr && typeof prefs.asr === "object") applyAsrValues(prefs.asr);
  const vadFilter = $("#vadFilter");
  if (vadFilter && typeof prefs.vadFilter === "boolean") {
    vadFilter.checked = prefs.vadFilter;
  }
  const previewTranslation = $("#previewTranslation");
  if (previewTranslation && typeof prefs.previewTranslation === "boolean") {
    previewTranslation.checked = prefs.previewTranslation;
  }
  const skipProcessed = $("#skipProcessed");
  if (skipProcessed && typeof prefs.skipProcessed === "boolean") {
    skipProcessed.checked = prefs.skipProcessed;
  }
  const glossary = $("#glossary");
  if (glossary && typeof prefs.glossary === "string") {
    glossary.value = prefs.glossary;
  }
}

function updateLanguageHint() {
  const hint = $("#langHint");
  if (!hint) return;
  const source = $("#sourceLang").value;
  const target = $("#targetLang").value;
  const sourceLabel = source === "auto" ? "自动检测" : LANGUAGE_LABELS[source] || source;
  const targetLabel = LANGUAGE_LABELS[target] || target;
  if (source !== "auto" && source === target) {
    hint.textContent = `当前显式指定：${sourceLabel} → ${targetLabel}。源语言与目标语言相同，只会生成原文字幕，不调用翻译。`;
  } else if (source === "auto") {
    hint.textContent = `当前设置：自动检测源语言 → ${targetLabel}。程序会先用 VAD 找出语音再判断语种；若仍误判，请在“源语言”中显式固定。`;
  } else {
    hint.textContent = `当前显式指定：${sourceLabel} → ${targetLabel}，不做语种自动检测，可避免开头音乐/无对白导致的误判。`;
  }
}

async function initPreferences() {
  const rawLocalPrefs = readLocalPreferences();
  const localPrefs = normalizePreferences(rawLocalPrefs);
  if (localPrefs) {
    restorePreferences(localPrefs);
    if (rawLocalPrefs !== localPrefs) writeLocalPreferences(localPrefs);
  }
  const bind = (selector) => {
    const node = $(selector);
    if (!node) return;
    node.addEventListener("change", () => {
      savePreferences();
      updateLanguageHint();
    });
  };
  for (const selector of Object.values(PREF_FIELDS)) bind(selector);
  bind("#modelSelect");
  bind("#vadFilter");
  bind("#previewTranslation");
  bind("#skipProcessed");
  const glossary = $("#glossary");
  if (glossary) {
    glossary.addEventListener("change", savePreferences);
    glossary.addEventListener("input", savePreferences);
  }
  for (const node of asrInputNodes()) {
    node.addEventListener("change", savePreferences);
    node.addEventListener("input", savePreferences);
  }
  const resetButton = $("#asrResetBtn");
  if (resetButton) {
    resetButton.addEventListener("click", () => {
      applyAsrValues({});
      savePreferences();
      showToast("已恢复服务端默认高级参数", "success");
    });
  }
  if (!prefsPageHideBound) {
    prefsPageHideBound = true;
    window.addEventListener("pagehide", flushPreferenceSync);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) flushPreferenceSync();
    });
  }
  updateLanguageHint();
  let controller = null;
  let timer = null;
  try {
    if (typeof AbortController !== "undefined") {
      controller = new AbortController();
      timer = setTimeout(() => controller.abort(), 2500);
    }
    const response = await fetch("/api/preferences", {
      cache: "no-store",
      credentials: "same-origin",
      signal: controller ? controller.signal : undefined,
    });
    if (!response.ok) return;
    const data = await response.json();
    const rawServerPrefs = data && data.preferences;
    if (
      !rawServerPrefs ||
      typeof rawServerPrefs !== "object" ||
      Array.isArray(rawServerPrefs)
    ) {
      return;
    }
    const serverPrefs = normalizePreferences(rawServerPrefs);
    if (!serverPrefs) return;
    if (!localPrefs) {
      // localStorage was cleared/unavailable: recover the saved backup.
      if (Object.keys(serverPrefs).length > 0) {
        restorePreferences(serverPrefs);
        writeLocalPreferences(serverPrefs);
        updateLanguageHint();
      }
      return;
    }
    if (JSON.stringify(serverPrefs) !== JSON.stringify(localPrefs)) {
      schedulePreferenceSync(localPrefs, 0);
    }
  } catch (err) {
    /* local preferences already applied; backup sync retries on next change */
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function initModelSelect(defaultModel) {
  const select = $("#modelSelect");
  const options = [...MODEL_OPTIONS];
  if (defaultModel && !options.some(([value]) => value === defaultModel)) {
    options.unshift([defaultModel, `${defaultModel}（服务端默认）`]);
  }
  select.replaceChildren(
    ...options.map(([value, label]) => {
      const option = el("option", "", label);
      option.value = value;
      return option;
    })
  );
  select.value = defaultModel || "large-v3";
}

function renderHealth() {
  if (!health) return;
  const badges = $("#healthBadges");
  badges.replaceChildren();
  const deviceText =
    health.asr_device === "cuda"
      ? `GPU · ${health.asr_compute_type}`
      : `CPU · ${health.asr_compute_type}`;
  const concurrency = el("span", "badge", `并发槽 ${health.max_concurrent_jobs || 1}`);
  concurrency.title =
    "可同时处于不同阶段的任务数；提取音频、语音识别、翻译、封装各自同一时间只运行一个任务";
  badges.append(
    el("span", `badge ${health.asr_device === "cuda" ? "gpu" : "cpu"}`, deviceText),
    el("span", "badge", `默认模型 ${health.asr_model}`),
    concurrency,
    el("span", `badge ${health.llm_has_api_key ? "" : "warn"}`, `翻译 ${health.llm_model}`)
  );

  const banners = [];
  if (health.asr_device !== "cuda") {
    banners.push(
      el(
        "div",
        "banner warn",
        "当前未检测到可用的 NVIDIA GPU，将使用 CPU 进行语音识别，处理时间会明显变长。若在 Docker 中运行，请检查 GPU 是否已传入容器（docker compose 的 GPU 配置与 NVIDIA Container Toolkit）。"
      )
    );
  }
  if (!health.llm_has_api_key) {
    banners.push(
      el(
        "div",
        "banner info",
        "未检测到 LLM_API_KEY。使用云端翻译前请在 .env 中配置；如果使用本机/局域网内无需 Key 的 OpenAI 兼容服务（例如 Ollama、LM Studio），可以忽略这条提示。"
      )
    );
  }
  $("#healthWarnings").replaceChildren(...banners);
}

async function loadHealth() {
  health = await apiFetch("/api/health");
  renderHealth();
  initModelSelect(health.asr_model || "large-v3");
  $("#vadFilter").checked = Boolean(health.asr_vad_filter);
  const batchLabel = `批量识别（${Number(health.asr_batch_size) > 1 ? `${health.asr_batch_size} 段并行` : "顺序"}）`;
  document.querySelectorAll(".fast-mode-batch").forEach((node) => {
    node.textContent = batchLabel;
  });
  const previewToggle = $("#previewTranslation");
  if (previewToggle && health.preview_translation !== undefined) {
    previewToggle.checked = Boolean(health.preview_translation);
  }
  updateAsrPlaceholders();
}

async function loadInbox() {
  if (inboxLoading) {
    inboxReloadPending = true;
    return;
  }
  inboxLoading = true;
  const list = $("#inboxList");
  inboxGeneration += 1;
  const generation = inboxGeneration;
  if (inboxProbeAbort) {
    inboxProbeAbort.abort();
    inboxProbeAbort = null;
  }
  try {
    renderNasFolder();
    const files = await apiFetch("/api/inbox");
    if (generation !== inboxGeneration) return;
    renderInbox(files);
    if (Array.isArray(files)) {
      const pending = files.filter((file) => file.duration_pending);
      if (pending.length) void probeInboxDurations(pending, generation);
    }
  } catch (err) {
    if (generation === inboxGeneration) {
      list.replaceChildren(el("div", "row empty", `无法读取收件箱：${err.message}`));
    }
  } finally {
    inboxLoading = false;
    if (inboxReloadPending) {
      inboxReloadPending = false;
      loadInbox();
    }
  }
}

async function probeInboxDurations(files, generation) {
  const controller = new AbortController();
  inboxProbeAbort = controller;
  let index = 0;
  async function worker() {
    while (generation === inboxGeneration && !controller.signal.aborted) {
      const file = files[index];
      index += 1;
      if (!file) return;
      try {
        const data = await apiFetch(
          `/api/inbox/duration?name=${encodeURIComponent(file.name)}`,
          { signal: controller.signal }
        );
        if (generation !== inboxGeneration || controller.signal.aborted) return;
        applyInboxDuration(file.name, data && data.duration);
      } catch (err) {
        if (generation !== inboxGeneration || controller.signal.aborted) return;
        if (err && err.name === "AbortError") return;
        applyInboxDuration(file.name, null);
      }
    }
  }
  const workerCount = Math.min(INBOX_PROBE_CONCURRENCY, files.length);
  try {
    await Promise.all(Array.from({ length: workerCount }, () => worker()));
  } finally {
    if (inboxProbeAbort === controller) inboxProbeAbort = null;
  }
}

function applyInboxDuration(name, rawDuration) {
  const row = inboxRows.get(name);
  if (!row) return;
  const slot = row.querySelector('[data-role="inbox-duration"]');
  if (!slot) return;
  const duration = Number(rawDuration);
  if (Number.isFinite(duration) && duration > 0) {
    slot.className = "file-duration";
    slot.textContent = ` · 时长 ${formatSubtitleTime(duration, duration >= 3600)}`;
  } else {
    slot.className = "file-duration";
    slot.textContent = "";
  }
}

function renderInbox(files) {
  const list = $("#inboxList");
  list.replaceChildren();
  inboxRows.clear();
  if (!files || files.length === 0) {
    const nasMode = Boolean(nasInfo && nasInfo.required);
    const emptyText =
      nasMode && nasInfo.inbox_exists === false
        ? "当前 NAS 文件夹不存在，请点击“选择文件夹”重新选择有效目录。"
        : nasMode
          ? "当前 NAS 文件夹为空。可点击“选择文件夹”切换目录，或点“刷新”重试。"
          : "本地视频文件夹为空。放入视频或调整 INBOX_HOST_PATH 后点“刷新”。";
    list.append(el("div", "row empty", emptyText));
    return;
  }
  for (const file of files) {
    const row = el("div", file.skipped ? "row skipped-row" : "row");
    const info = el("div");
    const nameLine = el("div", "file-name");
    nameLine.append(file.name);
    if (file.skipped) nameLine.append(" ", el("span", "pill skipped", "已跳过"));
    info.append(nameLine);
    const meta = el("div", "meta");
    meta.append(formatBytes(file.size));
    const duration = Number(file.duration);
    const hasDuration = Number.isFinite(duration) && duration > 0;
    const durationSlot = el(
      "span",
      hasDuration || !file.duration_pending
        ? "file-duration"
        : "file-duration duration-pending",
      hasDuration
        ? ` · 时长 ${formatSubtitleTime(duration, duration >= 3600)}`
        : file.duration_pending
          ? " · 时长探测中…"
          : ""
    );
    durationSlot.dataset.role = "inbox-duration";
    meta.append(durationSlot);
    meta.append(
      ` · ${new Date(file.modified_at * 1000).toLocaleString("zh-CN", { hour12: false })}`
    );
    info.append(meta);
    const button = el("button", "small", file.skipped ? "重新处理" : "直接处理");
    button.type = "button";
    button.addEventListener("click", () => submitInbox(file.name, button));
    row.append(info, button);
    inboxRows.set(file.name, row);
    list.append(row);
  }
}

async function postInboxJob(name, options, confirmExisting) {
  return apiFetch("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      filename: name,
      options,
      confirm_existing: confirmExisting,
    }),
  });
}

async function submitInbox(name, button) {
  const oldText = button.textContent;
  button.disabled = true;
  button.textContent = "提交中…";
  const options = collectOptions();
  try {
    try {
      await postInboxJob(name, options, false);
    } catch (err) {
      if (!err || err.code !== "existing_subtitle") throw err;
      const confirmed = await askConfirm({
        title: "已有目标语言字幕",
        message: `${err.message}\n\n仍要重新处理该视频吗？（同名字幕文件可能被覆盖）`,
        confirmText: "仍然处理",
        danger: true,
      });
      if (!confirmed) return;
      button.textContent = "提交中…";
      await postInboxJob(name, options, true);
    }
    showToast(`已加入队列：${name}`, "success");
    await refreshJobs();
  } catch (err) {
    showToast(err.message);
  } finally {
    button.disabled = false;
    button.textContent = oldText;
  }
}

async function submitBatch(button) {
  const skipProcessed = Boolean($("#skipProcessed") && $("#skipProcessed").checked);
  const confirmed = await askConfirm({
    title: "批量处理全部视频",
    message:
      "将递归扫描本地视频文件夹，并按当前参数提交视频。" +
      (excludeFolders.length
        ? `已排除文件夹：${excludeFolders.join("、")}（不会扫描）；`
        : "") +
      (skipChineseSource ? "已开启“跳过中文原声”：检测到原声为中文的任务会自动跳过；" : "") +
      (skipProcessed
        ? "已成功处理且文件未变化的视频会自动跳过；"
        : "已取消“跳过已处理”，将强制重新处理已有记录的视频；") +
      "同目录或视频内已有目标语言字幕的视频会先跳过，之后再单独询问是否仍要处理；同名 SRT 可能被覆盖。",
    confirmText: "开始批量处理",
  });
  if (!confirmed) return;
  const oldText = button.textContent;
  button.disabled = true;
  button.textContent = "扫描并提交中…";
  const payload = {
    options: collectOptions(),
    recursive: true,
    limit: 5000,
    skip_processed: skipProcessed,
  };
  try {
    const data = await apiFetch("/api/jobs/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    let submitted = data.jobs ? data.jobs.length : 0;
    let skipped = (data.skipped || []).filter((item) => item.reason !== "existing").length;
    const existingSkipped = (data.skipped || []).filter(
      (item) => item.reason === "existing"
    );
    let acceptedExisting = false;
    if (existingSkipped.length > 0) {
      const names = existingSkipped.slice(0, 6).map((item) => item.name);
      if (existingSkipped.length > names.length) {
        names.push(`…另 ${existingSkipped.length - names.length} 个`);
      }
      const forceExisting = await askConfirm({
        title: "已有目标语言字幕",
        message:
          `有 ${existingSkipped.length} 个视频已存在目标语言字幕，本次已跳过：\n` +
          names.join("\n") +
          `\n\n仍要重新处理这 ${existingSkipped.length} 个视频吗？（同名字幕可能被覆盖）`,
        confirmText: "仍然处理",
        danger: true,
      });
      if (forceExisting) {
        const retry = await apiFetch("/api/jobs/batch", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...payload, confirm_existing: true }),
        });
        submitted += retry.jobs ? retry.jobs.length : 0;
        skipped += (retry.skipped || []).length;
        acceptedExisting = true;
      } else {
        skipped += existingSkipped.length;
      }
    }
    const parts = [];
    if (submitted) parts.push(`已加入队列 ${submitted} 个`);
    if (skipped) parts.push(`跳过 ${skipped} 个`);
    if (existingSkipped.length > 0 && !acceptedExisting) {
      parts.push(`其中已有目标字幕 ${existingSkipped.length} 个`);
    }
    if (submitted) {
      showToast(parts.join("，"), "success");
    } else {
      showToast(`没有新任务：${parts.join("，") || "全部已跳过"}`, "success");
    }
    await refreshJobs();
  } catch (err) {
    showToast(err.message);
  } finally {
    button.disabled = false;
    button.textContent = oldText;
  }
}

function setUploadProgress(percent, text) {
  const value = Math.max(0, Math.min(100, percent));
  $("#uploadProgressBar").style.width = `${value}%`;
  $("#uploadProgressText").textContent = text;
}

function uploadFiles(files, confirmExisting) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    for (const file of files) form.append("files", file);
    form.append("options", JSON.stringify(collectOptions()));
    form.append("confirm_existing", confirmExisting ? "true" : "false");

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs/upload");
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        const percent = (event.loaded / event.total) * 100;
        setUploadProgress(percent, `上传中 ${Math.round(percent)}%`);
      }
    };
    xhr.onerror = () => reject(new Error("上传失败：网络错误"));
    xhr.onload = () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch (err) {
        data = null;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data);
      } else {
        const err = new Error(errorDetail(data, xhr.status));
        err.status = xhr.status;
        err.code = data && data.code;
        err.existing = data && data.existing;
        reject(err);
      }
    };
    xhr.send(form);
  });
}

async function handleUpload(event) {
  event.preventDefault();
  if (uploading) return;
  const files = Array.from($("#fileInput").files || []);
  if (files.length === 0) {
    showToast("请先选择至少一个视频文件");
    return;
  }

  uploading = true;
  const button = $("#uploadBtn");
  const wrap = $("#uploadProgressWrap");
  button.disabled = true;
  button.textContent = "上传中…";
  wrap.classList.remove("hidden");
  setUploadProgress(0, "准备上传");
  try {
    let data = null;
    try {
      data = await uploadFiles(files, false);
    } catch (err) {
      if (!err || err.code !== "existing_subtitle") throw err;
      const confirmed = await askConfirm({
        title: "已有目标语言字幕",
        message: `${err.message}\n\n仍要重新上传并处理这些视频吗？`,
        confirmText: "仍然处理",
        danger: true,
      });
      if (!confirmed) {
        wrap.classList.add("hidden");
        return;
      }
      setUploadProgress(0, "重新上传中");
      data = await uploadFiles(files, true);
    }
    showToast(`已加入队列：${(data.jobs || []).length} 个任务`, "success");
    $("#fileInput").value = "";
    await refreshJobs();
    setTimeout(() => wrap.classList.add("hidden"), 1200);
  } catch (err) {
    showToast(err.message);
    wrap.classList.add("hidden");
  } finally {
    uploading = false;
    button.disabled = false;
    button.textContent = "上传并开始";
  }
}

function orderJobsForDisplay(jobs) {
  const rankOf = (job) =>
    job.status === "running" ? 0 : job.status === "queued" ? 1 : 2;
  return jobs
    .map((job, index) => ({ job, index }))
    .sort((a, b) => {
      const ra = rankOf(a.job);
      const rb = rankOf(b.job);
      if (ra !== rb) return ra - rb;
      if (ra === 0) {
        const diff = Number(b.job.progress || 0) - Number(a.job.progress || 0);
        if (Math.abs(diff) > 1e-9) return diff;
      } else if (ra === 1) {
        const pa = Number(a.job.queue_position ?? 1e9);
        const pb = Number(b.job.queue_position ?? 1e9);
        if (pa !== pb) return pa - pb;
      }
      return a.index - b.index;
    })
    .map((item) => item.job);
}

function jobListSignature(jobs) {
  return `${jobStatusFilter}\n${jobSearchQuery.trim().toLowerCase()}\n${jobs
    .map((job) => jobStructureKey(job))
    .join("\n")}`;
}

function syncJobFilterChips() {
  document.querySelectorAll("#jobFilterChips [data-filter]").forEach((button) => {
    const active = button.dataset.filter === jobStatusFilter;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", active ? "true" : "false");
  });
}

function updateJobSearchClear() {
  const clear = $("#jobSearchClear");
  if (clear) clear.classList.toggle("hidden", !jobSearchQuery);
}

function persistJobStatusFilter() {
  try {
    localStorage.setItem(JOB_FILTER_STORAGE_KEY, jobStatusFilter);
  } catch (err) {
    /* ignore storage failures */
  }
}

function currentJobQueryKey() {
  return `${jobStatusFilter}\n${jobSearchQuery.trim()}\n${jobPageIndex}`;
}

function jobPageCount() {
  return Math.max(1, Math.ceil(jobTotalCount / JOB_PAGE_SIZE));
}

function resetJobListWindow() {
  jobPageIndex = 0;
  lastJobsSignature = "";
  refreshJobs();
}

function goToJobPage(index) {
  const pages = jobPageCount();
  const next = Math.max(0, Math.min(pages - 1, index));
  if (next === jobPageIndex) return;
  jobPageIndex = next;
  lastJobsSignature = "";
  refreshJobs();
}

function pageNavButton(label, target, disabled) {
  const button = el("button", "ghost small", label);
  button.type = "button";
  button.disabled = disabled;
  if (!disabled) button.addEventListener("click", () => goToJobPage(target));
  return button;
}

function renderJobListFooter(shown) {
  const footer = $("#jobListFooter");
  if (!footer) return;
  const pages = jobPageCount();
  const key = `${shown}|${jobTotalCount}|${jobPageIndex}|${pages}|${jobStatusFilter}|${jobSearchQuery.trim()}`;
  if (key === jobFooterKey) return;
  jobFooterKey = key;
  footer.replaceChildren();
  if (!jobTotalCount) {
    footer.classList.add("hidden");
    return;
  }
  const atStart = jobPageIndex === 0;
  const atEnd = jobPageIndex >= pages - 1;
  footer.append(
    el("span", "muted", `当前列表共 ${jobTotalCount} 个 · 第 ${jobPageIndex + 1} / ${pages} 页`)
  );
  if (pages > 1) {
    const select = document.createElement("select");
    select.className = "job-page-select";
    select.setAttribute("aria-label", "选择页码");
    for (let i = 0; i < pages; i += 1) {
      const option = document.createElement("option");
      option.value = String(i);
      option.textContent = `第 ${i + 1} 页`;
      if (i === jobPageIndex) option.selected = true;
      select.append(option);
    }
    select.addEventListener("change", () => goToJobPage(Number(select.value)));
    footer.append(
      pageNavButton("首页", 0, atStart),
      pageNavButton("上一页", jobPageIndex - 1, atStart),
      select,
      pageNavButton("下一页", jobPageIndex + 1, atEnd),
      pageNavButton("末页", pages - 1, atEnd)
    );
  }
  footer.classList.remove("hidden");
}

function setJobStatusFilter(filter) {
  if (!JOB_STATUS_FILTERS.includes(filter) || filter === jobStatusFilter) return;
  jobStatusFilter = filter;
  persistJobStatusFilter();
  syncJobFilterChips();
  resetJobListWindow();
}

function clearJobFilters() {
  jobStatusFilter = "all";
  jobSearchQuery = "";
  const input = $("#jobSearchInput");
  if (input) input.value = "";
  updateJobSearchClear();
  syncJobFilterChips();
  persistJobStatusFilter();
  resetJobListWindow();
}

function initJobFilters() {
  try {
    const saved = localStorage.getItem(JOB_FILTER_STORAGE_KEY);
    if (saved && JOB_STATUS_FILTERS.includes(saved)) jobStatusFilter = saved;
  } catch (err) {
    /* ignore storage failures */
  }
  const chips = $("#jobFilterChips");
  if (chips) {
    chips.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-filter]");
      if (button) setJobStatusFilter(button.dataset.filter);
    });
  }
  const input = $("#jobSearchInput");
  if (input) {
    input.addEventListener("input", () => {
      jobSearchQuery = input.value || "";
      updateJobSearchClear();
      if (jobSearchTimer) clearTimeout(jobSearchTimer);
      jobSearchTimer = setTimeout(() => {
        jobSearchTimer = null;
        resetJobListWindow();
      }, 220);
    });
  }
  $("#jobSearchClear")?.addEventListener("click", () => {
    if (!input) return;
    if (jobSearchTimer) {
      clearTimeout(jobSearchTimer);
      jobSearchTimer = null;
    }
    jobSearchQuery = "";
    input.value = "";
    updateJobSearchClear();
    resetJobListWindow();
    input.focus();
  });
  syncJobFilterChips();
  updateJobSearchClear();
}

function renderJobs(jobs) {
  const list = $("#jobList");
  list.replaceChildren();
  if (!jobs || jobs.length === 0) {
    if (!jobCounts.all) {
      list.append(el("div", "empty-state", "还没有任务。"));
    } else {
      const empty = el("div", "empty-state");
      empty.append(el("div", "", "没有符合筛选条件的任务。"));
      const reset = el("button", "ghost small", "清除筛选");
      reset.type = "button";
      reset.addEventListener("click", clearJobFilters);
      empty.append(reset);
      list.append(empty);
    }
    renderJobListFooter(0);
    return;
  }
  for (const job of orderJobsForDisplay(jobs)) {
    const rank = job.status === "queued" ? job.queue_position || null : null;
    list.append(renderJob(job, rank));
  }
  renderJobListFooter(jobs.length);
}

function livePlaceholders(job) {
  const sourceText = (job.latest_source_text || "").trim();
  const translationText = (job.latest_translation_text || "").trim();
  let source = "等待识别结果…";
  let translation = "等待翻译结果…";
  if (job.status === "queued") {
    source = "等待任务开始…";
    translation = "等待任务开始…";
  } else if (job.status === "done") {
    if (!sourceText) source = "（无预览，请下载字幕）";
    if (job.translated === false) {
      translation = "本次未翻译（源语言与目标语言相同）";
    } else if (!translationText) {
      translation = "（无预览，请下载字幕）";
    }
  } else if (job.status === "failed" || job.status === "canceled" || job.status === "skipped") {
    if (!sourceText) source = "—";
    if (!translationText) translation = "—";
  }
  return { source, translation };
}

function lyricState(key) {
  let state = lyricHistory.get(key);
  if (!state) {
    state = {
      entries: [],
      lastText: "",
      lastTime: "",
      follow: true,
      lastInteractionAt: 0,
      scrollTop: 0,
      viewport: null,
    };
    lyricHistory.set(key, state);
  }
  return state;
}

function lyricAtBottom(viewport) {
  return viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight <= 3;
}

function lyricScrollBottom(viewport, behavior) {
  if (!viewport) return;
  viewport.scrollTo({ top: viewport.scrollHeight, behavior: behavior || "auto" });
}

function suspendLyricFollow(state) {
  state.follow = false;
  state.lastInteractionAt = Date.now();
}

function bindLyricViewport(viewport, state) {
  if (viewport.dataset.lyricBound === "1") return;
  viewport.dataset.lyricBound = "1";

  viewport.addEventListener(
    "wheel",
    (event) => {
      if (lyricAtBottom(viewport) && event.deltaY >= 0) {
        state.lastInteractionAt = Date.now();
        return;
      }
      suspendLyricFollow(state);
    },
    { passive: true }
  );
  viewport.addEventListener("touchmove", () => suspendLyricFollow(state), { passive: true });
  viewport.addEventListener("pointerdown", () => suspendLyricFollow(state));
  viewport.addEventListener(
    "scroll",
    () => {
      state.scrollTop = viewport.scrollTop;
      if (lyricAtBottom(viewport)) {
        state.follow = true;
      } else if (!state.follow) {
        // A scrollbar drag can last longer than a single pointerdown event.
        state.lastInteractionAt = Date.now();
      }
    },
    { passive: true }
  );
}

function checkLyricAutoBottom() {
  const now = Date.now();
  for (const state of lyricHistory.values()) {
    if (state.follow || !state.viewport || !state.viewport.isConnected) continue;
    if (now - state.lastInteractionAt < LYRIC_IDLE_MS) continue;
    state.follow = true;
    lyricScrollBottom(state.viewport, "smooth");
  }
}

function makeLyricBlock(label, kind, key) {
  const block = el("div", "live-text-block lyric-block");
  block.dataset.liveKind = kind;
  block.dataset.liveKey = key;
  const header = el("div", "live-label");
  header.append(el("span", "", label));
  const latestTime = el("span", "live-time-chip");
  latestTime.dataset.role = "lyric-latest-time";
  header.append(latestTime);
  block.append(header);
  const viewport = el("div", "lyric-viewport");
  viewport.dataset.role = "lyric-viewport";
  viewport.title = "鼠标滚轮可查看全部历史文本（含起止时间）；10 秒无滚动操作后自动回到最底部";
  const track = el("div", "lyric-track");
  const history = el("div", "lyric-history");
  history.dataset.role = "lyric-history";
  const current = el("div", "lyric-line current");
  current.dataset.role = "lyric-current";
  track.append(history, current);
  viewport.append(track);
  block.append(viewport);
  return block;
}

function renderLyricCurrent(current, entry) {
  current.replaceChildren();
  if (entry.time) {
    current.append(el("span", "lyric-time", `[${entry.time}]`), document.createTextNode(" "));
  }
  current.append(document.createTextNode(entry.text));
}

function lyricEntryText(entry) {
  return entry.time ? `[${entry.time}] ${entry.text}` : entry.text;
}

function previewEntriesFromJob(job, kind) {
  const preview = job && job.preview_lines;
  const lines = preview && Array.isArray(preview[kind]) ? preview[kind] : [];
  const entries = [];
  for (const line of lines) {
    if (!line) continue;
    const text = String(line.text || "").trim();
    if (!text) continue;
    const hasStart = line.start !== null && line.start !== undefined;
    const hasEnd = line.end !== null && line.end !== undefined;
    const time = hasStart || hasEnd
      ? formatSubtitleRange(hasStart ? line.start : undefined, hasEnd ? line.end : undefined)
      : "";
    const last = entries[entries.length - 1];
    if (last && last.text === text && last.time === time) continue;
    entries.push({ text, time });
  }
  return entries;
}

function sameLyricEntry(left, right) {
  return Boolean(left && right) && left.text === right.text && left.time === right.time;
}

function mergeLyricHistory(state, remoteEntries) {
  if (!remoteEntries || remoteEntries.length === 0) return false;
  if (state.entries.length === 0) {
    state.entries = remoteEntries.map((entry) => ({ text: entry.text, time: entry.time }));
    const last = state.entries[state.entries.length - 1];
    state.lastText = last.text;
    state.lastTime = last.time;
    return true;
  }
  const currentLast = state.entries[state.entries.length - 1];
  let matched = -1;
  for (let index = remoteEntries.length - 1; index >= 0; index -= 1) {
    if (sameLyricEntry(remoteEntries[index], currentLast)) {
      matched = index;
      break;
    }
  }
  if (matched === -1 || matched === remoteEntries.length - 1) return false;
  for (const entry of remoteEntries.slice(matched + 1)) {
    state.entries.push({ text: entry.text, time: entry.time });
  }
  const last = state.entries[state.entries.length - 1];
  state.lastText = last.text;
  state.lastTime = last.time;
  return true;
}

function updateLyricBlock(
  block,
  key,
  text,
  placeholder,
  animate,
  startSec,
  endSec,
  remoteEntries
) {
  if (!block) return;
  const state = lyricState(key);
  const beforeCount = state.entries.length;
  const remoteActive = Array.isArray(remoteEntries) && remoteEntries.length > 0;
  const merged = mergeLyricHistory(state, remoteEntries);
  const remoteAdded = merged && beforeCount > 0 && state.entries.length > beforeCount;
  const value = (text || "").trim();
  const timeLabel = value ? formatSubtitleRange(startSec, endSec) : "";
  let isNew = false;
  if (remoteActive) {
    isNew = remoteAdded;
  } else {
    isNew = Boolean(value) && (value !== state.lastText || timeLabel !== state.lastTime);
    if (isNew) {
      state.entries.push({ text: value, time: timeLabel });
      state.lastText = value;
      state.lastTime = timeLabel;
    }
  }
  const previousEntry =
    state.entries.length > 1 ? state.entries[state.entries.length - 2] : null;

  const viewport = block.querySelector('[data-role="lyric-viewport"]');
  const history = block.querySelector('[data-role="lyric-history"]');
  const current = block.querySelector('[data-role="lyric-current"]');
  if (!viewport || !history || !current) return;
  const latestTime = block.querySelector('[data-role="lyric-latest-time"]');
  if (latestTime) {
    const lastEntry =
      state.entries.length > 0 ? state.entries[state.entries.length - 1] : null;
    latestTime.textContent = remoteActive && lastEntry ? lastEntry.time : timeLabel;
  }

  const newViewport = state.viewport !== viewport;
  if (newViewport) {
    bindLyricViewport(viewport, state);
    state.viewport = viewport;
  }

  if (state.entries.length === 0) {
    history.textContent = "";
    current.textContent = placeholder || "—";
    current.classList.add("placeholder");
    current.classList.remove("fresh");
    viewport.dataset.renderedCount = "0";
    viewport.scrollTop = 0;
    return;
  }

  const count = state.entries.length;
  const renderedCount = Number(viewport.dataset.renderedCount || "0");
  if (!isNew && !newViewport && renderedCount === count) return;

  const canAppend =
    isNew &&
    !newViewport &&
    renderedCount === count - 1 &&
    previousEntry !== null;
  if (canAppend) {
    const previousLine = lyricEntryText(previousEntry);
    history.textContent = history.textContent
      ? `${history.textContent}\n${previousLine}`
      : previousLine;
  } else {
    history.textContent = state.entries
      .slice(0, -1)
      .map(lyricEntryText)
      .join("\n");
  }
  renderLyricCurrent(current, state.entries[count - 1]);
  current.classList.remove("placeholder");
  viewport.dataset.renderedCount = String(count);

  if (isNew) {
    current.classList.remove("fresh");
    void current.offsetWidth;
    current.classList.add("fresh");
  }

  requestAnimationFrame(() => {
    if (!viewport.isConnected) return;
    if (state.follow) {
      lyricScrollBottom(viewport, newViewport || !animate ? "auto" : "smooth");
    } else {
      viewport.scrollTop = state.scrollTop;
    }
  });
}

function formatCount(value) {
  const number = Number(value) || 0;
  return number.toLocaleString("zh-CN");
}

function updateJobUsage(card, job) {
  if (!card) return;
  const node = card.querySelector('[data-role="token-usage"]');
  if (!node) return;
  const requests = Number(job.llm_requests) || 0;
  const total = Number(job.llm_total_tokens) || 0;
  const prompt = Number(job.llm_prompt_tokens) || 0;
  const completion = Number(job.llm_completion_tokens) || 0;
  const cached = Number(job.llm_cached_tokens) || 0;
  if (requests <= 0 && total <= 0) {
    node.classList.add("hidden");
    node.textContent = "";
    return;
  }
  node.classList.remove("hidden");
  node.replaceChildren();
  node.append(el("span", "token-title", "翻译 Token"));
  if (total <= 0) {
    node.append(
      el("span", "token-item", `请求 ${formatCount(requests)} 次`),
      el("span", "token-item", "服务端未返回 Token 明细")
    );
    return;
  }
  const cacheText =
    prompt > 0
      ? `缓存命中 ${formatCount(cached)}（${Math.round((cached / prompt) * 100)}%）`
      : `缓存命中 ${formatCount(cached)}`;
  node.append(
    el("span", "token-item", `输入 ${formatCount(prompt)}`),
    el("span", "token-item", `输出 ${formatCount(completion)}`),
    el("span", "token-item", `合计 ${formatCount(total)}`),
    el("span", "token-item", cacheText),
    el("span", "token-item", `请求 ${formatCount(requests)} 次`)
  );
}

function closePreviewWindow() {
  const win = $("#previewWindow");
  if (!win) return;
  win.classList.add("hidden");
  previewState.token += 1;
  previewState.text = "";
}

async function openArtifactPreview(job, artifact) {
  const win = $("#previewWindow");
  if (!win) return;
  const token = ++previewState.token;
  const isSubtitle = artifact.kind === "subtitle";
  previewState.text = "";
  previewState.artifact = artifact;
  previewState.job = job;
  const track = trackLabel(artifact, job);
  $("#previewTitle").textContent = `${isSubtitle ? (track ? `${track}字幕` : "字幕") : "原文转写"} · ${artifact.name}`;
  $("#previewSub").textContent = `${job.input_name} · ${formatBytes(artifact.size)}`;
  const download = $("#previewDownload");
  download.href = artifact.url;
  download.download = artifact.name;
  download.textContent = isSubtitle ? (track ? `下载${track} SRT` : "下载 SRT") : "下载 JSON";
  const body = $("#previewBody");
  body.textContent = "加载中…";
  body.classList.add("loading");
  const copy = $("#previewCopy");
  copy.disabled = true;
  win.classList.remove("hidden");
  try {
    const response = await fetch(artifact.url, { cache: "no-store" });
    if (!response.ok) {
      let message = `HTTP ${response.status}`;
      try {
        message = errorDetail(await response.json(), response.status);
      } catch (err) {
        /* keep the status message */
      }
      throw new Error(message);
    }
    const text = await response.text();
    if (token !== previewState.token) return;
    previewState.text = text;
    body.textContent = text || "（文件为空）";
    copy.disabled = !text;
  } catch (err) {
    if (token !== previewState.token) return;
    body.textContent = `无法加载预览：${err.message}`;
  } finally {
    if (token === previewState.token) body.classList.remove("loading");
  }
}

function initPreviewWindow() {
  const win = $("#previewWindow");
  const head = $("#previewHead");
  const close = $("#previewClose");
  const copy = $("#previewCopy");
  if (!win || !head || !close || !copy) return;

  close.addEventListener("click", closePreviewWindow);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !win.classList.contains("hidden")) closePreviewWindow();
  });
  copy.addEventListener("click", async () => {
    if (!previewState.text) return;
    try {
      await navigator.clipboard.writeText(previewState.text);
      showToast("已复制到剪贴板", "success");
    } catch (err) {
      const range = document.createRange();
      range.selectNodeContents($("#previewBody"));
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      let copied = false;
      try {
        copied = document.execCommand("copy");
      } catch (err2) {
        copied = false;
      }
      showToast(copied ? "已复制到剪贴板" : "复制失败，请手动选择文本复制", copied ? "success" : "error");
    }
  });

  let drag = null;
  head.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    if (event.target.closest("button, a, input, textarea")) return;
    const rect = win.getBoundingClientRect();
    drag = { id: event.pointerId, dx: event.clientX - rect.left, dy: event.clientY - rect.top };
    win.style.right = "auto";
    win.style.bottom = "auto";
    win.style.left = `${rect.left}px`;
    win.style.top = `${rect.top}px`;
    win.classList.add("dragging");
    try {
      head.setPointerCapture(event.pointerId);
    } catch (err) {
      /* pointer capture is best-effort */
    }
  });
  head.addEventListener("pointermove", (event) => {
    if (!drag || event.pointerId !== drag.id) return;
    const rect = win.getBoundingClientRect();
    const margin = 6;
    const maxLeft = Math.max(margin, window.innerWidth - rect.width - margin);
    const maxTop = Math.max(margin, window.innerHeight - 44);
    const left = Math.min(maxLeft, Math.max(margin, event.clientX - drag.dx));
    const top = Math.min(maxTop, Math.max(margin, event.clientY - drag.dy));
    win.style.left = `${left}px`;
    win.style.top = `${top}px`;
  });
  const endDrag = (event) => {
    if (!drag || event.pointerId !== drag.id) return;
    drag = null;
    win.classList.remove("dragging");
  };
  head.addEventListener("pointerup", endDrag);
  head.addEventListener("pointercancel", endDrag);
}

function jobStructureKey(job) {
  return JSON.stringify([
    job.id,
    job.status,
    job.stage,
    job.queue_position,
    job.detected_language,
    job.translated,
    job.error,
    job.warnings || [],
    job.video_url || "",
    (job.artifacts || []).map((artifact) => [artifact.name, artifact.kind, artifact.size, artifact.track || ""]),
    job.params.target_lang,
    job.params.source_lang,
    job.params.model,
    job.params.vad_filter,
    job.params.output_mode,
    job.params.mux,
    job.params.glossary,
    job.params.preview_translation,
    job.params.asr || {},
    job.input_name,
  ]);
}

function renderJob(job, queueRank) {
  const card = el("article", "job");
  card.dataset.jobId = job.id;

  const head = el("div", "job-head");
  const titleWrap = el("div");
  titleWrap.append(el("div", "job-title", job.input_name));

  const meta = el("div", "job-meta");
  meta.append(el("span", "pill", `目标 ${LANGUAGE_LABELS[job.params.target_lang] || job.params.target_lang}`));
  const sourceLabel = job.params.source_lang === "auto" ? "自动检测" : LANGUAGE_LABELS[job.params.source_lang] || job.params.source_lang;
  meta.append(el("span", "pill", `源语言 ${sourceLabel}`));
  const usedModel = job.params.model || (health ? health.asr_model : "");
  if (usedModel) meta.append(el("span", "pill", `模型 ${usedModel}`));
  let outputLabel =
    job.params.output_mode === "sidecar"
      ? "仅字幕（同目录）"
      : job.params.output_mode === "mp4" || job.params.mux
        ? "SRT + MP4"
        : "仅字幕";
  if (job.params.output_mode === "replace") {
    outputLabel =
      job.output_mode_actual === "fallback_sidecar"
        ? "内嵌替换（已回退外挂 SRT）"
        : "内嵌并替换原视频";
  }
  meta.append(el("span", "pill", `输出 ${outputLabel}`));
  const vadOn = job.params.vad_filter ?? (health ? health.asr_vad_filter : false);
  const modePill = el("span", "pill", vadOn ? "快速模式" : "标准模式");
  modePill.title = vadOn
    ? "快速模式：VAD 跳过明显静音 + 批量推理"
    : "标准模式：完整音频顺序识别（VAD 关）";
  meta.append(modePill);
  if (job.params.asr && hasAsrOverrides(job.params.asr)) {
    const pill = el("span", "pill", "高级参数已调整");
    pill.title = JSON.stringify(job.params.asr, null, 2);
    meta.append(pill);
  }
  if (job.status === "queued" && queueRank) {
    meta.append(el("span", "pill queue-rank", `排队第 ${queueRank} 位`));
  }
  if (job.status === "queued" && Number(job.progress) >= 65) {
    const reused = el("span", "pill", "已复用识别结果，待翻译");
    reused.title = "该任务不需要重新进行语音识别，开始后直接从翻译阶段继续";
    meta.append(reused);
  }
  if (job.detected_language) meta.append(el("span", "pill", `检测到 ${job.detected_language}`));
  meta.append(el("span", "", `创建于 ${formatTime(job.created_at)}`));
  titleWrap.append(meta);

  const statusPill = el("span", `pill ${job.status}`, STATUS_LABELS[job.status] || job.status);
  head.append(titleWrap, statusPill);
  card.append(head);

  const progress = el("div", "job-progress");
  const bar = el("div", "progress-bar");
  if (job.status === "running") bar.classList.add("active");
  const fill = el("div", "progress-fill");
  fill.dataset.role = "progress-fill";
  fill.style.width = `${Math.max(0, Math.min(100, Number(job.progress) || 0))}%`;
  if (job.status === "done") fill.classList.add("done");
  if (job.status === "failed") fill.classList.add("fail");
  if (job.status === "canceled") fill.classList.add("canceled");
  if (job.status === "skipped") fill.classList.add("skipped");
  bar.append(fill);
  const progressText = el(
    "span",
    "muted",
    `${STAGE_LABELS[job.stage] || job.stage} · ${Math.round(Number(job.progress) || 0)}%`
  );
  progressText.dataset.role = "progress-text";
  progress.append(bar, progressText);
  card.append(progress);
  const progressMeta = el("div", "progress-meta");
  progressMeta.dataset.role = "progress-meta";
  card.append(progressMeta);

  const metrics = el("div", "live-metrics");
  const isRunning = job.status === "running";
  if (job.started_at) {
    const endIso = job.finished_at || (isRunning ? "" : new Date().toISOString());
    const elapsed = el("div", "metric");
    const elapsedLabel = el(
      "span",
      "metric-label",
      isRunning ? "已用时间" : "处理时间"
    );
    elapsedLabel.dataset.role = "elapsed-label";
    elapsed.append(
      elapsedLabel,
      makeTimer(job.started_at, endIso, {
        pausedMs: job.waited_ms,
        waitStartIso: isRunning ? job.wait_started_at || "" : "",
        role: "elapsed-timer",
      })
    );
    metrics.append(elapsed);
  }
  if (isRunning && job.stage_started_at) {
    const stageElapsed = el("div", "metric");
    const stageLabel = el(
      "span",
      "metric-label",
      "当前阶段用时"
    );
    stageLabel.dataset.role = "stage-label";
    stageElapsed.append(
      stageLabel,
      makeTimer(job.stage_started_at, "", {
        pausedMs: job.stage_waited_ms,
        waitStartIso: job.wait_started_at || "",
        role: "stage-timer",
      })
    );
    metrics.append(stageElapsed);
  }
  if (job.detected_language) {
    const detected = el("div", "metric");
    detected.append(
      el("span", "metric-label", "检测语言"),
      el("span", "metric-value", LANGUAGE_LABELS[job.detected_language] || job.detected_language)
    );
    metrics.append(detected);
  }
  if (metrics.childNodes.length > 0) card.append(metrics);

  const usageNode = el("div", "token-usage hidden");
  usageNode.dataset.role = "token-usage";
  card.append(usageNode);
  updateJobUsage(card, job);

  const placeholders = livePlaceholders(job);
  const liveTexts = el("div", "live-texts");
  const sourceBlock = makeLyricBlock("识别原文 · 可滚动", "source", `${job.id}:source`);
  const translationBlock = makeLyricBlock("译文 · 可滚动", "translation", `${job.id}:translation`);
  updateLyricBlock(
    sourceBlock,
    `${job.id}:source`,
    job.latest_source_text,
    placeholders.source,
    false,
    job.latest_start,
    job.latest_end,
    previewEntriesFromJob(job, "source")
  );
  updateLyricBlock(
    translationBlock,
    `${job.id}:translation`,
    job.latest_translation_text,
    placeholders.translation,
    false,
    translationTimeRange(job).start,
    translationTimeRange(job).end,
    previewEntriesFromJob(job, "translation")
  );
  liveTexts.append(sourceBlock, translationBlock);
  card.append(liveTexts);

  if (job.error) {
    card.append(el("div", "job-error", job.error));
  }

  if (job.warnings && job.warnings.length > 0) {
    const details = el("details", "job-warnings");
    details.append(el("summary", "", `提示（${job.warnings.length}）`));
    const list = el("ul");
    for (const warning of job.warnings) list.append(el("li", "", warning));
    details.append(list);
    card.append(details);
  }

  const actions = el("div", "job-actions");
  if (job.video_url) {
    const openVideo = el("a", "download-link open-video-link", "打开视频");
    openVideo.href = job.video_url;
    openVideo.target = "_blank";
    openVideo.rel = "noopener";
    openVideo.title = "在新标签页打开视频；浏览器不支持的编码（如部分 MKV/AVI）会转为下载";
    actions.append(openVideo);
  }
  if (job.status === "queued") {
    const promote = el("button", "small", "移到队列顶部");
    promote.type = "button";
    promote.disabled = job.queue_position === 1;
    promote.title =
      job.queue_position === 1
        ? "已在候选队列顶部"
        : "把这个任务移到候选队列最前面，优先处理";
    promote.addEventListener("click", () => moveJobToTop(job, promote));
    actions.append(promote);
  }
  if (job.status === "queued" || job.status === "running") {
    const isSkipping = skipPending.has(job.id);
    const skip = el("button", "small", isSkipping ? "跳过中…" : "跳过");
    skip.type = "button";
    skip.disabled = isSkipping;
    skip.title = "跳过该任务并停止执行，视频回到待处理列表并标记为已跳过";
    skip.addEventListener("click", () => skipJob(job, skip));
    actions.append(skip);
    const cancel = el("button", "small danger", "取消");
    cancel.type = "button";
    cancel.addEventListener("click", () => cancelJob(job.id, cancel));
    actions.append(cancel);
  }
  for (const artifact of job.artifacts || []) {
    if (artifact.kind === "subtitle" || artifact.kind === "transcript") {
      const view = el(
        "button",
        "small preview-btn",
        artifactViewLabel(artifact, job)
      );
      view.type = "button";
      view.title = `在悬浮窗口中查看 ${artifact.name}，可复制或下载`;
      view.addEventListener("click", () => openArtifactPreview(job, artifact));
      actions.append(view);
    }
    const link = el("a", "download-link", artifactDownloadLabel(artifact, job));
    link.href = artifact.url;
    link.download = artifact.name;
    link.title = `${artifact.name}（${formatBytes(artifact.size)}）`;
    actions.append(link);
  }
  if (job.status === "failed" || job.status === "canceled") {
    const retry = el("button", "small", job.status === "canceled" ? "重新开始" : "重试");
    retry.type = "button";
    retry.title =
      job.status === "canceled"
        ? "重新加入队列；取消前已保存的语音转录和翻译检查点会被复用"
        : "重新加入队列；已保存的语音转录和翻译检查点会被复用，避免重新识别";
    retry.addEventListener("click", () => retryJob(job, retry));
    actions.append(retry);
  }
  if (job.status === "done") {
    const retranslateLabel = job.translated === false ? "重新生成字幕" : "重新翻译";
    const retranslate = el("button", "small", retranslateLabel);
    retranslate.type = "button";
    retranslate.title =
      "复用已完成的语音识别结果，重新切分并生成字幕；不会重新进行语音识别";
    retranslate.addEventListener("click", () => retranslateJob(job, retranslate));
    actions.append(retranslate);
  }
  const edit = el("button", "small", "调整选项");
  edit.type = "button";
  edit.title = "修改该任务的选项；运行中保存后会重启受影响阶段";
  edit.addEventListener("click", () => openEditJob(job));
  actions.append(edit);
  if (
    job.status === "done" ||
    job.status === "failed" ||
    job.status === "canceled" ||
    job.status === "skipped"
  ) {
    const remove = el("button", "small danger", "删除");
    remove.type = "button";
    remove.title = "删除该任务记录与生成的临时输出";
    remove.addEventListener("click", () => deleteJob(job, remove));
    actions.append(remove);
  }
  if (actions.childNodes.length > 0) card.append(actions);
  updateJobProgressDetail(card, job, Date.now());
  return card;
}

function syncJobTimers(card, job, now) {
  const isRunning = job.status === "running";
  const endIso = job.finished_at || (isRunning ? "" : new Date().toISOString());
  const elapsed = card.querySelector('[data-role="elapsed-timer"]');
  if (elapsed && job.started_at) {
    setTimerData(
      elapsed,
      job.started_at,
      endIso,
      job.waited_ms,
      isRunning ? job.wait_started_at || "" : ""
    );
    updateTimerNode(elapsed, now);
  }
  const elapsedLabel = card.querySelector('[data-role="elapsed-label"]');
  if (elapsedLabel) {
    elapsedLabel.textContent = !isRunning ? "处理时间" : "已用时间";
  }
  const stage = card.querySelector('[data-role="stage-timer"]');
  if (stage && isRunning && job.stage_started_at) {
    setTimerData(
      stage,
      job.stage_started_at,
      "",
      job.stage_waited_ms,
      job.wait_started_at || ""
    );
    updateTimerNode(stage, now);
  }
  const stageLabel = card.querySelector('[data-role="stage-label"]');
  if (stageLabel) {
    stageLabel.textContent = "当前阶段用时";
  }
}

function updateLiveJob(job) {
  const card = document.querySelector(`.job[data-job-id="${job.id}"]`);
  if (!card) return;
  syncJobTimers(card, job, Date.now());
  const fill = card.querySelector('[data-role="progress-fill"]');
  if (fill) {
    fill.style.width = `${Math.max(0, Math.min(100, Number(job.progress) || 0))}%`;
  }
  const progressText = card.querySelector('[data-role="progress-text"]');
  if (progressText) {
    progressText.textContent = `${STAGE_LABELS[job.stage] || job.stage} · ${Math.round(
      Number(job.progress) || 0
    )}%`;
  }
  updateJobProgressDetail(card, job, Date.now());
  updateJobUsage(card, job);
  const placeholders = livePlaceholders(job);
  updateLyricBlock(
    card.querySelector('[data-live-kind="source"]'),
    `${job.id}:source`,
    job.latest_source_text,
    placeholders.source,
    true,
    job.latest_start,
    job.latest_end,
    previewEntriesFromJob(job, "source")
  );
  updateLyricBlock(
    card.querySelector('[data-live-kind="translation"]'),
    `${job.id}:translation`,
    job.latest_translation_text,
    placeholders.translation,
    true,
    translationTimeRange(job).start,
    translationTimeRange(job).end,
    previewEntriesFromJob(job, "translation")
  );
}

function translationTimeRange(job) {
  if (job.latest_translation_start !== null && job.latest_translation_start !== undefined) {
    return { start: job.latest_translation_start, end: job.latest_translation_end };
  }
  if (job.latest_translation_end !== null && job.latest_translation_end !== undefined) {
    return { start: undefined, end: job.latest_translation_end };
  }
  // Runners/tests that only provide source timing fall back to it.
  return { start: job.latest_start, end: job.latest_end };
}

function pruneLyricHistory(jobs) {
  const keep = new Set();
  for (const job of jobs) {
    keep.add(`${job.id}:source`);
    keep.add(`${job.id}:translation`);
  }
  for (const key of Array.from(lyricHistory.keys())) {
    if (!keep.has(key)) lyricHistory.delete(key);
  }
}

function updateJobsHeader() {
  const counts = { queued: 0, running: 0, done: 0, failed: 0, canceled: 0, skipped: 0 };
  for (const key of Object.keys(counts)) counts[key] = Number(jobCounts[key]) || 0;
  const total = Number(jobCounts.all) || 0;
  const parts = [];
  if (counts.running) parts.push(`运行 ${counts.running}`);
  if (counts.queued) parts.push(`排队 ${counts.queued}`);
  if (counts.done) parts.push(`完成 ${counts.done}`);
  if (counts.failed) parts.push(`失败 ${counts.failed}`);
  if (counts.canceled) parts.push(`已取消 ${counts.canceled}`);
  if (counts.skipped) parts.push(`已跳过 ${counts.skipped}`);
  const summary = $("#jobsSummary");
  if (summary) summary.textContent = total ? `共 ${total} 个 · ${parts.join(" · ")}` : "暂无任务";
  const filterCounts = { all: total, ...counts };
  document.querySelectorAll("#jobFilterChips [data-filter]").forEach((button) => {
    const count = button.querySelector(".filter-count");
    if (count) count.textContent = String(filterCounts[button.dataset.filter] || 0);
  });
  const stopAll = $("#stopAllBtn");
  if (stopAll) stopAll.disabled = counts.queued + counts.running === 0;
  const retryFailed = $("#retryFailedBtn");
  if (retryFailed) retryFailed.disabled = counts.failed === 0;
  const clearFailed = $("#clearFailedBtn");
  if (clearFailed) clearFailed.disabled = counts.failed === 0;
  const clearCanceled = $("#clearCanceledBtn");
  if (clearCanceled) clearCanceled.disabled = counts.canceled === 0;
  const clearSkipped = $("#clearSkippedBtn");
  if (clearSkipped) clearSkipped.disabled = counts.skipped === 0;
}

async function refreshJobs() {
  if (nasLocked) return;
  if (refreshingJobs) {
    jobRefreshPending = true;
    return;
  }
  refreshingJobs = true;
  const requestKey = currentJobQueryKey();
  try {
    const params = new URLSearchParams({
      status: jobStatusFilter,
      q: jobSearchQuery.trim(),
      limit: String(JOB_PAGE_SIZE),
      offset: String(jobPageIndex * JOB_PAGE_SIZE),
    });
    const page = await apiFetch(`/api/jobs/page?${params.toString()}`);
    if (requestKey !== currentJobQueryKey()) return;
    const jobs = Array.isArray(page.jobs) ? page.jobs : [];
    jobCounts = page.counts || jobCounts;
    jobTotalCount = Number(page.total) || 0;
    if (jobPageIndex >= jobPageCount()) {
      // The queue shrank past the current page (e.g. jobs were cleared).
      jobPageIndex = Math.max(0, jobPageCount() - 1);
      jobRefreshPending = true;
      return;
    }
    lastJobsSnapshot = jobs;
    const activeJobKey = (page.active_ids || [])
      .map((id) => String(id))
      .sort()
      .join(",");
    if (activeJobKey !== lastActiveJobKey) {
      lastActiveJobKey = activeJobKey;
      // Active jobs are hidden from the inbox; refresh as tasks enter or
      // leave the queue so candidate files appear/disappear in step.
      loadInbox();
    }
    for (const job of jobs) updateProgressRate(job);
    pruneProgressRates(jobs);
    pruneLyricHistory(jobs);
    const signature = jobListSignature(jobs);
    if (signature !== lastJobsSignature) {
      renderJobs(jobs);
      lastJobsSignature = signature;
    } else {
      for (const job of jobs) updateLiveJob(job);
      renderJobListFooter(jobs.length);
    }
    updateJobsHeader();
    updateTimers();
    $("#jobsUpdated").textContent = `更新于 ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`;
  } catch (err) {
    if (!nasLocked) {
      $("#jobsUpdated").textContent = `刷新失败：${err.message}`;
    }
  } finally {
    refreshingJobs = false;
    if (jobRefreshPending) {
      jobRefreshPending = false;
      refreshJobs();
    }
  }
}

async function moveJobToTop(job, button) {
  button.disabled = true;
  button.textContent = "移动中…";
  try {
    await apiFetch(`/api/jobs/${encodeURIComponent(job.id)}/move-to-top`, {
      method: "POST",
    });
    showToast(`已移到队列顶部：${job.input_name}`, "success");
    await refreshJobs();
  } catch (err) {
    showToast(err.message);
    button.disabled = false;
    button.textContent = "移到队列顶部";
  }
}

async function skipJob(job, button) {
  skipPending.add(job.id);
  button.disabled = true;
  button.textContent = "跳过中…";
  try {
    const updated = await apiFetch(`/api/jobs/${encodeURIComponent(job.id)}/skip`, {
      method: "POST",
    });
    if (updated && updated.status === "skipped") {
      showToast(`已跳过任务：${job.input_name}`, "success");
    } else {
      showToast(`已请求跳过，正在停止当前步骤：${job.input_name}`, "success");
    }
    await refreshJobs();
  } catch (err) {
    skipPending.delete(job.id);
    showToast(err.message);
    button.disabled = false;
    button.textContent = "跳过";
  }
}

async function cancelJob(jobId, button) {
  button.disabled = true;
  button.textContent = "取消中…";
  try {
    await apiFetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
    showToast("已请求取消任务", "success");
    await refreshJobs();
  } catch (err) {
    showToast(err.message);
    button.disabled = false;
    button.textContent = "取消";
  }
}

async function deleteJob(job, button) {
  const message =
    job.status === "done"
      ? `将删除任务记录和生成的文件：\n${job.input_name}\n\n写入视频同目录的 SRT 和已下载到其他位置的文件不会被删除。`
      : `将删除这个${STATUS_LABELS[job.status] || ""}任务的记录和临时输出：\n${job.input_name}`;
  const confirmed = await askConfirm({
    title: "删除任务",
    message,
    confirmText: "删除",
    danger: true,
  });
  if (!confirmed) return;
  button.disabled = true;
  button.textContent = "删除中…";
  try {
    await apiFetch(`/api/jobs/${encodeURIComponent(job.id)}`, { method: "DELETE" });
    showToast("已删除任务", "success");
    await refreshJobs();
  } catch (err) {
    showToast(err.message);
    button.disabled = false;
    button.textContent = "删除";
  }
}

async function stopAllJobs(button) {
  const activeCount =
    (Number(jobCounts.queued) || 0) + (Number(jobCounts.running) || 0);
  if (activeCount === 0) {
    showToast("当前没有排队或运行中的任务");
    return;
  }
  const confirmed = await askConfirm({
    title: "停止全部任务",
    message: `将停止 ${activeCount} 个排队中和运行中的任务。\n正在处理的任务会立即中止并标记为已取消；已保存的语音转录和翻译检查点会保留，之后可在任务卡片点“重新开始”继续。`,
    confirmText: "全部停止",
    danger: true,
  });
  if (!confirmed) return;
  button.disabled = true;
  const oldText = button.textContent;
  button.textContent = "停止中…";
  try {
    const data = await apiFetch("/api/jobs/cancel-all", { method: "POST" });
    showToast(`已请求停止 ${data.canceled} 个任务`, "success");
  } catch (err) {
    showToast(err.message);
  } finally {
    button.textContent = oldText;
    await refreshJobs();
  }
}

function applyPauseState(paused, pausedAt) {
  const nextPaused = Boolean(paused);
  const nextPausedAt = nextPaused ? pausedAt || queuePausedAt || null : null;
  const changed = nextPaused !== queuePaused || nextPausedAt !== queuePausedAt;
  queuePaused = nextPaused;
  queuePausedAt = nextPausedAt;
  const btn = $("#pauseBtn");
  if (btn) {
    if (queuePaused) {
      btn.textContent = "恢复队列";
      btn.classList.add("paused-on");
      btn.title = "任务处理已暂停：正在运行的任务已挂起，点击恢复继续";
    } else {
      btn.textContent = "暂停队列";
      btn.classList.remove("paused-on");
      btn.title = "暂停任务处理：正在运行的任务会在当前阶段挂起，可随时恢复";
    }
  }
  if (changed) refreshTimerPauseStarts();
}

async function togglePause(button) {
  if (pauseBusy) return;
  pauseBusy = true;
  button.disabled = true;
  const target = queuePaused ? "resume" : "pause";
  const oldText = button.textContent;
  button.textContent = target === "pause" ? "暂停中…" : "恢复中…";
  try {
    const data = await apiFetch(`/api/${target}`, { method: "POST" });
    applyPauseState(data && data.paused, data && data.paused_at);
    showToast(
      queuePaused ? "已暂停任务处理，运行中的任务将挂起" : "已恢复任务处理",
      "success"
    );
  } catch (err) {
    showToast(err.message);
  } finally {
    pauseBusy = false;
    button.disabled = false;
    applyPauseState(queuePaused, queuePausedAt);
    await refreshJobs();
  }
}

function renderBandwidthUI(limitMbps) {
  const box = $("#bwLimitBox");
  const toggle = $("#bwLimitToggle");
  const input = $("#bwLimitInput");
  if (!box || !toggle || !input) return;
  const enabled = Number(limitMbps) > 0;
  bwActive = enabled;
  if (enabled) {
    bwLastLimit = Math.round(Number(limitMbps) * 10) / 10;
    if (document.activeElement !== input) input.value = String(bwLastLimit);
  } else if (document.activeElement !== input) {
    input.value = String(bwLastLimit);
  }
  input.disabled = !enabled;
  toggle.setAttribute("aria-checked", enabled ? "true" : "false");
  toggle.title = enabled ? "点击关闭 NAS 限速（不限速）" : "点击开启 NAS 限速";
  box.classList.toggle("off", !enabled);
}

async function updateBandwidthLimit(value) {
  const input = $("#bwLimitInput");
  if (!input || input.dataset.saving === "1") return;
  const raw = Number(value);
  if (!Number.isFinite(raw) || raw < 0 || raw > 10000) {
    showToast("限速需为 0～10000 之间的数字（Mbps）");
    renderBandwidthUI(bwActive ? bwLastLimit : 0);
    return;
  }
  const capped = Math.round(raw * 10) / 10;
  const prevActive = bwActive;
  const prevLast = bwLastLimit;
  input.dataset.saving = "1";
  try {
    const data = await apiFetch("/api/bandwidth", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ limit_mbps: capped }),
    });
    renderBandwidthUI(data.limit_mbps);
    showToast(
      data.limit_mbps > 0
        ? `NAS 限速已设为 ${data.limit_mbps} Mbps`
        : "已关闭 NAS 限速",
      "success"
    );
  } catch (err) {
    bwActive = prevActive;
    bwLastLimit = prevLast;
    renderBandwidthUI(bwActive ? bwLastLimit : 0);
    showToast(err.message);
  } finally {
    delete input.dataset.saving;
    input.disabled = !bwActive;
  }
}

function saveBandwidthLimit(input) {
  if (!input || input.dataset.saving === "1") return;
  const raw = Number(input.value);
  if (!Number.isFinite(raw) || raw < 0 || raw > 10000) {
    showToast("限速需为 0～10000 之间的数字（Mbps），0 或关闭开关表示不限速");
    input.value = String(bwLastLimit);
    return;
  }
  if (raw <= 0) {
    updateBandwidthLimit(0);
    return;
  }
  bwLastLimit = Math.round(raw * 10) / 10;
  updateBandwidthLimit(raw);
}

function toggleBandwidthLimit() {
  if (bwActive) {
    updateBandwidthLimit(0);
  } else {
    updateBandwidthLimit(bwLastLimit > 0 ? bwLastLimit : 400);
  }
}

function renderExcludeSummary() {
  const summary = $("#excludeSummary");
  if (!summary) return;
  if (excludeFolders.length === 0) {
    summary.textContent = "未排除任何文件夹";
    summary.title = "点击打开文件夹选择窗口";
    summary.classList.add("empty");
  } else {
    summary.textContent = `已排除 ${excludeFolders.length} 个：${excludeFolders.join("、")}`;
    summary.title = `已排除：${excludeFolders.join("、")}（扫描时跳过）。点击修改`;
    summary.classList.remove("empty");
  }
}

function renderExcludeRules() {
  const box = $("#excludeRules");
  if (!box) return;
  box.replaceChildren();
  if (excludeFolders.length === 0) {
    box.append(el("span", "exclude-rules-empty", "尚未排除任何文件夹"));
    return;
  }
  for (const entry of excludeFolders) {
    const tag = el("span", "exclude-tag");
    const label = el("span", "", entry);
    label.title = entry.includes("/")
      ? `排除收件箱内的 ${entry} 及其子目录`
      : `排除任意层级的同名文件夹 ${entry}`;
    const remove = el("button", "");
    remove.type = "button";
    remove.textContent = "×";
    remove.title = `移除排除项 ${entry}`;
    remove.setAttribute("aria-label", `移除排除项 ${entry}`);
    remove.addEventListener("click", () =>
      updateExcludeFolders(
        (list) => list.filter((item) => item.toLowerCase() !== entry.toLowerCase()),
        `已移除排除项：${entry}`
      )
    );
    tag.append(label, remove);
    box.append(tag);
  }
}

async function updateExcludeFolders(mutate, successMessage) {
  if (excludeBusy) return false;
  excludeBusy = true;
  const status = $("#excludeStatus");
  if (status) status.textContent = "保存中…";
  try {
    const data = await apiFetch("/api/exclude", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folders: mutate(excludeFolders.slice()) }),
    });
    excludeFolders = Array.isArray(data.folders) ? data.folders.slice() : [];
    renderExcludeSummary();
    renderExcludeRules();
    if (successMessage) showToast(successMessage, "success");
    return true;
  } catch (err) {
    showToast(err.message);
    return false;
  } finally {
    excludeBusy = false;
    if (status) status.textContent = "";
  }
}

async function toggleExcludeFolder(entry, wasExcluded, checkbox) {
  if (checkbox) checkbox.disabled = true;
  const ok = wasExcluded
    ? await updateExcludeFolders(
        (list) => list.filter((item) => item.toLowerCase() !== entry.toLowerCase()),
        `已取消排除：${entry}`
      )
    : await updateExcludeFolders(
        (list) =>
          list.some((item) => item.toLowerCase() === entry.toLowerCase())
            ? list
            : [...list, entry],
        `已排除：${entry}`
      );
  if (ok) {
    await loadExcludeDirs(excludeBrowser.path);
  } else if (checkbox) {
    checkbox.checked = wasExcluded;
    checkbox.disabled = false;
  }
}

async function loadExcludeDirs(path) {
  const list = $("#excludeList");
  const status = $("#excludeStatus");
  const current = $("#excludeCurrent");
  const up = $("#excludeUp");
  if (status) status.textContent = "加载中…";
  if (list) list.replaceChildren(el("div", "folder-empty", "正在读取文件夹…"));
  try {
    const data = await apiFetch(`/api/inbox/dirs?path=${encodeURIComponent(path || "")}`);
    excludeBrowser.path = data.path || "";
    excludeBrowser.parent = data.parent ?? null;
    if (Array.isArray(data.folders)) excludeFolders = data.folders.slice();
    renderExcludeSummary();
    renderExcludeRules();
    const rootLabel =
      nasInfo && nasInfo.required && (nasInfo.share_root || nasInfo.unc)
        ? nasInfo.share_root || nasInfo.unc
        : "收件箱";
    if (current) current.textContent = data.path ? `${rootLabel}/${data.path}` : `${rootLabel}/`;
    if (up) up.disabled = data.parent === null || data.parent === undefined;
    if (status) status.textContent = "";
    if (!list) return;
    list.replaceChildren();
    if (!data.dirs || data.dirs.length === 0) {
      list.append(el("div", "folder-empty", "此文件夹下没有子文件夹。"));
      return;
    }
    for (const dir of data.dirs) {
      const row = el("div", "exclude-row");
      const nav = el("button", "folder-nav");
      nav.type = "button";
      nav.title = `进入 ${dir.path}`;
      nav.append(el("span", "folder-icon", "📁"), el("span", "", dir.name));
      nav.addEventListener("click", () => loadExcludeDirs(dir.path));
      const label = el("label", "exclude-check");
      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = Boolean(dir.excluded);
      if (dir.direct) {
        checkbox.title = `取消勾选可移除排除项 ${dir.path}`;
        checkbox.addEventListener("change", () =>
          toggleExcludeFolder(dir.path, !checkbox.checked, checkbox)
        );
      } else if (dir.excluded) {
        checkbox.disabled = true;
        label.classList.add("disabled");
        label.title = `该文件夹已被排除项 “${dir.rule || ""}” 覆盖；可在上方标签中移除对应排除项`;
      } else {
        checkbox.title = `勾选排除 ${dir.path} 及其所有子目录`;
        checkbox.addEventListener("change", () =>
          toggleExcludeFolder(dir.path, false, checkbox)
        );
      }
      label.append(checkbox, el("span", "", "排除"));
      row.append(nav, label);
      list.append(row);
    }
  } catch (err) {
    if (status) status.textContent = "";
    if (path) {
      await loadExcludeDirs("");
      return;
    }
    if (list) {
      list.replaceChildren(el("div", "folder-empty", `无法读取文件夹：${err.message}`));
    }
  }
}

async function openExcludePicker() {
  const overlay = $("#excludeOverlay");
  if (!overlay) return;
  overlay.classList.remove("hidden");
  renderExcludeRules();
  await loadExcludeDirs("");
}

function closeExcludePicker() {
  const overlay = $("#excludeOverlay");
  if (overlay) overlay.classList.add("hidden");
  renderExcludeSummary();
}

function renderSkipChineseUI(enabled) {
  skipChineseSource = Boolean(enabled);
  const box = $("#skipChineseSource");
  if (box) box.checked = skipChineseSource;
}

async function toggleSkipChineseSource(input) {
  if (!input || skipChineseBusy) return;
  const next = Boolean(input.checked);
  const prev = skipChineseSource;
  skipChineseBusy = true;
  input.disabled = true;
  try {
    const data = await apiFetch("/api/skip-zh", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: next }),
    });
    renderSkipChineseUI(Boolean(data && data.enabled));
    showToast(
      skipChineseSource
        ? "已开启：检测到原声为中文时自动跳过"
        : "已关闭：不再自动跳过中文原声",
      "success"
    );
  } catch (err) {
    renderSkipChineseUI(prev);
    showToast(err.message);
  } finally {
    skipChineseBusy = false;
    input.disabled = false;
  }
}

async function retryJob(job, button) {
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = job.status === "canceled" ? "重新开始中…" : "重试中…";
  try {
    const data = await apiFetch(`/api/jobs/${encodeURIComponent(job.id)}/retry`, {
      method: "POST",
    });
    const reused = Boolean(data && data.transcript_reused);
    const prefix = job.status === "canceled" ? "已重新开始" : "已重新入队";
    showToast(
      reused
        ? `${prefix}：复用已识别转录，无需重新语音识别`
        : `${prefix}（没有可复用转录，将重新识别）`,
      "success"
    );
    await refreshJobs();
  } catch (err) {
    showToast(err.message);
    button.disabled = false;
    button.textContent = originalText;
  }
}

async function retranslateJob(job, button) {
  const label = job.translated === false ? "重新生成字幕" : "重新翻译";
  const confirmed = await askConfirm({
    title: `${label}（跳过语音识别）`,
    message: `将复用该任务已完成的语音识别结果，按当前字幕切分与翻译规则重新生成字幕，不会重新进行语音识别。\n原有字幕文件会被覆盖，继续吗？`,
    confirmText: label,
  });
  if (!confirmed) return;
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = "处理中…";
  try {
    await apiFetch(`/api/jobs/${encodeURIComponent(job.id)}/retranslate`, {
      method: "POST",
    });
    showToast("已加入队列：复用识别转录重新生成字幕，不会重新语音识别", "success");
    await refreshJobs();
  } catch (err) {
    showToast(err.message);
    button.disabled = false;
    button.textContent = originalText;
  }
}

async function retryFailedJobs(button) {
  const failedCount = Number(jobCounts.failed) || 0;
  if (failedCount === 0) {
    showToast("当前没有失败的任务");
    return;
  }
  const confirmed = await askConfirm({
    title: "重试全部失败任务",
    message: `将把 ${failedCount} 个失败任务重新加入队列。
已完成的语音识别转录与翻译检查点会优先复用，只有找不到有效缓存的任务才会重新识别；源视频已不存在的任务会被跳过。`,
    confirmText: "全部重试",
  });
  if (!confirmed) return;
  button.disabled = true;
  const oldText = button.textContent;
  button.textContent = "重试中…";
  try {
    const data = await apiFetch("/api/jobs/retry-failed", { method: "POST" });
    const parts = [`已重新入队 ${data.retried} 个失败任务`];
    if (data.reused_transcript) parts.push(`${data.reused_transcript} 个复用已识别转录`);
    if (data.skipped) parts.push(`跳过 ${data.skipped} 个`);
    showToast(parts.join("，"), "success");
  } catch (err) {
    showToast(err.message);
  } finally {
    button.textContent = oldText;
    await refreshJobs();
  }
}

async function clearFailedJobs(button) {
  const failedCount = Number(jobCounts.failed) || 0;
  if (failedCount === 0) {
    showToast("当前没有失败的任务");
    return;
  }
  const confirmed = await askConfirm({
    title: "清空失败任务",
    message: `将清空全部 ${failedCount} 个失败任务。\n失败记录及其临时输出会被删除；如需重试请重新提交。`,
    confirmText: "清空失败",
    danger: true,
  });
  if (!confirmed) return;
  button.disabled = true;
  const oldText = button.textContent;
  button.textContent = "清空中…";
  try {
    const data = await apiFetch("/api/jobs/clear-failed", { method: "POST" });
    showToast(`已清空 ${data.deleted} 个失败任务`, "success");
  } catch (err) {
    showToast(err.message);
  } finally {
    button.textContent = oldText;
    await refreshJobs();
  }
}

async function clearCanceledJobs(button) {
  const canceledCount = Number(jobCounts.canceled) || 0;
  if (canceledCount === 0) {
    showToast("当前没有已取消的任务");
    return;
  }
  const confirmed = await askConfirm({
    title: "清空已取消任务",
    message: `将清空全部 ${canceledCount} 个已取消任务。\n已取消记录及其临时输出会被删除，可重新提交需要的视频。`,
    confirmText: "清空已取消",
    danger: true,
  });
  if (!confirmed) return;
  button.disabled = true;
  const oldText = button.textContent;
  button.textContent = "清空中…";
  try {
    const data = await apiFetch("/api/jobs/clear-canceled", { method: "POST" });
    showToast(`已清空 ${data.deleted} 个已取消任务`, "success");
  } catch (err) {
    showToast(err.message);
  } finally {
    button.textContent = oldText;
    await refreshJobs();
  }
}

async function clearSkippedJobs(button) {
  const skippedCount = Number(jobCounts.skipped) || 0;
  if (skippedCount === 0) {
    showToast("当前没有已跳过的任务");
    return;
  }
  const confirmed = await askConfirm({
    title: "清空已跳过任务",
    message: `将清空全部 ${skippedCount} 个已跳过任务。\n已跳过记录及其临时输出会被删除，列表中对应视频的“已跳过”标记也会移除。`,
    confirmText: "清空已跳过",
    danger: true,
  });
  if (!confirmed) return;
  button.disabled = true;
  const oldText = button.textContent;
  button.textContent = "清空中…";
  try {
    const data = await apiFetch("/api/jobs/clear-skipped", { method: "POST" });
    showToast(`已清空 ${data.deleted} 个已跳过任务`, "success");
  } catch (err) {
    showToast(err.message);
  } finally {
    button.textContent = oldText;
    await refreshJobs();
    await loadInbox();
  }
}

async function fetchNasStatus() {
  const response = await fetch("/api/nas/status", { cache: "no-store" });
  let data = null;
  try {
    data = await response.json();
  } catch (err) {
    data = null;
  }
  if (!response.ok) throw new Error(errorDetail(data, response.status));
  return data;
}

function nasShareDisplay(info) {
  if (!info || !info.required) return "本地视频文件夹（INBOX_HOST_PATH）";
  const root = info.share_root || info.unc || "";
  const rel = info.inbox_relative || "";
  return rel ? `${root}/${rel}` : `${root}/`;
}

function renderNasFolder() {
  const pathNode = $("#inboxFolderPath");
  if (pathNode) pathNode.textContent = nasShareDisplay(nasInfo);
  const button = $("#nasFolderBtn");
  if (button) button.classList.toggle("hidden", !(nasInfo && nasInfo.required));
}

async function refreshNasInfo() {
  try {
    nasInfo = await fetchNasStatus();
    renderNasFolder();
  } catch (err) {
    /* keep previous info when a transient refresh fails */
  }
}

function applyNasRememberUi(info, resetChoice) {
  const remember = $("#nasRemember");
  const hint = $("#nasRememberHint");
  const auto = $("#nasAutoStatus");
  const forget = $("#nasForgetBtn");
  if (!remember) return;
  const supported = Boolean(info && info.required && info.remember_supported);
  const remembered = Boolean(info && info.required && info.remembered);
  remember.disabled = !supported;
  if (resetChoice) remember.checked = supported && remembered;
  if (hint) {
    hint.textContent = supported
      ? "密码会加密保存在数据卷；取消勾选并登录，或点击“忘记已保存的密码”可清除。"
      : "如需下次自动挂载，请在 .env 配置 NAS_CRED_KEY 后重启容器。";
  }
  if (forget) forget.classList.toggle("hidden", !(supported && remembered));
  if (auto) {
    if (info && info.required && info.auto_mounting) {
      auto.textContent = "正在使用已保存的凭据自动挂载 NAS…";
      auto.classList.remove("hidden", "error");
    } else if (info && info.required && info.auto_mount_error && !info.mounted) {
      auto.textContent = `自动挂载失败：${info.auto_mount_error}`;
      auto.classList.remove("hidden");
      auto.classList.add("error");
    } else {
      auto.classList.add("hidden");
      auto.classList.remove("error");
    }
  }
}

function stopNasPolling() {
  if (nasStatusPollTimer) {
    clearInterval(nasStatusPollTimer);
    nasStatusPollTimer = null;
  }
}

function startNasPolling() {
  if (nasStatusPollTimer) return;
  nasStatusPollTimer = setInterval(async () => {
    if (!nasLocked) {
      stopNasPolling();
      return;
    }
    try {
      const info = await fetchNasStatus();
      if (!info || !info.required) return;
      nasInfo = Object.assign({}, nasInfo || {}, info);
      if (info.mounted) {
        stopNasPolling();
        hideNasLogin();
        showToast("已使用保存的凭据自动挂载 NAS", "success");
        await startApp();
      } else {
        applyNasRememberUi(nasInfo, false);
      }
    } catch (err) {
      /* keep polling while the backend is temporarily unreachable */
    }
  }, 1500);
}

async function loadNasFolder(path) {
  const list = $("#nasFolderList");
  const status = $("#nasFolderStatus");
  const current = $("#nasFolderCurrent");
  const up = $("#nasFolderUp");
  if (status) status.textContent = "加载中…";
  if (list) list.replaceChildren(el("div", "folder-empty", "正在读取文件夹…"));
  try {
    const data = await apiFetch(`/api/nas/dirs?path=${encodeURIComponent(path || "")}`);
    nasFolderState = { path: data.path || "", parent: data.parent ?? null };
    const root = (nasInfo && (nasInfo.share_root || nasInfo.unc)) || "";
    if (current) current.textContent = data.path ? `${root}/${data.path}` : `${root}/`;
    if (up) up.disabled = data.parent === null || data.parent === undefined;
    if (!list) return;
    list.replaceChildren();
    if (!data.dirs || data.dirs.length === 0) {
      list.append(el("div", "folder-empty", "此文件夹下没有子文件夹，可直接选择当前文件夹。"));
    } else {
      for (const dir of data.dirs) {
        const row = el("button", "folder-row");
        row.type = "button";
        row.append(el("span", "folder-icon", "📁"), el("span", "", dir.name));
        row.title = dir.path;
        row.addEventListener("click", () => loadNasFolder(dir.path));
        list.append(row);
      }
    }
    if (status) status.textContent = "";
  } catch (err) {
    if (path) {
      // A persisted/configured path may no longer exist on the NAS; fall back
      // to the share root instead of leaving the picker unusable.
      await loadNasFolder("");
      return;
    }
    if (list) list.replaceChildren(el("div", "folder-empty", `无法读取文件夹：${err.message}`));
    if (status) status.textContent = "";
  }
}

async function openNasFolderPicker() {
  if (!nasInfo || !nasInfo.required) return;
  const overlay = $("#nasFolderOverlay");
  if (!overlay) return;
  overlay.classList.remove("hidden");
  const start = nasInfo.inbox_exists === false ? "" : nasInfo.inbox_relative || "";
  await loadNasFolder(start);
}

function closeNasFolderPicker() {
  const overlay = $("#nasFolderOverlay");
  if (overlay) overlay.classList.add("hidden");
}

async function chooseNasFolder() {
  const button = $("#nasFolderSelect");
  if (button) button.disabled = true;
  try {
    const data = await apiFetch("/api/nas/inbox", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: nasFolderState.path || "" }),
    });
    if (nasInfo) {
      nasInfo.inbox_relative = data.inbox_relative || "";
      nasInfo.inbox_exists = true;
    }
    renderNasFolder();
    closeNasFolderPicker();
    showToast(`已切换收件箱文件夹：${data.inbox_relative || "共享根目录"}`, "success");
    await loadInbox();
  } catch (err) {
    showToast(err.message);
  } finally {
    if (button) button.disabled = false;
  }
}

/* ------------------------------------------------------------------ */
/* Per-job option editor                                               */
/* ------------------------------------------------------------------ */

function copySelectOptions(sourceSelector, targetSelector) {
  const source = $(sourceSelector);
  const target = $(targetSelector);
  if (!source || !target) return;
  target.replaceChildren(
    ...Array.from(source.options).map((option) => {
      const node = el("option", "", option.textContent);
      node.value = option.value;
      return node;
    })
  );
}

function fillEditModelSelect(selectedModel) {
  const select = $("#editModelSelect");
  if (!select) return;
  const options = [...MODEL_OPTIONS];
  if (selectedModel && !options.some(([value]) => value === selectedModel)) {
    options.unshift([selectedModel, `${selectedModel}（当前/自定义）`]);
  }
  select.replaceChildren(
    ...options.map(([value, label]) => {
      const option = el("option", "", label);
      option.value = value;
      return option;
    })
  );
  select.value = selectedModel || (health ? health.asr_model : "") || "large-v3";
}

function editAsrInputNodes() {
  return Array.from(document.querySelectorAll("[data-edit-asr-key]"));
}

function applyEditAsrValues(values) {
  const source = values && typeof values === "object" ? values : {};
  for (const node of editAsrInputNodes()) {
    const value = source[node.dataset.editAsrKey];
    node.value = value === undefined || value === null ? "" : String(value);
  }
}

function updateEditAsrPlaceholders() {
  const defaults = (health && health.asr_options) || {};
  for (const node of editAsrInputNodes()) {
    const value = defaults[node.dataset.editAsrKey];
    node.placeholder =
      value !== undefined && value !== null && node.dataset.editAsrKey !== "initial_prompt"
        ? `服务端默认 ${value}`
        : "";
  }
}

function collectEditAsrOptions() {
  const result = {};
  for (const node of editAsrInputNodes()) {
    const key = node.dataset.editAsrKey;
    if (!key) continue;
    const raw = (node.value || "").trim();
    if (raw === "") continue;
    if (key === "initial_prompt") {
      result[key] = raw;
      continue;
    }
    const value = Number(raw);
    if (Number.isFinite(value)) result[key] = value;
  }
  return result;
}

function collectEditOptions() {
  const outputMode = $("#editOutputMode").value;
  return {
    target_lang: $("#editTargetLang").value,
    source_lang: $("#editSourceLang").value,
    model: $("#editModelSelect").value || null,
    vad_filter: $("#editVadFilter").checked,
    preview_translation: $("#editPreviewTranslation").checked,
    mux: outputMode !== "sidecar",
    output_mode: outputMode,
    glossary: $("#editGlossary").value.trim(),
    asr: collectEditAsrOptions(),
  };
}

function initEditJobDialog() {
  copySelectOptions("#targetLang", "#editTargetLang");
  copySelectOptions("#sourceLang", "#editSourceLang");
  copySelectOptions("#outputMode", "#editOutputMode");
  const template = document.querySelector("#advancedAsr");
  const body = $("#editAdvancedBody");
  if (template && body) {
    const clone = template.cloneNode(true);
    clone.removeAttribute("id");
    clone.querySelectorAll("[id]").forEach((node) => node.removeAttribute("id"));
    clone.querySelectorAll("[data-asr-key]").forEach((node) => {
      node.dataset.editAsrKey = node.dataset.asrKey;
      node.removeAttribute("data-asr-key");
      node.value = "";
      node.removeAttribute("placeholder");
    });
    const actions = clone.querySelector(".advanced-actions");
    if (actions) actions.remove();
    const intro = clone.querySelector(".advanced-intro");
    if (intro) intro.textContent = "只修改本任务的识别参数，留空则使用服务端默认值；与识别无关的选项修改不会重跑语音识别。";
    body.replaceChildren(clone);
  }
  const form = $("#editJobForm");
  if (form) form.addEventListener("submit", submitEditJob);
  const close = () => closeEditJob();
  const closeBtn = $("#editJobClose");
  if (closeBtn) closeBtn.addEventListener("click", close);
  const cancelBtn = $("#editJobCancel");
  if (cancelBtn) cancelBtn.addEventListener("click", close);
  const overlay = $("#editJobOverlay");
  if (overlay) {
    overlay.addEventListener("click", (event) => {
      if (event.target === overlay) close();
    });
  }
}

function editEffectHint(job) {
  if (job.status === "running") {
    return "任务正在运行：保存后会中断，并从受影响的阶段重启；已提取的音频及未受影响的识别/翻译检查点会复用。";
  }
  if (job.status === "queued") return "任务正在排队：保存后按新选项执行。";
  if (job.status === "done") return "任务已完成：修改会影响结果的选项会以新参数重新处理；仅修改“实时译文预览”不会重跑。";
  return `任务${STATUS_LABELS[job.status] || ""}：保存后将以新选项重新加入队列。`;
}

function openEditJob(job) {
  const overlay = $("#editJobOverlay");
  if (!overlay) return;
  editJobState = { jobId: job.id, job };
  $("#editJobSub").textContent = `${job.input_name} · 当前状态：${STATUS_LABELS[job.status] || job.status} · 阶段：${STAGE_LABELS[job.stage] || job.stage}`;
  $("#editTargetLang").value = job.params.target_lang || "zh";
  $("#editSourceLang").value = job.params.source_lang || "auto";
  fillEditModelSelect(job.params.model || (health ? health.asr_model : "") || "large-v3");
  const outputMode = job.params.output_mode || (job.params.mux ? "mp4" : "sidecar");
  $("#editOutputMode").value = outputMode;
  $("#editVadFilter").checked =
    job.params.vad_filter !== null && job.params.vad_filter !== undefined
      ? Boolean(job.params.vad_filter)
      : Boolean(health && health.asr_vad_filter);
  $("#editPreviewTranslation").checked =
    job.params.preview_translation !== null && job.params.preview_translation !== undefined
      ? Boolean(job.params.preview_translation)
      : Boolean(health && health.preview_translation !== false);
  $("#editGlossary").value = job.params.glossary || "";
  applyEditAsrValues(job.params.asr || {});
  updateEditAsrPlaceholders();
  $("#editJobHint").textContent = editEffectHint(job);
  $("#editJobSave").disabled = false;
  $("#editJobSave").textContent = "保存并应用";
  overlay.classList.remove("hidden");
  window.setTimeout(() => $("#editTargetLang")?.focus(), 0);
}

function closeEditJob() {
  const overlay = $("#editJobOverlay");
  if (overlay) overlay.classList.add("hidden");
  editJobState = null;
}

async function submitEditJob(event) {
  event.preventDefault();
  const state = editJobState;
  if (!state) return;
  const current = lastJobsSnapshot.find((job) => job.id === state.jobId) || state.job;
  let message = editEffectHint(current);
  if (current.status === "running") {
    message += "\n继续保存并应用新选项？";
  } else if (current.status === "queued") {
    message += "\n继续保存并应用新选项？";
  } else if (current.status === "done") {
    message += "\n继续保存并应用新选项？";
  } else {
    message += "\n继续保存并重新入队？";
  }
  const confirmed = await askConfirm({
    title: "调整任务选项",
    message,
    confirmText: "保存并应用",
  });
  if (!confirmed) return;
  const options = collectEditOptions();
  const save = $("#editJobSave");
  if (save) {
    save.disabled = true;
    save.textContent = "保存中…";
  }
  try {
    const updated = await apiFetch(`/api/jobs/${encodeURIComponent(state.jobId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ options }),
    });
    let toast = "选项已保存";
    if (updated.status === "running") toast = "选项已保存，正在重启受影响阶段";
    else if (updated.status === "queued" && current.status !== "queued") toast = "选项已保存并重新加入队列";
    else if (updated.status === "queued") toast = "排队中的选项已更新";
    showToast(toast, "success");
    closeEditJob();
    await refreshJobs();
  } catch (err) {
    showToast(err.message);
    if (save) {
      save.disabled = false;
      save.textContent = "保存并应用";
    }
  }
}

async function handleNasLocked() {
  if (nasLocked || nasLockChecking) return;
  nasLockChecking = true;
  try {
    const info = await fetchNasStatus();
    if (info && info.required && !info.mounted) {
      showNasLogin(info);
      showToast("NAS 尚未挂载，请重新登录 NAS");
    }
  } catch (err) {
    /* transient status failure: keep the current page */
  } finally {
    nasLockChecking = false;
  }
}

function updateNasUncDisplay() {
  const unc = $("#nasUnc");
  if (!unc) return;
  const info = nasInfo || {};
  const hostInput = $("#nasHost");
  const host = ((hostInput && hostInput.value) || info.host || "").trim();
  const parts = String(info.share_root || info.unc || "").split("/").filter(Boolean);
  const share = parts[1] || "";
  unc.textContent = host && share ? `//${host}/${share}` : info.share_root || info.unc || "";
}

function showNasLogin(info) {
  nasLocked = true;
  nasInfo = info;
  const overlay = $("#nasLogin");
  const hostInput = $("#nasHost");
  if (hostInput) hostInput.value = info.host || "";
  updateNasUncDisplay();
  const vers = $("#nasVers");
  if (vers && !vers.value) vers.value = info.vers || "3.0";
  renderNasFolder();
  applyNasRememberUi(info, true);
  startNasPolling();
  document.body.classList.remove("nas-checking");
  document.body.classList.add("nas-locked");
  overlay.classList.remove("hidden");
  setTimeout(() => {
    const user = $("#nasUsername");
    const password = $("#nasPassword");
    if (user && !user.value) user.focus();
    else if (password) password.focus();
  }, 60);
}

function hideNasLogin() {
  nasLocked = false;
  stopNasPolling();
  $("#nasLogin").classList.add("hidden");
  document.body.classList.remove("nas-locked", "nas-checking");
  $("#nasLoginError").classList.add("hidden");
}

async function handleNasLogin(event) {
  event.preventDefault();
  const host = ($("#nasHost")?.value || "").trim();
  const username = $("#nasUsername").value.trim();
  const password = $("#nasPassword").value;
  const domain = ($("#nasDomain")?.value || "").trim();
  const vers = ($("#nasVers")?.value || "").trim();
  const rememberBox = $("#nasRemember");
  const remember = Boolean(rememberBox && !rememberBox.disabled && rememberBox.checked);
  const errorBox = $("#nasLoginError");
  const button = $("#nasLoginBtn");
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
  if (!host) {
    errorBox.textContent = "请输入 NAS 地址（IP 或主机名）。";
    errorBox.classList.remove("hidden");
    return;
  }
  if (!username || !password) {
    errorBox.textContent = "请输入用户名和密码。";
    errorBox.classList.remove("hidden");
    return;
  }
  button.disabled = true;
  const oldText = button.textContent;
  button.textContent = "正在挂载 NAS…";
  try {
    const data = await apiFetch("/api/nas/mount", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ host, username, password, domain, vers, remember }),
    });
    if (!data || !data.mounted) throw new Error("挂载未完成");
    $("#nasPassword").value = "";
    nasInfo = Object.assign({}, nasInfo || {}, data, { required: true, mounted: true });
    hideNasLogin();
    await refreshNasInfo();
    if (remember) {
      showToast(
        nasInfo.remembered ? "NAS 挂载成功，已加密保存密码" : "NAS 挂载成功，但未能保存密码",
        nasInfo.remembered ? "success" : "error"
      );
    } else {
      showToast("NAS 挂载成功", "success");
    }
    await startApp();
  } catch (err) {
    errorBox.textContent = err.message || "挂载 NAS 失败";
    errorBox.classList.remove("hidden");
    $("#nasPassword").value = "";
    $("#nasPassword").focus();
  } finally {
    button.disabled = false;
    button.textContent = oldText;
  }
}

async function forgetNasCredentials() {
  const button = $("#nasForgetBtn");
  if (button) button.disabled = true;
  try {
    const data = await apiFetch("/api/nas/forget", { method: "POST" });
    if (nasInfo) nasInfo.remembered = Boolean(data && data.remembered);
    applyNasRememberUi(nasInfo, true);
    showToast(
      data && data.cleared ? "已删除已保存的 NAS 密码" : "没有已保存的 NAS 密码",
      "success"
    );
  } catch (err) {
    showToast(err.message);
  } finally {
    if (button) button.disabled = false;
  }
}

async function startApp() {
  if (appStarted) {
    await Promise.all([loadInbox(), refreshJobs()]);
    return;
  }
  appStarted = true;
  try {
    await loadHealth();
  } catch (err) {
    showToast(`无法连接后端服务：${err.message}`);
  }
  await initPreferences();
  await Promise.all([loadInbox(), refreshJobs()]);

  setInterval(() => {
    if (!document.hidden && !nasLocked) refreshJobs();
  }, 800);
  setInterval(updateTimers, 1000);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !nasLocked) refreshJobs();
  });
}

const SYS_MONITOR_COLLAPSED_KEY = "subtitledock.sysmon.collapsed.v1";
const SYS_MONITOR_EXPANDED_KEY = "subtitledock.sysmon.expanded.v1";
const SYS_HISTORY_LIMIT = 90;
const SYS_SAMPLE_INTERVAL_MS = 2000;
const sysHistory = { cpu: [], gpu: [] };
let sysMonitorBusy = false;

function sysMonitorNumber(value) {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function formatSysMemory(mb) {
  const value = sysMonitorNumber(mb);
  if (value === null || value <= 0) return "";
  if (value >= 1024) {
    const gb = value / 1024;
    return `${gb.toFixed(gb >= 10 ? 0 : 1)} GB`;
  }
  return `${Math.round(value)} MB`;
}

function updateSysRow(fillId, valueId, percent, missingText) {
  const fill = $(fillId);
  const value = $(valueId);
  const known = percent !== null;
  if (value) value.textContent = known ? `${Math.round(percent)}%` : missingText;
  if (fill) {
    fill.style.width = `${known ? Math.max(0, Math.min(100, percent)) : 0}%`;
    fill.classList.toggle("hot", known && percent >= 90);
  }
}

function pushSysHistory(cpuPercent, gpuPercent) {
  sysHistory.cpu.push(cpuPercent);
  sysHistory.gpu.push(gpuPercent);
  const overflow = sysHistory.cpu.length - SYS_HISTORY_LIMIT;
  if (overflow > 0) {
    sysHistory.cpu.splice(0, overflow);
    sysHistory.gpu.splice(0, overflow);
  }
}

function drawSysChart() {
  const root = $("#sysMonitor");
  const canvas = $("#sysChart");
  if (
    !root ||
    !canvas ||
    !root.classList.contains("expanded") ||
    root.classList.contains("collapsed")
  ) {
    return;
  }
  const width = Math.round(canvas.clientWidth);
  const height = Math.round(canvas.clientHeight);
  if (width <= 0 || height <= 0) return;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const pad = { left: 24, right: 6, top: 6, bottom: 4 };
  const plotWidth = Math.max(1, width - pad.left - pad.right);
  const plotHeight = Math.max(1, height - pad.top - pad.bottom);
  ctx.font = '9px -apple-system, "Segoe UI", sans-serif';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const level of [0, 50, 100]) {
    const y = Math.round(pad.top + plotHeight * (1 - level / 100)) + 0.5;
    ctx.strokeStyle =
      level === 0 ? "rgba(148, 163, 184, 0.35)" : "rgba(148, 163, 184, 0.18)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotWidth, y);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(String(level), pad.left - 4, y);
  }

  const drawSeries = (values, color) => {
    const visible = values.slice(-SYS_HISTORY_LIMIT);
    if (!visible.length) return;
    const offset = SYS_HISTORY_LIMIT - visible.length;
    const xAt = (slot) =>
      pad.left + plotWidth * (slot / Math.max(1, SYS_HISTORY_LIMIT - 1));
    const yAt = (value) =>
      pad.top + plotHeight * (1 - Math.max(0, Math.min(100, value)) / 100);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    let started = false;
    let lastPoint = null;
    for (let slot = offset; slot < SYS_HISTORY_LIMIT; slot += 1) {
      const value = sysMonitorNumber(visible[slot - offset]);
      if (value === null) {
        started = false;
        continue;
      }
      const x = xAt(slot);
      const y = yAt(value);
      if (started) ctx.lineTo(x, y);
      else {
        ctx.moveTo(x, y);
        started = true;
      }
      lastPoint = { x, y };
    }
    ctx.stroke();
    if (lastPoint) {
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(lastPoint.x, lastPoint.y, 2, 0, Math.PI * 2);
      ctx.fill();
    }
  };
  drawSeries(sysHistory.cpu, "#38bdf8");
  drawSeries(sysHistory.gpu, "#34d399");

  const range = $("#sysChartRange");
  if (range) {
    const seconds = Math.max(0, (sysHistory.cpu.length - 1) * (SYS_SAMPLE_INTERVAL_MS / 1000));
    if (seconds < 60) range.textContent = `最近 ${Math.max(1, Math.round(seconds))} 秒`;
    else {
      const minutes = seconds / 60;
      range.textContent = `最近 ${minutes.toFixed(minutes % 1 === 0 ? 0 : 1)} 分钟`;
    }
  }
}

function renderSysMonitor(data) {
  if (!pauseBusy && data && typeof data.paused === "boolean") {
    applyPauseState(data.paused, data.paused_at || null);
  }
  const bwInput = $("#bwLimitInput");
  if (
    bwInput &&
    data &&
    typeof data.bandwidth_limit_mbps === "number" &&
    bwInput.dataset.saving !== "1" &&
    document.activeElement !== bwInput
  ) {
    renderBandwidthUI(data.bandwidth_limit_mbps);
  }
  if (data && Array.isArray(data.exclude_folders) && !excludeBusy) {
    const changed = data.exclude_folders.join("\n") !== excludeFolders.join("\n");
    if (changed) {
      excludeFolders = data.exclude_folders.slice();
      renderExcludeSummary();
      const overlay = $("#excludeOverlay");
      if (overlay && !overlay.classList.contains("hidden")) {
        renderExcludeRules();
        loadExcludeDirs(excludeBrowser.path);
      }
    }
  }
  const skipChineseBox = $("#skipChineseSource");
  if (
    skipChineseBox &&
    data &&
    typeof data.skip_chinese_source === "boolean" &&
    !skipChineseBusy
  ) {
    renderSkipChineseUI(data.skip_chinese_source);
  }
  const cpuPercent = sysMonitorNumber(data && data.cpu ? data.cpu.percent : null);
  updateSysRow("#sysCpuFill", "#sysCpuValue", cpuPercent, "--%");
  const cpuValue = $("#sysCpuValue");
  if (cpuValue && data && data.cpu && data.cpu.cores) {
    cpuValue.title = `${data.cpu.cores} 线程 · CPU 占用率`;
  }

  const gpus = data && Array.isArray(data.gpus) ? data.gpus : [];
  const gpu = gpus[0] || null;
  const gpuPercent = gpu ? sysMonitorNumber(gpu.utilization_percent) : null;
  updateSysRow("#sysGpuFill", "#sysGpuValue", gpuPercent, gpus.length ? "--%" : "N/A");
  const gpuValue = $("#sysGpuValue");
  if (gpuValue && gpu && gpu.name) gpuValue.title = gpu.name;

  const sub = $("#sysGpuSub");
  const powerSub = $("#sysPowerSub");
  if (sub) {
    if (gpu) {
      const parts = [];
      const used = formatSysMemory(gpu.memory_used_mb);
      const total = formatSysMemory(gpu.memory_total_mb);
      if (used && total) parts.push(`显存 ${used}/${total}`);
      const temp = sysMonitorNumber(gpu.temperature_c);
      if (temp !== null) parts.push(`${Math.round(temp)}°C`);
      if (gpus.length > 1) parts.push(`共 ${gpus.length} 张卡`);
      sub.textContent = parts.length ? parts.join(" · ") : gpu.name || "GPU 已连接";
      const power = sysMonitorNumber(gpu.power_draw_w);
      if (powerSub) {
        if (power === null) {
          powerSub.textContent = "";
        } else {
          const limit = sysMonitorNumber(gpu.power_limit_w);
          powerSub.textContent =
            limit !== null && limit > 0
              ? `功率 ${Math.round(power)} / ${Math.round(limit)} W`
              : `功率 ${Math.round(power)} W`;
        }
      }
    } else {
      sub.textContent = data && data.gpu_error
        ? data.gpu_error
        : "未检测到 NVIDIA GPU";
      if (powerSub) powerSub.textContent = "";
    }
  }

  const compact = $("#sysExpandBtn");
  if (compact) {
    const cpuText = cpuPercent === null ? "--%" : `${Math.round(cpuPercent)}%`;
    const gpuText = gpuPercent === null ? (gpu ? "--%" : "N/A") : `${Math.round(gpuPercent)}%`;
    compact.textContent = `CPU ${cpuText} · GPU ${gpuText}`;
  }
  pushSysHistory(cpuPercent, gpuPercent);
  drawSysChart();
}

function initSysMonitor() {
  const root = $("#sysMonitor");
  if (!root) return;
  const collapseButton = $("#sysCollapseBtn");
  const pillButton = $("#sysExpandBtn");
  const expandToggle = $("#sysExpandToggle");
  let collapsed = false;
  let expanded = false;
  try {
    collapsed = localStorage.getItem(SYS_MONITOR_COLLAPSED_KEY) === "1";
    expanded = localStorage.getItem(SYS_MONITOR_EXPANDED_KEY) === "1";
  } catch (err) {
    collapsed = false;
    expanded = false;
  }
  const save = (key, value) => {
    try {
      localStorage.setItem(key, value ? "1" : "0");
    } catch (err) {
      /* ignore unavailable storage */
    }
  };
  const sync = () => {
    root.classList.toggle("collapsed", collapsed);
    root.classList.toggle("expanded", expanded && !collapsed);
    if (expandToggle) {
      expandToggle.textContent = expanded ? "还原" : "放大";
      expandToggle.title = expanded
        ? "还原为紧凑模式"
        : "放大并显示 CPU / GPU 占用曲线";
      expandToggle.setAttribute("aria-label", expandToggle.title);
    }
    if (!collapsed && expanded) drawSysChart();
  };
  sync();
  collapseButton?.addEventListener("click", () => {
    collapsed = true;
    save(SYS_MONITOR_COLLAPSED_KEY, true);
    sync();
  });
  pillButton?.addEventListener("click", () => {
    collapsed = false;
    save(SYS_MONITOR_COLLAPSED_KEY, false);
    sync();
  });
  expandToggle?.addEventListener("click", () => {
    expanded = !expanded;
    collapsed = false;
    save(SYS_MONITOR_EXPANDED_KEY, expanded);
    save(SYS_MONITOR_COLLAPSED_KEY, false);
    sync();
  });
  window.addEventListener("resize", () => {
    if (expanded && !collapsed) drawSysChart();
  });

  const refresh = async () => {
    if (sysMonitorBusy || document.hidden) return;
    sysMonitorBusy = true;
    try {
      const data = await apiFetch("/api/system");
      renderSysMonitor(data);
    } catch (err) {
      /* status widget is best-effort; keep the last known values */
    } finally {
      sysMonitorBusy = false;
    }
  };
  refresh();
  setInterval(refresh, SYS_SAMPLE_INTERVAL_MS);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refresh();
  });
}

async function init() {
  initConfirmDialog();
  initPreviewWindow();
  initEditJobDialog();
  initSysMonitor();
  initJobFilters();
  $("#nasLoginForm").addEventListener("submit", handleNasLogin);
  const nasHostInput = $("#nasHost");
  if (nasHostInput) nasHostInput.addEventListener("input", updateNasUncDisplay);
  $("#nasForgetBtn")?.addEventListener("click", forgetNasCredentials);
  $("#jobForm").addEventListener("submit", handleUpload);
  $("#inboxRefresh").addEventListener("click", loadInbox);
  $("#batchBtn").addEventListener("click", (event) => submitBatch(event.currentTarget));
  $("#stopAllBtn").addEventListener("click", (event) => stopAllJobs(event.currentTarget));
  $("#pauseBtn").addEventListener("click", (event) => togglePause(event.currentTarget));
  const bwToggle = $("#bwLimitToggle");
  if (bwToggle) bwToggle.addEventListener("click", toggleBandwidthLimit);
  const bwInput = $("#bwLimitInput");
  if (bwInput) {
    bwInput.addEventListener("change", () => saveBandwidthLimit(bwInput));
    bwInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        bwInput.blur();
      }
    });
  }
  const excludePick = $("#excludePickBtn");
  if (excludePick) excludePick.addEventListener("click", openExcludePicker);
  const excludeSummary = $("#excludeSummary");
  if (excludeSummary) {
    excludeSummary.addEventListener("click", openExcludePicker);
    renderExcludeSummary();
  }
  $("#excludeClose")?.addEventListener("click", closeExcludePicker);
  $("#excludeDone")?.addEventListener("click", closeExcludePicker);
  const excludeUp = $("#excludeUp");
  if (excludeUp) {
    excludeUp.addEventListener("click", () => {
      if (excludeBrowser.parent === null || excludeBrowser.parent === undefined) return;
      loadExcludeDirs(excludeBrowser.parent);
    });
  }
  const excludeRoot = $("#excludeRoot");
  if (excludeRoot) excludeRoot.addEventListener("click", () => loadExcludeDirs(""));
  const excludeOverlay = $("#excludeOverlay");
  if (excludeOverlay) {
    excludeOverlay.addEventListener("click", (event) => {
      if (event.target === excludeOverlay) closeExcludePicker();
    });
  }
  const skipChinese = $("#skipChineseSource");
  if (skipChinese) {
    skipChinese.addEventListener("change", () => toggleSkipChineseSource(skipChinese));
  }
  $("#retryFailedBtn").addEventListener("click", (event) => retryFailedJobs(event.currentTarget));
  $("#clearFailedBtn").addEventListener("click", (event) => clearFailedJobs(event.currentTarget));
  $("#clearCanceledBtn").addEventListener("click", (event) => clearCanceledJobs(event.currentTarget));
  $("#clearSkippedBtn").addEventListener("click", (event) => clearSkippedJobs(event.currentTarget));
  $("#nasFolderBtn").addEventListener("click", openNasFolderPicker);
  $("#nasFolderClose").addEventListener("click", closeNasFolderPicker);
  $("#nasFolderCancel").addEventListener("click", closeNasFolderPicker);
  $("#nasFolderSelect").addEventListener("click", chooseNasFolder);
  $("#nasFolderUp").addEventListener("click", () => {
    if (nasFolderState.parent === null || nasFolderState.parent === undefined) return;
    loadNasFolder(nasFolderState.parent);
  });
  $("#nasFolderRoot").addEventListener("click", () => loadNasFolder(""));
  const folderOverlay = $("#nasFolderOverlay");
  folderOverlay.addEventListener("click", (event) => {
    if (event.target === folderOverlay) closeNasFolderPicker();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const confirmOverlay = $("#confirmOverlay");
    if (confirmOverlay && !confirmOverlay.classList.contains("hidden")) return;
    const folder = $("#nasFolderOverlay");
    if (folder && !folder.classList.contains("hidden")) {
      closeNasFolderPicker();
      return;
    }
    const excludeOverlay = $("#excludeOverlay");
    if (excludeOverlay && !excludeOverlay.classList.contains("hidden")) {
      closeExcludePicker();
      return;
    }
    const edit = $("#editJobOverlay");
    if (edit && !edit.classList.contains("hidden")) closeEditJob();
  });

  let nas = null;
  try {
    nas = await fetchNasStatus();
  } catch (err) {
    document.body.classList.remove("nas-checking");
    showToast(`无法连接后端服务：${err.message}`);
  }
  nasInfo = nas;
  renderNasFolder();
  if (nas && nas.required && !nas.mounted) {
    showNasLogin(nas);
    return;
  }
  hideNasLogin();
  await startApp();
}

let appStarted = false;
let nasLocked = false;
let nasLockChecking = false;

document.addEventListener("DOMContentLoaded", init);
