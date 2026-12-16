const state = {
  models: [],
  providerModels: {},
  savedModels: [],
  providers: {},
  activeModelSpec: "",
  defaultModel: "",
  watches: [],
  activeWatchId: null,
  activeStudies: [],
  studyFilter: "eligible",
  studySearch: "",
  selectedPdfFiles: [],
  uploadTarget: { watchId: null, studyId: null },
  pendingCloudModel: null,
  activeProgress: null,
  progressTimer: null,
  progressTickCount: 0,
  armedAction: null,
};

function esc(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtVal(v, suffix = "") {
  if (v === null || v === undefined || v === "") return "—";
  return `${v}${suffix}`;
}

function fmtMetric(m, unit = "") {
  if (!m || m.value === null || m.value === undefined) return "—";
  const parts = [`${m.value}${unit}`];
  if (m.n !== null && m.n !== undefined && m.total_n) {
    parts.push(`(${m.n}/${m.total_n})`);
  }
  if (m.ci_95_low !== null && m.ci_95_low !== undefined && m.ci_95_high !== null && m.ci_95_high !== undefined) {
    parts.push(`[${m.ci_95_low}–${m.ci_95_high}]`);
  }
  return parts.join(" ");
}

function fmtHr(hr) {
  if (!hr || hr.hr === null || hr.hr === undefined) return "—";
  let s = `${hr.hr}`;
  if (hr.ci_95_low !== null && hr.ci_95_low !== undefined && hr.ci_95_high !== null && hr.ci_95_high !== undefined) {
    s += ` (${hr.ci_95_low}–${hr.ci_95_high})`;
  }
  if (hr.p_value !== null && hr.p_value !== undefined) {
    s += `, p=${hr.p_value}`;
  }
  return s;
}

function statusLabel(status) {
  const map = {
    extracted: "Extracted",
    queued_for_extraction: "Queued",
    pending_screening: "Pending Screening",
    queued_abstract_only: "Paywalled",
    screened_out: "Screened Out",
    superseded_readout: "Superseded",
    failed: "Failed",
  };
  return map[status] || status;
}

function showBanner(msg, type = "info", sticky = false) {
  const host = document.getElementById("globalBanner");
  host.innerHTML = `
    <div class="banner ${type}">
      <span>${msg}</span>
      <button class="btn btn-sm" type="button" onclick="document.getElementById('globalBanner').innerHTML=''">Dismiss</button>
    </div>
  `;
  if (!sticky && type === "ok") {
    setTimeout(() => {
      if (host.textContent.includes(msg.replace(/<[^>]+>/g, "").slice(0, 20))) {
        host.innerHTML = "";
      }
    }, 8000);
  }
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  if (!resp.ok) {
    let detail = await resp.text();
    try {
      const parsed = JSON.parse(detail);
      detail = parsed.detail || detail;
    } catch {
      // keep raw text
    }
    throw new Error(`HTTP ${resp.status}: ${detail}`);
  }
  return resp.json();
}

// ---------------------------------------------------------------------------
// Service health & available Ollama models
// ---------------------------------------------------------------------------

async function loadServiceInfo() {
  const el = document.getElementById("serviceStatus");
  try {
    const modelsRes = await apiJson("/v1/models");
    state.defaultModel = modelsRes.default_model || "";
    state.activeModelSpec = modelsRes.active_model_spec || state.defaultModel;
    state.models = modelsRes.models || [];
    state.providerModels = modelsRes.provider_models || {};
    state.savedModels = modelsRes.saved_models || [];
    state.providers = modelsRes.providers || {};

    let readyOk = true;
    try {
      await apiJson("/readyz");
    } catch {
      readyOk = false;
    }

    const pills = [];
    if (readyOk) {
      pills.push(`<span class="pill ok"><span class="dot"></span> Ready</span>`);
    } else {
      pills.push(`<span class="pill warn"><span class="dot"></span> Ollama offline (cloud APIs available)</span>`);
    }
    el.innerHTML = pills.join("");
    renderModelDropdown();
    renderJudgeCheckboxes();
    populateApiModalStatus();
  } catch (err) {
    el.innerHTML = `<span class="pill danger"><span class="dot"></span> API Error</span>`;
    showBanner(`Could not connect to API: ${esc(err.message)}`, "danger", true);
  }
}

function renderModelDropdown() {
  const sel = document.getElementById("activeModelSelect");
  if (!sel) return;
  const groups = [];

  if (state.models.length) {
    const opts = state.models
      .map((m) => {
        const val = `ollama/${m.name}`;
        const label = `${m.name}${m.size_gb ? ` (${m.size_gb} GB)` : ""}`;
        return `<option value="${esc(val)}">${esc(label)}</option>`;
      })
      .join("");
    groups.push(`<optgroup label="Local (Ollama)">${opts}</optgroup>`);
  }

  const providerLabels = {
    gemini: "Google Gemini API",
    openai: "OpenAI API",
    anthropic: "Anthropic Claude API",
    openai_compatible: "Custom OpenAI-Compatible API",
  };
  for (const [prov, items] of Object.entries(state.providerModels || {})) {
    if (!items || !items.length) continue;
    const hasKey = Boolean(state.providers?.[prov]?.configured);
    const suffix = hasKey ? "" : " (add API key)";
    const opts = items
      .map((item) => `<option value="${esc(item.id)}">${esc(item.label || item.id)}${suffix}</option>`)
      .join("");
    groups.push(`<optgroup label="${esc(providerLabels[prov] || prov)}">${opts}</optgroup>`);
  }

  groups.push(`<optgroup label="Other"><option value="__add_model__">+ Specify / Add Cloud Model…</option></optgroup>`);

  sel.innerHTML = groups.join("");

  // Match active model spec (bare Ollama names map to ollama/<name>)
  const targetVal = state.activeModelSpec.includes("/")
    ? state.activeModelSpec
    : `ollama/${state.activeModelSpec}`;
  if ([...sel.options].some((o) => o.value === targetVal)) {
    sel.value = targetVal;
  } else if (state.activeModelSpec) {
    sel.insertAdjacentHTML("afterbegin", `<option value="${esc(targetVal)}" selected>${esc(state.activeModelSpec)}</option>`);
    sel.value = targetVal;
  }
}

function populateApiModalStatus() {
  const map = [
    ["statusGeminiKey", "gemini"],
    ["statusOpenaiKey", "openai"],
    ["statusAnthropicKey", "anthropic"],
    ["statusCustomKey", "openai_compatible"],
  ];
  for (const [elId, prov] of map) {
    const el = document.getElementById(elId);
    if (!el) continue;
    const info = state.providers?.[prov];
    el.innerHTML = info?.masked_key
      ? `<span class="pill ok" style="margin-left:6px;">Saved (${esc(info.masked_key)})</span>`
      : `<span class="study-sub" style="margin-left:6px;">Not set</span>`;
  }
  const custom = state.providers?.openai_compatible || {};
  const urlEl = document.getElementById("apiCustomBaseUrl");
  if (urlEl && custom.base_url && !urlEl.value) urlEl.value = custom.base_url;

  const savedRow = document.getElementById("savedModelsRow");
  const chipsEl = document.getElementById("savedModelsChips");
  if (savedRow && chipsEl) {
    if (state.savedModels.length) {
      savedRow.style.display = "";
      chipsEl.innerHTML = state.savedModels
        .map(
          (spec) => `
            <span class="badge accent" style="display:inline-flex;align-items:center;gap:6px;">
              <span>${esc(spec)}</span>
              <button type="button" class="btn-remove-saved-model" data-spec="${esc(spec)}" style="background:none;border:none;color:inherit;cursor:pointer;font-weight:700;padding:0 2px;" title="Remove saved model">×</button>
            </span>
          `
        )
        .join("");
      chipsEl.querySelectorAll(".btn-remove-saved-model").forEach((btn) => {
        btn.addEventListener("click", () => removeSavedModel(btn.dataset.spec));
      });
    } else {
      savedRow.style.display = "none";
      chipsEl.innerHTML = "";
    }
  }
}

async function removeSavedModel(spec) {
  const next = state.savedModels.filter((s) => s !== spec);
  try {
    const res = await apiJson("/v1/llm-config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ saved_models: next }),
    });
    state.savedModels = res.saved_models || [];
    await loadServiceInfo();
    populateApiModalStatus();
  } catch (err) {
    showBanner(`Failed to remove saved model: ${esc(err.message)}`, "danger");
  }
}

function openApiSettingsModal(focusModelInput = false) {
  populateApiModalStatus();
  document.getElementById("apiSettingsModal").classList.add("open");
  if (focusModelInput) {
    setTimeout(() => document.getElementById("apiSpecModel")?.focus(), 40);
  }
}

function closeApiSettingsModal() {
  state.pendingCloudModel = null;
  document.getElementById("apiSettingsModal").classList.remove("open");
}

async function switchActiveModel(spec) {
  if (!spec) return;
  if (spec === "__add_model__") {
    renderModelDropdown();
    openApiSettingsModal(true);
    return;
  }
  const prov = spec.includes("/") ? spec.split("/")[0] : "ollama";
  const mappedProv = prov === "custom" ? "openai_compatible" : prov;
  if (mappedProv !== "ollama" && !state.providers?.[mappedProv]?.configured) {
    state.pendingCloudModel = spec;
    showBanner(`Add your ${mappedProv.toUpperCase()} API key to use <strong>${esc(spec)}</strong>.`, "info");
    openApiSettingsModal();
    renderModelDropdown();
    return;
  }
  try {
    const res = await apiJson("/v1/llm-config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_name: spec }),
    });
    state.activeModelSpec = res.active_model_spec;
    state.providers = res.providers;
    showBanner(`Switched active model to <strong>${esc(res.active_model_spec)}</strong>.`, "ok");
    await loadServiceInfo();
  } catch (err) {
    showBanner(`Failed to switch model: ${esc(err.message)}`, "danger");
  }
}

function buildJudgeSelectOptionsHtml(selectedVal = "", emptyLabel = "(None / Skip)") {
  const groups = [`<option value="">${esc(emptyLabel)}</option>`];
  const knownValues = new Set([""]);

  // Normalize legacy bare Ollama names (e.g. 'gemma4:31b') to match 'ollama/gemma4:31b'
  const localNames = new Set((state.models || []).map((m) => m.name));
  const normalizedSelected =
    selectedVal && !selectedVal.includes("/") && localNames.has(selectedVal)
      ? `ollama/${selectedVal}`
      : selectedVal;

  if (state.models && state.models.length) {
    const opts = state.models
      .map((m) => {
        const val = `ollama/${m.name}`;
        knownValues.add(val);
        const label = `${m.name}${m.size_gb ? ` (${m.size_gb} GB)` : ""}`;
        const sel = normalizedSelected === val ? " selected" : "";
        return `<option value="${esc(val)}"${sel}>${esc(label)}</option>`;
      })
      .join("");
    groups.push(`<optgroup label="Local (Ollama)">${opts}</optgroup>`);
  }

  const providerLabels = {
    gemini: "Google Gemini API",
    openai: "OpenAI API",
    anthropic: "Anthropic Claude API",
    openai_compatible: "Custom OpenAI-Compatible API",
  };
  for (const [prov, items] of Object.entries(state.providerModels || {})) {
    if (!state.providers?.[prov]?.configured || !items || !items.length) continue;
    const opts = items
      .map((item) => {
        knownValues.add(item.id);
        const sel = normalizedSelected === item.id ? " selected" : "";
        return `<option value="${esc(item.id)}"${sel}>${esc(item.label || item.id)}</option>`;
      })
      .join("");
    groups.push(`<optgroup label="${esc(providerLabels[prov] || prov)}">${opts}</optgroup>`);
  }

  if (normalizedSelected && !knownValues.has(normalizedSelected)) {
    groups.splice(
      1,
      0,
      `<option value="${esc(normalizedSelected)}" selected>${esc(normalizedSelected)} (saved)</option>`
    );
  }
  return groups.join("");
}

function renderJudgeCheckboxes() {
  const slots = [
    ["wJudge1", `Use active model (${state.activeModelSpec || state.defaultModel || "default"})`],
    ["wJudge2", "(None / Single judge)"],
    ["wJudge3", "(None / No tie-breaker)"],
  ];
  for (const [id, emptyLabel] of slots) {
    const el = document.getElementById(id);
    if (!el) continue;
    const prev = el.value;
    el.innerHTML = buildJudgeSelectOptionsHtml(prev, emptyLabel);
  }
  if (state.activeWatchId) {
    renderActiveWatch();
  }
}

// ---------------------------------------------------------------------------
// Study Watches
// ---------------------------------------------------------------------------

async function loadWatches(selectId = null) {
  try {
    state.watches = await apiJson("/v1/watches");
    if (selectId) {
      state.activeWatchId = selectId;
    } else if (state.activeWatchId && !state.watches.some((w) => w.id === state.activeWatchId)) {
      state.activeWatchId = state.watches[0]?.id || null;
    } else if (!state.activeWatchId && state.watches.length) {
      state.activeWatchId = state.watches[0].id;
    }
    renderWatchList();
    if (state.activeWatchId) {
      await loadWatchStudies(state.activeWatchId);
    } else {
      renderActiveWatch();
    }
  } catch (err) {
    showBanner(`Failed to load watches: ${esc(err.message)}`, "danger");
  }
}

function renderWatchList() {
  const list = document.getElementById("watchList");
  if (!state.watches.length) {
    list.innerHTML = `<div class="empty-state">No watches yet.<br/>Click <strong>+ New Watch</strong> to monitor an indication.</div>`;
    return;
  }
  list.innerHTML = state.watches
    .map((w) => {
      const active = w.id === state.activeWatchId ? "active" : "";
      const windowTxt = w.start_date || w.end_date
        ? `${w.start_date || "all"} → ${w.end_date || "now"}`
        : w.lookback_days ? `Last ${w.lookback_days}d` : "All history";
      return `
        <button class="watch-item ${active}" data-watch-id="${esc(w.id)}" type="button">
          <div class="watch-item-name">${esc(w.name)}</div>
          <div class="watch-item-meta">${esc(w.indication || w.query || "Custom watch")}</div>
          <div class="watch-item-meta" style="margin-top:2px;">${esc(windowTxt)} · ${esc((w.sources || []).join(", "))}</div>
        </button>
      `;
    })
    .join("");

  list.querySelectorAll(".watch-item").forEach((btn) => {
    btn.addEventListener("click", async () => {
      document.getElementById("createWatchCard").style.display = "none";
      document.getElementById("activeWatchCard").style.display = "block";
      state.activeWatchId = btn.dataset.watchId;
      renderWatchList();
      await loadWatchStudies(state.activeWatchId);
    });
  });
}

async function loadWatchStudies(watchId) {
  try {
    const [studies, progress] = await Promise.all([
      apiJson(`/v1/watches/${watchId}/studies`),
      apiJson(`/v1/watches/${watchId}/progress`).catch(() => null),
    ]);
    state.activeStudies = studies;
    state.activeProgress = progress;
    renderActiveWatch();
    if (progress && progress.running) {
      startProgressPolling(watchId);
    } else {
      stopProgressPolling();
    }
  } catch (err) {
    showBanner(`Failed to load watch studies: ${esc(err.message)}`, "danger");
  }
}

function _progressDisplayParts(prog) {
  const pct = prog.total_steps > 0
    ? Math.min(100, Math.round((prog.current_step / prog.total_steps) * 100))
    : prog.running ? 15 : 100;
  const countTxt = prog.total_steps > 0 ? `${prog.current_step} / ${prog.total_steps} (${pct}%)` : "";
  let elapsedTxt = "";
  if (prog.started_at && prog.running) {
    const secs = Math.max(0, Math.floor((Date.now() - Date.parse(prog.started_at)) / 1000));
    const m = Math.floor(secs / 60);
    const s = String(secs % 60).padStart(2, "0");
    elapsedTxt = `${m}:${s}`;
  }
  const metaTxt = `${countTxt}${countTxt && elapsedTxt ? " · " : ""}${elapsedTxt}`;
  const logs = prog.logs || [];
  return { pct, metaTxt, logs };
}

function renderProgressPanelHtml(prog) {
  if (!prog || (!prog.running && (!prog.logs || !prog.logs.length))) return "";
  const { pct, metaTxt, logs } = _progressDisplayParts(prog);
  const logsHtml = logs.map((ln) => `<div>${esc(ln)}</div>`).join("");

  if (prog.running) {
    return `
      <div id="liveProgressPanel" class="progress-card" data-running="true">
        <div class="progress-top">
          <div class="progress-phase">
            <span class="spinner"></span>
            <span id="progPhaseText">${esc(prog.operation || "Pipeline Running")} — ${esc(prog.phase || "Working…")}</span>
          </div>
          <div style="display:flex;align-items:center;gap:10px;">
            <div id="progCountText" class="num" style="font-size:12px;color:#94a3b8;">${esc(metaTxt)}</div>
            <button id="btnStopWatch" class="btn btn-sm btn-danger" type="button" onclick="cancelActiveWatch()">Stop</button>
          </div>
        </div>
        <div class="progress-bar-track"><div id="progBarFill" class="progress-bar-fill" style="width:${pct}%"></div></div>
        <div id="progCurrentItem" class="progress-current" style="${prog.current_item ? "" : "display:none;"}">${prog.current_item ? `Currently processing: ${esc(prog.current_item)}` : ""}</div>
        <div id="progLogBox" class="progress-log" data-log-count="${logs.length}">${logsHtml}</div>
      </div>
    `;
  }

  return `
    <details id="liveProgressPanel" class="progress-card idle" data-running="false">
      <summary style="cursor:pointer;font-weight:650;font-size:12.5px;">
        Last Run Activity Log (${esc(prog.operation || "Watch")}: ${esc(prog.phase || "Completed")})
      </summary>
      <div id="progLogBox" class="progress-log" style="margin-top:8px;" data-log-count="${logs.length}">${logsHtml}</div>
    </details>
  `;
}

function updateProgressPanelInPlace(prog) {
  const host = document.getElementById("watchProgressHost");
  if (!host) return;

  const existing = document.getElementById("liveProgressPanel");
  const isAlreadyRunningCard = existing && existing.dataset.running === "true" && prog && prog.running;

  // Patch live card sub-elements in place so the scrollbar & user scroll position are never interrupted
  if (isAlreadyRunningCard) {
    const { pct, metaTxt, logs } = _progressDisplayParts(prog);
    const phaseEl = document.getElementById("progPhaseText");
    const countEl = document.getElementById("progCountText");
    const barEl = document.getElementById("progBarFill");
    const curEl = document.getElementById("progCurrentItem");
    const logEl = document.getElementById("progLogBox");

    if (phaseEl) phaseEl.textContent = `${prog.operation || "Pipeline Running"} — ${prog.phase || "Working…"}`;
    if (countEl) countEl.textContent = metaTxt;
    if (barEl) barEl.style.width = `${pct}%`;
    if (curEl) {
      if (prog.current_item) {
        curEl.textContent = `Currently processing: ${prog.current_item}`;
        curEl.style.display = "";
      } else {
        curEl.style.display = "none";
      }
    }
    if (logEl) {
      const prevKey = logEl.dataset.logKey || "";
      const nextKey = `${logs.length}:${logs[logs.length - 1] || ""}`;
      if (nextKey !== prevKey) {
        const wasAtBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight <= 24;
        const prevTop = logEl.scrollTop;
        logEl.innerHTML = logs.map((ln) => `<div>${esc(ln)}</div>`).join("");
        logEl.dataset.logCount = String(logs.length);
        logEl.dataset.logKey = nextKey;
        logEl.scrollTop = wasAtBottom ? logEl.scrollHeight : prevTop;
      }
    }
    return;
  }

  host.innerHTML = renderProgressPanelHtml(prog);
  const logEl = document.getElementById("progLogBox");
  if (logEl && prog?.running) {
    const logs = prog.logs || [];
    logEl.dataset.logKey = `${logs.length}:${logs[logs.length - 1] || ""}`;
    logEl.scrollTop = logEl.scrollHeight;
  }
}

function _studiesSignature(studies) {
  return (studies || [])
    .map((s) => `${s.id}:${s.status}:${s.is_latest_readout}:${s.pdf_path || ""}`)
    .join("|");
}

function stopProgressPolling() {
  if (state.progressTimer) {
    clearInterval(state.progressTimer);
    state.progressTimer = null;
  }
}

async function cancelActiveWatch() {
  if (!state.activeWatchId) return;
  try {
    const prog = await apiJson(`/v1/watches/${state.activeWatchId}/cancel`, { method: "POST" });
    state.activeProgress = prog;
    updateProgressPanelInPlace(prog);
  } catch (err) {
    showBanner(`Could not stop watch: ${esc(err.message)}`, "warn");
  }
}

function startProgressPolling(watchId) {
  stopProgressPolling();
  state.progressTickCount = 0;
  state.progressTimer = setInterval(async () => {
    if (state.activeWatchId !== watchId) {
      stopProgressPolling();
      return;
    }
    try {
      const prog = await apiJson(`/v1/watches/${watchId}/progress`);
      state.activeProgress = prog;
      updateProgressPanelInPlace(prog);
      state.progressTickCount += 1;

      // Refresh studies table only when a study's status actually changed, preserving log scroll position
      if (prog.running && state.progressTickCount % 3 === 0) {
        const freshStudies = await apiJson(`/v1/watches/${watchId}/studies`);
        if (_studiesSignature(freshStudies) !== _studiesSignature(state.activeStudies)) {
          const prevLog = document.getElementById("progLogBox");
          const prevTop = prevLog ? prevLog.scrollTop : 0;
          const wasAtBottom = prevLog
            ? prevLog.scrollHeight - prevLog.scrollTop - prevLog.clientHeight <= 24
            : true;
          state.activeStudies = freshStudies;
          renderActiveWatch();
          const newLog = document.getElementById("progLogBox");
          if (newLog) {
            newLog.scrollTop = wasAtBottom ? newLog.scrollHeight : prevTop;
          }
        }
      }
      if (!prog.running) {
        stopProgressPolling();
      }
    } catch {
      // ignore transient poll hiccup
    }
  }, 1200);
}

function getFilteredStudies() {
  const q = state.studySearch.trim().toLowerCase();
  return state.activeStudies.filter((it) => {
    if (state.studyFilter === "eligible" && (it.status === "screened_out" || it.status === "pending_screening")) return false;
    if (state.studyFilter === "latest" && it.is_latest_readout !== true) return false;
    if (state.studyFilter === "extracted" && it.status !== "extracted") return false;
    if (state.studyFilter === "paywalled" && it.status !== "queued_abstract_only") return false;
    if (state.studyFilter === "queued" && it.status !== "queued_for_extraction") return false;
    if (state.studyFilter === "pending" && it.status !== "pending_screening") return false;
    if (state.studyFilter === "failed" && it.status !== "failed") return false;
    if (state.studyFilter === "screened_out" && it.status !== "screened_out") return false;
    if (q) {
      const hay = `${it.title || ""} ${it.trial_name || ""} ${it.nct_id || ""} ${it.external_id || ""} ${it.journal || ""} ${it.readout_label || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderActiveWatch() {
  const card = document.getElementById("activeWatchCard");
  const w = state.watches.find((x) => x.id === state.activeWatchId);
  if (!w) {
    card.innerHTML = `<div class="empty-state">Select a watch on the left or click <strong>+ New Watch</strong> to get started.</div>`;
    return;
  }

  const counts = {
    extracted: 0,
    queued: 0,
    pending: 0,
    paywalled: 0,
    failed: 0,
    screened_out: 0,
    latest: 0,
  };
  for (const s of state.activeStudies) {
    if (s.status === "extracted") counts.extracted++;
    else if (s.status === "queued_for_extraction") counts.queued++;
    else if (s.status === "pending_screening") counts.pending++;
    else if (s.status === "queued_abstract_only") counts.paywalled++;
    else if (s.status === "failed") counts.failed++;
    else if (s.status === "screened_out") counts.screened_out++;
    if (s.is_latest_readout === true && s.status !== "screened_out" && s.status !== "pending_screening") counts.latest++;
  }
  const eligibleCount = state.activeStudies.length - counts.screened_out - counts.pending;
  const extractableCount = counts.queued + counts.failed;
  const judgesTxt = (w.screening_models && w.screening_models.length)
    ? `${w.screening_models.join(" → ")} (${w.screening_consensus})`
    : `${state.activeModelSpec || state.defaultModel || "default model"}`;
  const windowTxt = w.start_date || w.end_date
    ? `${w.start_date || "All history"} → ${w.end_date || "Present"}`
    : w.lookback_days ? `Last ${w.lookback_days} days` : "All history → Present";
  const targetTxt = w.target_relevant_count ? ` · Target: <strong>${w.target_relevant_count} trials</strong>` : "";
  const nowMs = Date.now();
  const isResetArmed = Boolean(
    state.armedAction &&
      state.armedAction.watchId === w.id &&
      state.armedAction.type === "reset" &&
      state.armedAction.expiresAt > nowMs
  );
  const isDeleteArmed = Boolean(
    state.armedAction &&
      state.armedAction.watchId === w.id &&
      state.armedAction.type === "delete" &&
      state.armedAction.expiresAt > nowMs
  );

  const judgeSlotCount = Math.max(3, (w.screening_models || []).length);
  const slotLabels = ["Judge 1 (Primary)", "Judge 2 (Dual-screen)", "Judge 3 (Tie-breaker)"];
  const judgeDropdownsHtml = Array.from({ length: judgeSlotCount }, (_, idx) => {
    const curVal = (w.screening_models || [])[idx] || "";
    const emptyLbl = idx === 0
      ? `Use active model (${state.activeModelSpec || state.defaultModel || "default"})`
      : "(None / Skip)";
    const slotLabel = slotLabels[idx] || `Judge ${idx + 1}`;
    return `
      <div class="field">
        <label for="editJudgeSlot${idx}" class="study-sub">${esc(slotLabel)}</label>
        <select id="editJudgeSlot${idx}" class="edit-judge-slot">
          ${buildJudgeSelectOptionsHtml(curVal, emptyLbl)}
        </select>
      </div>
    `;
  }).join("");

  const rows = getFilteredStudies();

  card.innerHTML = `
    <div class="card-header">
      <div>
        <h2 class="card-title">${esc(w.name)}</h2>
        <div class="study-sub" style="margin-top:3px;">
          ${esc(w.indication || "Custom query")} · Window: <strong>${esc(windowTxt)}</strong>${targetTxt} · Judges: <strong>${esc(judgesTxt)}</strong>
        </div>
      </div>
      <div class="btn-group">
        ${
          counts.pending > 0
            ? `<button id="btnResumeScreening" class="btn btn-primary" type="button" title="Resume screening from saved judge votes without restarting">Resume Screening (${counts.pending})</button>`
            : ""
        }
        <button id="btnRunWatch" class="btn ${counts.pending > 0 ? "" : "btn-primary"}" type="button">Discover &amp; Screen</button>
        <button id="btnExtractQueued" class="btn btn-accent" type="button" ${extractableCount ? "" : "disabled"}>Extract Queued (${extractableCount})</button>
        <button id="btnFallbackCtgov" class="btn" type="button" ${counts.paywalled ? "" : "disabled"} title="Fetch posted ClinicalTrials.gov resultsSection for paywalled trials that have an NCT ID">Backfill Paywalled via CT.gov</button>
        <button id="btnUploadWatchPdf" class="btn" type="button">+ Upload PDF</button>
      </div>
    </div>

    <div class="card-body">
      <div id="watchProgressHost">${renderProgressPanelHtml(state.activeProgress)}</div>

      <div class="stats-row">
        <div class="stat-box"><div class="stat-val">${eligibleCount}</div><div class="stat-lbl">Relevant Trials</div></div>
        <div class="stat-box"><div class="stat-val" style="color:var(--success)">${counts.extracted}</div><div class="stat-lbl">Extracted</div></div>
        <div class="stat-box"><div class="stat-val" style="color:var(--accent)">${counts.queued}</div><div class="stat-lbl">Queued</div></div>
        ${
          counts.pending > 0
            ? `<div class="stat-box"><div class="stat-val" style="color:var(--warning)">${counts.pending}</div><div class="stat-lbl">Paused Screening</div></div>`
            : `<div class="stat-box"><div class="stat-val" style="color:var(--warning)">${counts.paywalled}</div><div class="stat-lbl">Paywalled</div></div>`
        }
        <div class="stat-box"><div class="stat-val" style="color:var(--text-soft)">${counts.screened_out}</div><div class="stat-lbl">False Positives Blocked</div></div>
      </div>

      <div class="btn-group" style="margin-bottom:14px;">
        <a class="btn btn-sm" href="/v1/watches/${esc(w.id)}/export?export_format=xlsx&latest_only=true">Download Excel (Latest Readouts)</a>
        <a class="btn btn-sm" href="/v1/watches/${esc(w.id)}/export?export_format=xlsx&latest_only=false">Download Excel (All Readouts)</a>
        <a class="btn btn-sm" href="/v1/watches/${esc(w.id)}/export?export_format=csv&latest_only=true">Download CSV (Latest)</a>
        <button id="btnResetWatch" class="btn btn-sm ${isResetArmed ? "btn-danger" : ""}" type="button">${isResetArmed ? "Confirm Reset?" : "Reset History"}</button>
        <button id="btnDeleteWatch" class="btn btn-sm btn-danger" type="button">${isDeleteArmed ? "Confirm Delete?" : "Delete Watch"}</button>
      </div>

      <div class="prompt-panel">
        <div class="prompt-panel-title">
          <span>Judges, Search &amp; Extraction Settings (Switch Models On the Fly)</span>
          <button id="btnSaveWatchPrompts" class="btn btn-primary btn-sm" type="button">Save Settings</button>
        </div>
        <div class="form-grid">
          <div class="field full">
            <label>Screening Judge Panel (Swap Anytime via Dropdowns &amp; Click Save → Resume)</label>
            <div class="form-grid" style="grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;">
              ${judgeDropdownsHtml}
            </div>
          </div>
          <div class="field">
            <label for="editConsensus">Judge Consensus Rule</label>
            <select id="editConsensus">
              <option value="majority" ${w.screening_consensus === "majority" ? "selected" : ""}>Majority (2+1 tie-breaker)</option>
              <option value="unanimous" ${w.screening_consensus === "unanimous" ? "selected" : ""}>Unanimous (strictest)</option>
              <option value="any" ${w.screening_consensus === "any" ? "selected" : ""}>Any judge accepts (highest recall)</option>
            </select>
            <span class="field-hint">Already-cast votes from prior judges are preserved when you swap a model and click Resume Screening.</span>
          </div>
          <div class="field">
            <label for="editTargetRelevant">Target Relevant Trials (Auto-Paginate Deep Search)</label>
            <select id="editTargetRelevant">
              <option value="" ${!w.target_relevant_count ? "selected" : ""}>Single pass (1 page per source)</option>
              <option value="15" ${w.target_relevant_count === 15 ? "selected" : ""}>Keep searching until 15 relevant trials</option>
              <option value="25" ${w.target_relevant_count === 25 ? "selected" : ""}>Keep searching until 25 relevant trials</option>
              <option value="50" ${w.target_relevant_count === 50 ? "selected" : ""}>Keep searching until 50 relevant trials</option>
              <option value="100" ${w.target_relevant_count === 100 ? "selected" : ""}>Keep searching until 100 relevant trials</option>
            </select>
            <span class="field-hint">Automatically paginates PubMed, Europe PMC, and CT.gov across pages until this count is hit.</span>
          </div>
          <div class="field">
            <label for="editSearchPrompt">Search &amp; Screening Prompt (guides LLM judges)</label>
            <textarea id="editSearchPrompt" rows="2" placeholder="e.g., Focus on Phase 2/3 trials of anti-HER2 ADCs or pertuzumab combos; exclude biosimilars.">${esc(w.search_instructions || "")}</textarea>
          </div>
          <div class="field">
            <label for="editExtractPrompt">Extraction Prompt (fields, subgroups, endpoints &amp; AEs)</label>
            <textarea id="editExtractPrompt" rows="2" placeholder="e.g., Extract HR+ %, visceral metastases %, median PFS/OS with HRs, 12-mo PFS, and LVEF decline.">${esc(w.extraction_question || "")}</textarea>
          </div>
        </div>
      </div>

      <details class="tech-details" style="margin-bottom:14px;">
        <summary>Generated Search Query &amp; Technical Settings</summary>
        <div class="mono"><strong>Query:</strong> ${esc(w.query || "(none)")}</div>
        <div class="mono"><strong>CT.gov Condition:</strong> ${esc(w.condition || "(none)")}</div>
      </details>

      <div class="filter-bar">
        <div class="filter-pills">
          <button class="filter-btn ${state.studyFilter === "eligible" ? "active" : ""}" data-filter="eligible" type="button">Relevant (${eligibleCount})</button>
          <button class="filter-btn ${state.studyFilter === "latest" ? "active" : ""}" data-filter="latest" type="button">Latest Readout (${counts.latest})</button>
          <button class="filter-btn ${state.studyFilter === "extracted" ? "active" : ""}" data-filter="extracted" type="button">Extracted (${counts.extracted})</button>
          <button class="filter-btn ${state.studyFilter === "paywalled" ? "active" : ""}" data-filter="paywalled" type="button">Paywalled (${counts.paywalled})</button>
          <button class="filter-btn ${state.studyFilter === "queued" ? "active" : ""}" data-filter="queued" type="button">Queued (${counts.queued})</button>
          ${counts.pending > 0 ? `<button class="filter-btn ${state.studyFilter === "pending" ? "active" : ""}" data-filter="pending" type="button">Pending Screening (${counts.pending})</button>` : ""}
          ${counts.failed > 0 ? `<button class="filter-btn ${state.studyFilter === "failed" ? "active" : ""}" data-filter="failed" type="button">Failed (${counts.failed})</button>` : ""}
          <button class="filter-btn ${state.studyFilter === "screened_out" ? "active" : ""}" data-filter="screened_out" type="button">Screened Out (${counts.screened_out})</button>
        </div>
        <input id="studySearchInput" type="text" value="${esc(state.studySearch)}" placeholder="Filter by trial, NCT, title…" style="max-width:240px;" />
      </div>

      ${renderStudiesTable(w.id, rows)}
    </div>
  `;

  // Bind workspace buttons
  card.querySelectorAll(".filter-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.studyFilter = b.dataset.filter;
      renderActiveWatch();
    });
  });

  const searchEl = document.getElementById("studySearchInput");
  if (searchEl) {
    searchEl.addEventListener("input", (e) => {
      state.studySearch = e.target.value;
      renderActiveWatch();
      const refreshed = document.getElementById("studySearchInput");
      if (refreshed) {
        refreshed.focus();
        refreshed.setSelectionRange(refreshed.value.length, refreshed.value.length);
      }
    });
  }

  document.getElementById("btnResumeScreening")?.addEventListener("click", () => runWatchAction(w.id, "resume"));
  document.getElementById("btnRunWatch")?.addEventListener("click", () => runWatchAction(w.id, "run"));
  document.getElementById("btnExtractQueued")?.addEventListener("click", () => runWatchAction(w.id, "extract"));
  document.getElementById("btnFallbackCtgov")?.addEventListener("click", () => runWatchAction(w.id, "fallback"));
  document.getElementById("btnUploadWatchPdf")?.addEventListener("click", () => triggerPdfUpload(w.id, null));
  document.getElementById("btnResetWatch")?.addEventListener("click", () => resetWatch(w.id));
  document.getElementById("btnDeleteWatch")?.addEventListener("click", () => deleteWatch(w.id));
  document.getElementById("btnSaveWatchPrompts")?.addEventListener("click", async () => {
    const searchVal = document.getElementById("editSearchPrompt").value.trim() || null;
    const extractVal = document.getElementById("editExtractPrompt").value.trim() || null;
    const judgeList = [
      ...new Set(
        [...card.querySelectorAll(".edit-judge-slot")]
          .map((sel) => sel.value.trim())
          .filter(Boolean)
      ),
    ];
    const consensusVal = document.getElementById("editConsensus")?.value || "majority";
    const targetRaw = document.getElementById("editTargetRelevant")?.value || "";
    const targetVal = targetRaw ? Number(targetRaw) : null;
    try {
      await apiJson(`/v1/watches/${w.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          screening_models: judgeList,
          screening_consensus: consensusVal,
          target_relevant_count: targetVal,
          search_instructions: searchVal,
          extraction_question: extractVal,
        }),
      });
      showBanner("Saved judges & prompts. Click <strong>Resume Screening</strong> (or <strong>Extract Queued</strong>) to continue with the updated models.", "ok");
      await loadWatches(w.id);
    } catch (err) {
      showBanner(`Failed to save settings: ${esc(err.message)}`, "danger");
    }
  });

  card.querySelectorAll("[data-inspect-study]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rec = state.activeStudies.find((s) => s.id === btn.dataset.inspectStudy);
      if (rec) openStudyDrawer(rec);
    });
  });
  card.querySelectorAll("[data-upload-study]").forEach((btn) => {
    btn.addEventListener("click", () => triggerPdfUpload(w.id, btn.dataset.uploadStudy));
  });
  card.querySelectorAll("[data-set-study-status]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const studyId = btn.dataset.studyId;
      const nextStatus = btn.dataset.setStudyStatus;
      try {
        await apiJson(`/v1/watches/${w.id}/studies/${studyId}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            status: nextStatus,
            rejection_reason: nextStatus === "screened_out" ? "Manually dismissed as false positive" : null,
          }),
        });
        await loadWatchStudies(w.id);
      } catch (err) {
        showBanner(`Could not update study status: ${esc(err.message)}`, "danger");
      }
    });
  });
}

function renderStudiesTable(watchId, rows) {
  if (!rows.length) {
    return `<div class="empty-state">No studies match this filter yet. Click <strong>Discover &amp; Screen</strong> to search PubMed, Europe PMC, and ClinicalTrials.gov.</div>`;
  }
  const bodyHtml = rows
    .map((it) => {
      const nctLink = it.nct_id
        ? `<a class="study-link" href="https://clinicaltrials.gov/study/${esc(it.nct_id)}" target="_blank" rel="noopener">${esc(it.nct_id)}</a>`
        : "";
      const readoutBadges = [];
      if (it.is_latest_readout === true && it.status !== "screened_out") {
        readoutBadges.push(`<span class="pill latest">LATEST</span>`);
      }
      if (it.readout_type && it.readout_type !== "unspecified") {
        readoutBadges.push(`<span class="pill">${esc(it.readout_type.replaceAll("_", " "))}</span>`);
      }

      const screenBadges = [];
      if (it.tfidf_score !== null && it.tfidf_score !== undefined) {
        screenBadges.push(`<span class="pill num">tfidf ${Number(it.tfidf_score).toFixed(2)}</span>`);
      }
      if (it.judge_votes && it.judge_votes.length) {
        const yesN = it.judge_votes.filter((v) => v.is_relevant).length;
        const cls = yesN > 0 ? "ok" : "";
        screenBadges.push(`<span class="pill ${cls}">judges ${yesN}/${it.judge_votes.length}</span>`);
      }

      const actions = [];
      if (it.study) {
        actions.push(`<button class="btn btn-sm btn-primary" data-inspect-study="${esc(it.id)}" type="button">View Data</button>`);
      }
      if (it.status === "queued_abstract_only" || it.status === "queued_for_extraction" || it.status === "failed") {
        actions.push(`<button class="btn btn-sm" data-upload-study="${esc(it.id)}" type="button">Upload PDF</button>`);
      }
      if (it.pdf_path) {
        actions.push(`<a class="btn btn-sm" href="/v1/watches/${esc(watchId)}/studies/${esc(it.id)}/pdf" target="_blank">PDF</a>`);
      }
      if (it.url && it.url.startsWith("http")) {
        actions.push(`<a class="btn btn-sm" href="${esc(it.url)}" target="_blank" rel="noopener">Link</a>`);
      }
      if (it.status === "screened_out") {
        actions.push(`<button class="btn btn-sm" data-study-id="${esc(it.id)}" data-set-study-status="queued_for_extraction" type="button" title="Move back to Queued">Restore</button>`);
      } else {
        actions.push(`<button class="btn btn-sm btn-danger" data-study-id="${esc(it.id)}" data-set-study-status="screened_out" type="button" title="Dismiss as false positive (excludes from exports)">Dismiss</button>`);
      }

      const extraNote = it.rejection_reason
        ? `<div class="study-sub" style="margin-top:4px;color:var(--text-muted)">${esc(it.rejection_reason)}</div>`
        : it.error_message
        ? `<div class="study-sub" style="margin-top:4px;color:var(--danger)">${esc(it.error_message)}</div>`
        : it.warnings && it.warnings.length
        ? `<div class="study-sub" style="margin-top:4px;color:var(--warning)">${esc(it.warnings[0])}${it.warnings.length > 1 ? ` (+${it.warnings.length - 1} more)` : ""}</div>`
        : "";

      return `
        <tr>
          <td style="min-width:170px;">
            <div class="study-title">${esc(it.trial_name || it.external_id)}</div>
            <div class="study-sub">${nctLink || esc(it.source)}</div>
            <div class="badge-row">${readoutBadges.join("")}</div>
            ${it.readout_label ? `<div class="study-sub" style="margin-top:4px;">${esc(it.readout_label)}</div>` : ""}
          </td>
          <td style="min-width:290px;">
            <div class="study-title">${esc(it.title || "(untitled)")}</div>
            <div class="study-sub">${esc(it.journal || it.source)} · ${esc(it.pub_date || "")}</div>
            ${extraNote}
          </td>
          <td style="min-width:130px;">
            <span class="pill ${esc(it.status)}">${esc(statusLabel(it.status))}</span>
            <div class="badge-row">${screenBadges.join("")}</div>
          </td>
          <td style="min-width:140px;">
            <div class="btn-group">${actions.join("")}</div>
          </td>
        </tr>
      `;
    })
    .join("");

  return `
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Trial &amp; Readout</th>
            <th>Publication</th>
            <th>Status &amp; Screening</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>${bodyHtml}</tbody>
      </table>
    </div>
  `;
}

async function pollJobUntilDone(watchId, jobId) {
  while (true) {
    await new Promise((resolve) => setTimeout(resolve, 1200));
    const job = await apiJson(`/v1/jobs/${jobId}`);
    if (state.activeWatchId === watchId) {
      state.activeProgress = {
        watch_id: watchId,
        running: job.status === "queued" || job.status === "running",
        operation: job.operation,
        phase: job.phase,
        current_step: job.current_step,
        total_steps: job.total_steps,
        current_item: job.current_item,
        started_at: job.started_at,
        updated_at: job.updated_at,
        logs: job.logs || [],
      };
      updateProgressPanelInPlace(state.activeProgress);
    }
    if (job.status === "completed" || job.status === "cancelled") {
      return job;
    }
    if (job.status === "failed") {
      throw new Error(job.error_message || "Background watch job failed");
    }
  }
}

async function runWatchAction(watchId, mode) {
  const labels = {
    run: "Discovering studies & running judge panel in background worker…",
    resume: "Resuming paused screening from saved judge checkpoints…",
    extract: "Extracting queued & previously failed trials in background worker…",
    fallback: "Checking ClinicalTrials.gov resultsSection for paywalled trials with NCT IDs…",
  };
  showBanner(`<span class="spinner"></span> ${labels[mode]}`, "info", true);
  setWatchButtonsDisabled(true);
  startProgressPolling(watchId);
  try {
    let url = `/v1/watches/${watchId}/run`;
    if (mode === "resume") {
      url = `/v1/watches/${watchId}/run?resume_only=true`;
    } else if (mode === "extract") {
      url = `/v1/watches/${watchId}/extract?fallback_to_ctgov=true`;
    } else if (mode === "fallback") {
      url = `/v1/watches/${watchId}/extract?include_abstract_only=true&fallback_to_ctgov=true&latest_only=true`;
    }
    const accepted = await apiJson(url, { method: "POST" });
    let res = accepted;
    if (accepted.job_id) {
      const finishedJob = await pollJobUntilDone(watchId, accepted.job_id);
      res = finishedJob.result || {
        extracted_count: 0,
        queued_for_extraction_count: 0,
        queued_abstract_only_count: 0,
        screened_out_count: 0,
        failed_count: 0,
        pending_screening_count: 0,
        source_errors: [],
      };
    }
    const pendingPart = res.pending_screening_count ? `, ${res.pending_screening_count} paused pending screening` : "";
    const summary = `Done: ${res.extracted_count} extracted, ${res.queued_for_extraction_count} queued, ${res.queued_abstract_only_count} paywalled, ${res.screened_out_count || 0} false positives blocked, ${res.failed_count} failed${pendingPart}.`;
    const warnTxt = res.source_errors && res.source_errors.length ? ` Warnings: ${res.source_errors.join("; ")}` : "";
    showBanner(`${esc(summary)}${esc(warnTxt)}`, res.failed_count > 0 || res.pending_screening_count > 0 ? "warn" : "ok");
    await loadWatchStudies(watchId);
  } catch (err) {
    showBanner(`Watch action failed: ${esc(err.message)}`, "danger", true);
  } finally {
    stopProgressPolling();
    setWatchButtonsDisabled(false);
  }
}

function setWatchButtonsDisabled(disabled) {
  ["btnResumeScreening", "btnRunWatch", "btnExtractQueued", "btnFallbackCtgov", "btnUploadWatchPdf", "btnResetWatch"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = disabled;
  });
}

function triggerPdfUpload(watchId, studyId) {
  state.uploadTarget = { watchId, studyId };
  const input = document.getElementById("rowPdfUploadInput");
  input.value = "";
  input.click();
}

async function handleRowPdfSelected(file) {
  const { watchId, studyId } = state.uploadTarget;
  if (!watchId || !file) return;
  showBanner(`<span class="spinner"></span> Extracting uploaded PDF <strong>${esc(file.name)}</strong>…`, "info", true);
  try {
    const fd = new FormData();
    fd.append("file", file);
    if (studyId) fd.append("target_study_id", studyId);
    const rec = await apiJson(`/v1/watches/${watchId}/upload-pdf`, { method: "POST", body: fd });
    showBanner(`Extracted <strong>${esc(rec.trial_name || file.name)}</strong> and merged it into this watch.`, "ok");
    await loadWatchStudies(watchId);
    openStudyDrawer(rec);
  } catch (err) {
    showBanner(`PDF upload failed: ${esc(err.message)}`, "danger", true);
  }
}

async function resetWatch(watchId) {
  const nowMs = Date.now();
  const armed =
    state.armedAction &&
    state.armedAction.watchId === watchId &&
    state.armedAction.type === "reset" &&
    state.armedAction.expiresAt > nowMs;

  if (!armed) {
    state.armedAction = { watchId, type: "reset", expiresAt: nowMs + 8000 };
    showBanner("Click <strong>Confirm Reset?</strong> again within 8 seconds to clear discovered history for this watch.", "warn");
    renderActiveWatch();
    setTimeout(() => {
      if (state.armedAction && state.armedAction.expiresAt <= Date.now()) {
        state.armedAction = null;
        renderActiveWatch();
      }
    }, 8100);
    return;
  }

  state.armedAction = null;
  stopProgressPolling();
  try {
    if (state.activeProgress?.running) {
      await fetch(`/v1/watches/${watchId}/cancel`, { method: "POST" }).catch(() => {});
    }
    const res = await apiJson(`/v1/watches/${watchId}/studies`, { method: "DELETE" });
    state.activeProgress = null;
    showBanner(`Cleared ${res.cleared_count} study record(s).`, "ok");
    await loadWatchStudies(watchId);
  } catch (err) {
    showBanner(`Reset failed: ${esc(err.message)}`, "danger", true);
    renderActiveWatch();
  }
}

async function deleteWatch(watchId) {
  const nowMs = Date.now();
  const armed =
    state.armedAction &&
    state.armedAction.watchId === watchId &&
    state.armedAction.type === "delete" &&
    state.armedAction.expiresAt > nowMs;

  if (!armed) {
    state.armedAction = { watchId, type: "delete", expiresAt: nowMs + 8000 };
    showBanner("Click <strong>Confirm Delete?</strong> again within 8 seconds to permanently delete this watch.", "warn");
    renderActiveWatch();
    setTimeout(() => {
      if (state.armedAction && state.armedAction.expiresAt <= Date.now()) {
        state.armedAction = null;
        renderActiveWatch();
      }
    }, 8100);
    return;
  }

  state.armedAction = null;
  stopProgressPolling();
  try {
    if (state.activeProgress?.running) {
      await fetch(`/v1/watches/${watchId}/cancel`, { method: "POST" }).catch(() => {});
    }
    await apiJson(`/v1/watches/${watchId}`, { method: "DELETE" });
    state.activeWatchId = null;
    state.activeStudies = [];
    state.activeProgress = null;
    showBanner("Watch deleted.", "ok");
    await loadWatches();
  } catch (err) {
    showBanner(`Delete failed: ${esc(err.message)}`, "danger", true);
    renderActiveWatch();
  }
}

// ---------------------------------------------------------------------------
// Study Detail Drawer (renders multi-arm baseline, endpoints, HRs, AEs)
// ---------------------------------------------------------------------------

function renderStudyTablesHtml(study, warnings = []) {
  const meta = study.metadata || {};
  const cohorts = study.cohorts || [];
  const customCovKeys = [];
  const customEpKeys = [];
  for (const c of cohorts) {
    for (const k of Object.keys(c.custom_covariates || {})) {
      if (!customCovKeys.includes(k)) customCovKeys.push(k);
    }
    for (const k of Object.keys(c.custom_endpoints || {})) {
      if (!customEpKeys.includes(k)) customEpKeys.push(k);
    }
  }

  const metaHtml = `
    <div class="stats-row">
      <div class="stat-box"><div class="stat-val" style="font-size:15px;">${esc(study.drug_name || "—")}</div><div class="stat-lbl">Drug / Regimen</div></div>
      <div class="stat-box"><div class="stat-val" style="font-size:15px;">${esc(meta.phase || study.phase || "—")}</div><div class="stat-lbl">Phase</div></div>
      <div class="stat-box"><div class="stat-val" style="font-size:15px;">${esc(meta.nct_id || "—")}</div><div class="stat-lbl">NCT ID</div></div>
      <div class="stat-box"><div class="stat-val" style="font-size:15px;">${esc(meta.readout_type || "—")}</div><div class="stat-lbl">Readout Type</div></div>
      <div class="stat-box"><div class="stat-val" style="font-size:15px;">${esc(meta.data_cutoff_date || meta.publication_year || "—")}</div><div class="stat-lbl">Cutoff / Year</div></div>
    </div>
    ${meta.readout_label ? `<div class="study-sub" style="margin-bottom:10px;"><strong>Readout:</strong> ${esc(meta.readout_label)} · <strong>Design:</strong> ${esc(meta.study_design || "—")} · <strong>Line:</strong> ${esc(meta.line_of_therapy || "—")}</div>` : ""}
    ${warnings && warnings.length ? `<div class="banner warn"><div><strong>Notes &amp; Warnings:</strong><br/>${warnings.map((w) => `• ${esc(w)}`).join("<br/>")}</div></div>` : ""}
  `;

  // Efficacy table
  const effRows = cohorts
    .map((c) => {
      const ep = c.endpoints || {};
      const customCells = customEpKeys
        .map((k) => `<td class="num">${esc(fmtMetric((c.custom_endpoints || {})[k], (c.custom_endpoints || {})[k]?.unit ? ` ${(c.custom_endpoints || {})[k].unit}` : ""))}</td>`)
        .join("");
      return `
        <tr>
          <td><strong>${esc(c.arm_name)}</strong>${c.is_subgroup ? ` <span class="pill">Subgroup</span>` : ""}<div class="study-sub">${esc(c.population)} · ${esc(c.assessment_type)}</div></td>
          <td class="num">${esc(fmtVal(c.covariates?.n_enrolled))}</td>
          <td class="num">${esc(fmtVal(ep.median_followup_months, " mo"))}</td>
          <td class="num">${esc(fmtMetric(ep.orr_pct, "%"))}</td>
          <td class="num">${esc(fmtMetric(ep.median_pfs_months, " mo"))}</td>
          <td class="num">${esc(fmtHr(ep.pfs_hr))}</td>
          <td class="num">${esc(fmtMetric(ep.median_os_months, " mo"))}</td>
          <td class="num">${esc(fmtHr(ep.os_hr))}</td>
          ${customCells}
        </tr>
      `;
    })
    .join("");

  const effHtml = `
    <div class="section-heading">Efficacy Endpoints &amp; Hazard Ratios</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Arm / Cohort</th><th>N</th><th>Follow-up</th><th>ORR</th><th>Median PFS</th><th>PFS HR</th><th>Median OS</th><th>OS HR</th>
            ${customEpKeys.map((k) => `<th>${esc(k)}</th>`).join("")}
          </tr>
        </thead>
        <tbody>${effRows || `<tr><td colspan="8" class="empty-state">No efficacy rows extracted.</td></tr>`}</tbody>
      </table>
    </div>
  `;

  // Baseline covariates table (primary arms + any subgroup that has extracted Table 1 covariates)
  const hasBaselineDetails = (c) => {
    const cv = c.covariates || {};
    if (
      cv.median_age_years != null ||
      cv.pct_age_gte_65 != null ||
      cv.pct_female != null ||
      cv.pct_male != null ||
      cv.pct_ecog_0 != null ||
      cv.pct_ecog_1 != null ||
      cv.pct_ecog_0_1 != null ||
      cv.pct_ecog_2_plus != null ||
      cv.pct_white != null ||
      cv.pct_asian != null
    ) {
      return true;
    }
    return Object.values(c.custom_covariates || {}).some((item) => item && item.value != null);
  };

  const baseRows = cohorts
    .filter((c) => !c.is_subgroup || hasBaselineDetails(c))
    .map((c) => {
      const cv = c.covariates || {};
      const ageBase = fmtVal(cv.median_age_years, " yr");
      const ageDisplay =
        cv.median_age_years != null && cv.age_iqr_low != null && cv.age_iqr_high != null
          ? `${ageBase} (${cv.age_iqr_low}–${cv.age_iqr_high})`
          : ageBase;
      const ecogParts = [];
      if (cv.pct_ecog_0 != null || cv.pct_ecog_1 != null) {
        ecogParts.push(`0: ${fmtVal(cv.pct_ecog_0, "%")} / 1: ${fmtVal(cv.pct_ecog_1, "%")}`);
      } else if (cv.pct_ecog_0_1 != null) {
        ecogParts.push(`0–1: ${cv.pct_ecog_0_1}%`);
      }
      if (cv.pct_ecog_2_plus != null) {
        ecogParts.push(`≥2: ${cv.pct_ecog_2_plus}%`);
      }
      const ecog = ecogParts.length ? ecogParts.join(" / ") : "—";
      const customCells = customCovKeys
        .map((k) => {
          const item = (c.custom_covariates || {})[k];
          const suffix = item && item.unit === "%" ? "%" : "";
          return `<td class="num">${esc(fmtVal(item?.value, suffix))}</td>`;
        })
        .join("");
      return `
        <tr>
          <td><strong>${esc(c.arm_name)}</strong>${c.is_subgroup ? ` <span class="pill">Subgroup</span>` : ""}</td>
          <td class="num">${esc(fmtVal(cv.n_enrolled))}</td>
          <td class="num">${esc(ageDisplay)}</td>
          <td class="num">${esc(fmtVal(cv.pct_age_gte_65, "%"))}</td>
          <td class="num">${esc(fmtVal(cv.pct_female, "%"))}</td>
          <td class="num">${esc(ecog)}</td>
          ${customCells}
        </tr>
      `;
    })
    .join("");

  const baseHtml = `
    <div class="section-heading">Baseline Characteristics</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Arm</th><th>N</th><th>Median Age</th><th>Age ≥65</th><th>Female</th><th>ECOG</th>
            ${customCovKeys.map((k) => `<th>${esc(k)}</th>`).join("")}
          </tr>
        </thead>
        <tbody>${baseRows || `<tr><td colspan="6" class="empty-state">No baseline rows extracted.</td></tr>`}</tbody>
      </table>
    </div>
  `;

  // Adverse events table
  const aeRows = [];
  for (const c of cohorts) {
    if (!c.safety || !c.safety.events || !c.safety.events.length) continue;
    for (const ev of c.safety.events.slice(0, 30)) {
      aeRows.push(`
        <tr>
          <td>${esc(c.arm_name)}</td>
          <td><strong>${esc(ev.term)}</strong></td>
          <td class="num">${esc(fmtVal(ev.pct_any_grade, "%"))}</td>
          <td class="num">${esc(fmtVal(ev.pct_grade_3_4, "%"))}</td>
        </tr>
      `);
    }
  }
  const aeHtml = aeRows.length
    ? `
      <div class="section-heading">Adverse Events (Top Extracted Terms)</div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Arm</th><th>Term</th><th>Any Grade</th><th>Grade 3–4</th></tr></thead>
          <tbody>${aeRows.join("")}</tbody>
        </table>
      </div>
    `
    : "";

  return metaHtml + effHtml + baseHtml + aeHtml;
}

function openStudyDrawer(rec, updatedBadge = false) {
  document.getElementById("drawerTitle").textContent = rec.trial_name || rec.title || rec.external_id;
  document.getElementById("drawerSub").textContent = `${rec.journal || rec.source} · ${rec.pub_date || ""} · ${rec.nct_id || rec.external_id}`;
  const body = document.getElementById("drawerBody");
  if (rec.study) {
    body.innerHTML = `
      ${updatedBadge ? `<div class="banner ok" style="margin-bottom:12px;"><span>Extraction updated with your feedback and saved to this watch.</span></div>` : ""}
      ${renderStudyTablesHtml(rec.study, rec.warnings || [])}
      <div class="section-heading">Need a Correction? (Human-in-the-Loop Retry)</div>
      <div class="btn-group">
        <input id="drawerFeedbackInput" type="text" placeholder="e.g., Fix median OS or extract HR+ subgroup PFS from Figure 2" style="flex:1;min-width:240px;" />
        <button id="btnDrawerRetryFeedback" class="btn btn-accent btn-sm" type="button">Re-run with Feedback</button>
      </div>
      <div id="drawerFeedbackStatus" class="study-sub" style="margin-top:8px;"></div>
    `;
    const inp = document.getElementById("drawerFeedbackInput");
    const btn = document.getElementById("btnDrawerRetryFeedback");
    const statusEl = document.getElementById("drawerFeedbackStatus");
    const submitDrawerRetry = async () => {
      const feedback = (inp?.value || "").trim();
      if (!feedback) {
        if (statusEl) statusEl.innerHTML = `<span style="color:var(--warning)">Enter what you want corrected or added first.</span>`;
        inp?.focus();
        return;
      }
      if (btn) {
        btn.disabled = true;
        btn.textContent = "Re-running…";
      }
      if (inp) inp.disabled = true;
      if (statusEl) {
        statusEl.innerHTML = `<span class="spinner"></span> Re-running extraction with your feedback (retrieving relevant sections &amp; re-extracting)…`;
      }
      try {
        const updatedRec = await apiJson(`/v1/watches/${rec.watch_id}/studies/${rec.id}/review`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            approved: false,
            feedback,
            retry_targets: ["metadata", "baseline", "endpoints", "ae"],
          }),
        });
        await loadWatchStudies(rec.watch_id);
        openStudyDrawer(updatedRec, true);
      } catch (err) {
        if (statusEl) statusEl.innerHTML = `<span style="color:var(--danger)">Retry failed: ${esc(err.message)}</span>`;
        if (btn) {
          btn.disabled = false;
          btn.textContent = "Re-run with Feedback";
        }
        if (inp) inp.disabled = false;
      }
    };
    btn?.addEventListener("click", submitDrawerRetry);
    inp?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        submitDrawerRetry();
      }
    });
  } else {
    body.innerHTML = `<div class="empty-state">This study has not been extracted yet.</div>`;
  }
  document.getElementById("studyDrawerBackdrop").classList.add("open");
}

function closeStudyDrawer() {
  document.getElementById("studyDrawerBackdrop").classList.remove("open");
}

// ---------------------------------------------------------------------------
// Quick PDF Extractor Tab
// ---------------------------------------------------------------------------

function addSelectedPdfFiles(files) {
  const existingKeys = new Set(
    state.selectedPdfFiles.map((f) => `${f.name}|${f.size}|${f.lastModified}`)
  );
  const uniqueNew = files.filter((f) => {
    const key = `${f.name}|${f.size}|${f.lastModified}`;
    if (existingKeys.has(key)) return false;
    existingKeys.add(key);
    return true;
  });
  if (uniqueNew.length) {
    state.selectedPdfFiles = [...state.selectedPdfFiles, ...uniqueNew];
    renderSelectedFiles();
  }
}

function renderSelectedFiles() {
  const host = document.getElementById("selectedFilesList");
  const btn = document.getElementById("btnRunPdfExtract");
  if (!state.selectedPdfFiles.length) {
    host.innerHTML = "";
    btn.disabled = true;
    return;
  }
  btn.disabled = false;
  host.innerHTML = state.selectedPdfFiles
    .map(
      (f, idx) => `
        <span class="pill info pill-file">
          <span>${esc(f.name)} (${Math.max(1, Math.round(f.size / 1024))} KB)</span>
          <button
            type="button"
            class="pill-remove"
            data-remove-pdf-idx="${idx}"
            aria-label="Remove ${esc(f.name)}"
            title="Remove from queue"
          >&times;</button>
        </span>
      `
    )
    .join("");

  host.querySelectorAll("[data-remove-pdf-idx]").forEach((rmBtn) => {
    rmBtn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      const idx = Number(rmBtn.dataset.removePdfIdx);
      if (!Number.isNaN(idx) && idx >= 0 && idx < state.selectedPdfFiles.length) {
        state.selectedPdfFiles = state.selectedPdfFiles.filter((_, i) => i !== idx);
        renderSelectedFiles();
      }
    });
  });
}

async function runPdfExtractions() {
  if (!state.selectedPdfFiles.length) return;
  const host = document.getElementById("pdfResultsContainer");
  const question = document.getElementById("pdfQuestion").value.trim();
  const autoPlan = document.getElementById("pdfAutoPlan").checked;
  const includeAe = document.getElementById("pdfIncludeAe").checked;
  const gapFill = document.getElementById("pdfGapFill").checked;

  const btn = document.getElementById("btnRunPdfExtract");
  btn.disabled = true;
  host.innerHTML = "";

  for (let i = 0; i < state.selectedPdfFiles.length; i++) {
    const file = state.selectedPdfFiles[i];
    const cardId = `pdf-res-${i}`;
    host.insertAdjacentHTML(
      "beforeend",
      `
        <div id="${cardId}" class="card" style="margin-bottom:18px;">
          <div class="card-header">
            <h3 class="card-title">${esc(file.name)}</h3>
            <span class="pill info"><span class="spinner"></span> Extracting (${i + 1}/${state.selectedPdfFiles.length})…</span>
          </div>
          <div class="card-body"><div class="study-sub">Running OCR and structured extraction (usually ~1–2 min per paper)…</div></div>
        </div>
      `
    );

    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("include_ae", String(includeAe));
      fd.append("auto_plan", String(question ? false : autoPlan));
      fd.append("enable_gap_fill", String(gapFill));
      if (question) fd.append("question", question);

      const res = await apiJson("/v1/extract/study/start", { method: "POST", body: fd });
      renderPdfResultCard(cardId, file.name, res);
    } catch (err) {
      document.getElementById(cardId).innerHTML = `
        <div class="card-header">
          <h3 class="card-title">${esc(file.name)}</h3>
          <span class="pill failed">Failed</span>
        </div>
        <div class="card-body"><div class="banner danger">${esc(err.message)}</div></div>
      `;
    }
  }
  btn.disabled = false;
}

function renderPdfResultCard(cardId, filename, res, updatedBadge = false) {
  const card = document.getElementById(cardId);
  const tid = res.thread_id;
  const indKey = res.study?.triage?.indication_key || res.study?.plan?.indication_key;

  card.innerHTML = `
    <div class="card-header">
      <div>
        <h3 class="card-title">${esc(res.study?.metadata?.trial_name || filename)} ${updatedBadge ? `<span class="pill ok" style="margin-left:6px;">Updated with feedback</span>` : ""}</h3>
        <div class="study-sub">${esc(filename)}${indKey ? ` · Indication bucket: <strong>${esc(indKey)}</strong>` : ""}</div>
      </div>
      <div class="btn-group">
        <button class="btn btn-primary btn-sm" data-export-fmt="xlsx" type="button">Approve &amp; Download Excel</button>
        <button class="btn btn-sm" data-export-fmt="csv" type="button">Download CSV</button>
      </div>
    </div>
    <div class="card-body">
      ${renderStudyTablesHtml(res.study, res.warnings || [])}
      <div class="section-heading">Need a Correction? (Human-in-the-Loop Retry)</div>
      <div class="btn-group">
        <input type="text" class="feedback-input" placeholder="e.g., Also extract the HR-positive subgroup median PFS from Figure 2" style="flex:1;min-width:260px;" />
        <button class="btn btn-accent btn-sm btn-retry-feedback" type="button">Re-run with Feedback</button>
      </div>
      <div class="feedback-status study-sub" style="margin-top:8px;"></div>
    </div>
  `;

  card.querySelectorAll("[data-export-fmt]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const fmt = btn.dataset.exportFmt;
      btn.disabled = true;
      try {
        const resp = await fetch(`/v1/extract/study/${tid}/review`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ approved: true, export_format: fmt }),
        });
        if (!resp.ok) throw new Error(await resp.text());
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${filename.replace(/\.pdf$/i, "")}.${fmt}`;
        a.click();
        URL.revokeObjectURL(url);
      } catch (err) {
        showBanner(`Export failed: ${esc(err.message)}`, "danger");
      } finally {
        btn.disabled = false;
      }
    });
  });

  const feedbackInput = card.querySelector(".feedback-input");
  const retryBtn = card.querySelector(".btn-retry-feedback");
  const statusEl = card.querySelector(".feedback-status");

  const runFeedbackRetry = async () => {
    const feedback = (feedbackInput?.value || "").trim();
    if (!feedback) {
      if (statusEl) {
        statusEl.innerHTML = `<span style="color:var(--warning)">Enter what you want corrected or added before clicking Re-run with Feedback.</span>`;
      }
      feedbackInput?.focus();
      return;
    }
    if (retryBtn) {
      retryBtn.disabled = true;
      retryBtn.textContent = "Re-running…";
    }
    if (feedbackInput) feedbackInput.disabled = true;
    if (statusEl) {
      statusEl.innerHTML = `<span class="spinner"></span> Re-running extraction with your feedback (searching relevant sections &amp; re-extracting)…`;
    }
    showBanner(`<span class="spinner"></span> Re-running extraction with your feedback…`, "info", true);
    try {
      const updated = await apiJson(`/v1/extract/study/${tid}/review`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          approved: false,
          feedback,
          retry_targets: ["metadata", "baseline", "endpoints", "ae"],
        }),
      });
      renderPdfResultCard(cardId, filename, updated, true);
      showBanner("Extraction updated with your feedback.", "ok");
    } catch (err) {
      if (statusEl) {
        statusEl.innerHTML = `<span style="color:var(--danger)">Retry failed: ${esc(err.message)}</span>`;
      }
      showBanner(`Retry failed: ${esc(err.message)}`, "danger", true);
      if (retryBtn) {
        retryBtn.disabled = false;
        retryBtn.textContent = "Re-run with Feedback";
      }
      if (feedbackInput) feedbackInput.disabled = false;
    }
  };

  retryBtn?.addEventListener("click", runFeedbackRetry);
  feedbackInput?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      runFeedbackRetry();
    }
  });
}

// ---------------------------------------------------------------------------
// Saved Indication Plans Tab
// ---------------------------------------------------------------------------

async function loadPlans() {
  const host = document.getElementById("plansContainer");
  try {
    const data = await apiJson("/v1/plans");
    const planMap = data && typeof data.plans === "object" && !Array.isArray(data.plans) ? data.plans : (data || {});
    const entries = Object.entries(planMap);
    if (!entries.length) {
      host.innerHTML = `<div class="empty-state">No cached indication plans yet. Extract a PDF with Auto-Plan enabled to generate one.</div>`;
      return;
    }
    host.innerHTML = entries
      .map(([key, plan]) => {
        const covs = (plan.custom_covariates || []).map((f) => `<span class="pill">${esc(f.label || f.name)}</span>`).join("");
        const eps = (plan.custom_endpoints || []).map((f) => `<span class="pill info">${esc(f.label || f.name)}</span>`).join("");
        const aes = (plan.aes_of_interest || []).map((a) => `<span class="pill warn">${esc(a)}</span>`).join("");
        return `
          <div class="card">
            <div class="card-header">
              <div>
                <h3 class="card-title">${esc(key)}</h3>
                <div class="study-sub">${esc(plan.indication_context || "")}</div>
              </div>
              <button class="btn btn-sm btn-danger" data-del-plan="${esc(key)}" type="button">Clear</button>
            </div>
            <div class="card-body">
              <div class="study-sub" style="margin-bottom:8px;">${esc(plan.question || "")}</div>
              <div class="section-heading" style="margin-top:8px;">Custom Covariates</div>
              <div class="badge-row">${covs || `<span class="study-sub">None</span>`}</div>
              <div class="section-heading">Custom Endpoints</div>
              <div class="badge-row">${eps || `<span class="study-sub">None</span>`}</div>
              <div class="section-heading">AEs of Interest</div>
              <div class="badge-row">${aes || `<span class="study-sub">None</span>`}</div>
            </div>
          </div>
        `;
      })
      .join("");

    host.querySelectorAll("[data-del-plan]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await apiJson(`/v1/plans/${encodeURIComponent(btn.dataset.delPlan)}`, { method: "DELETE" });
        await loadPlans();
      });
    });
  } catch (err) {
    host.innerHTML = `<div class="banner danger">Failed to load plans: ${esc(err.message)}</div>`;
  }
}

// ---------------------------------------------------------------------------
// Init & Event Wiring
// ---------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  // Tab switching
  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      document.getElementById(`tab-${tab.dataset.tab}`).classList.add("active");
      if (tab.dataset.tab === "plans") loadPlans();
    });
  });

  // Create watch form toggle
  document.getElementById("btnShowCreateWatch").addEventListener("click", () => {
    document.getElementById("activeWatchCard").style.display = "none";
    document.getElementById("createWatchCard").style.display = "block";
  });
  document.getElementById("btnCancelCreateWatch").addEventListener("click", () => {
    document.getElementById("createWatchCard").style.display = "none";
    document.getElementById("activeWatchCard").style.display = "block";
  });

  document.getElementById("createWatchForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const sources = [...document.querySelectorAll('input[name="wSources"]:checked')].map((el) => el.value);
    if (!sources.length) {
      showBanner("Select at least one literature or trial source.", "warn");
      return;
    }
    const judgeModels = [
      ...new Set(
        [...document.querySelectorAll('select[name="wJudgeSlot"]')]
          .map((el) => el.value.trim())
          .filter(Boolean)
      ),
    ];
    const payload = {
      name: document.getElementById("wName").value.trim(),
      indication: document.getElementById("wIndication").value.trim(),
      search_instructions: document.getElementById("wSearchInstructions").value.trim() || null,
      extraction_question: document.getElementById("wExtractionQuestion").value.trim() || null,
      sources,
      start_date: document.getElementById("wStartDate").value || null,
      end_date: document.getElementById("wEndDate").value || null,
      max_results_per_source: Number(document.getElementById("wMaxResults").value || 25),
      target_relevant_count: document.getElementById("wTargetRelevant")?.value
        ? Number(document.getElementById("wTargetRelevant").value)
        : null,
      readout_policy: document.getElementById("wReadoutPolicy").value,
      screening_models: judgeModels,
      screening_consensus: document.getElementById("wConsensus").value,
      auto_extract: !document.getElementById("wDigestOnly").checked,
      open_access_only: document.getElementById("wOpenAccessOnly").checked,
      download_pdfs: true,
      screen_relevance: true,
      clinical_trials_only: true,
      follow_ctgov_publications: true,
    };

    const submitBtn = document.getElementById("btnSubmitWatch");
    submitBtn.disabled = true;
    showBanner(`<span class="spinner"></span> Building search queries &amp; extraction plan for <strong>${esc(payload.indication)}</strong>…`, "info", true);
    try {
      const created = await apiJson("/v1/watches", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      document.getElementById("createWatchForm").reset();
      document.getElementById("createWatchCard").style.display = "none";
      document.getElementById("activeWatchCard").style.display = "block";
      showBanner(`Created watch <strong>${esc(created.name)}</strong>. Click <strong>Discover &amp; Screen</strong> to run it!`, "ok");
      await loadWatches(created.id);
    } catch (err) {
      showBanner(`Could not create watch: ${esc(err.message)}`, "danger", true);
    } finally {
      submitBtn.disabled = false;
    }
  });

  // Top-bar model switcher & API Keys modal
  document.getElementById("activeModelSelect").addEventListener("change", (e) => {
    switchActiveModel(e.target.value);
  });
  document.getElementById("btnApiSettings").addEventListener("click", () => openApiSettingsModal(false));
  document.getElementById("btnCloseApiSettings").addEventListener("click", closeApiSettingsModal);
  document.getElementById("apiSettingsModal").addEventListener("click", (e) => {
    if (e.target.id === "apiSettingsModal") closeApiSettingsModal();
  });
  document.getElementById("apiSettingsForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const patch = {};
    const specProv = document.getElementById("apiSpecProvider").value;
    const specModel = document.getElementById("apiSpecModel").value.trim();
    const gKey = document.getElementById("apiGeminiKey").value.trim();
    const oKey = document.getElementById("apiOpenaiKey").value.trim();
    const aKey = document.getElementById("apiAnthropicKey").value.trim();
    const cUrl = document.getElementById("apiCustomBaseUrl").value.trim();
    const cKey = document.getElementById("apiCustomKey").value.trim();
    if (gKey) patch.gemini_api_key = gKey;
    if (oKey) patch.openai_api_key = oKey;
    if (aKey) patch.anthropic_api_key = aKey;
    if (cUrl) patch.custom_openai_base_url = cUrl;
    if (cKey) patch.custom_openai_api_key = cKey;
    if (specModel) {
      if (specModel.includes("/")) {
        patch.model_name = specModel;
      } else {
        const prefix = specProv === "openai_compatible" ? "custom" : specProv;
        patch.model_name = `${prefix}/${specModel}`;
      }
    } else if (state.pendingCloudModel) {
      patch.model_name = state.pendingCloudModel;
    }

    try {
      const res = await apiJson("/v1/llm-config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      document.getElementById("apiSpecModel").value = "";
      document.getElementById("apiGeminiKey").value = "";
      document.getElementById("apiOpenaiKey").value = "";
      document.getElementById("apiAnthropicKey").value = "";
      document.getElementById("apiCustomKey").value = "";
      closeApiSettingsModal();
      showBanner(`Saved settings. Active model: <strong>${esc(res.active_model_spec)}</strong>. Fetching provider models…`, "ok");
      await loadServiceInfo();
    } catch (err) {
      showBanner(`Failed to save settings: ${esc(err.message)}`, "danger");
    }
  });

  // Row PDF upload input
  document.getElementById("rowPdfUploadInput").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleRowPdfSelected(file);
  });

  // Drawer close
  document.getElementById("btnCloseDrawer").addEventListener("click", closeStudyDrawer);
  document.getElementById("studyDrawerBackdrop").addEventListener("click", (e) => {
    if (e.target.id === "studyDrawerBackdrop") closeStudyDrawer();
  });

  // Quick PDF Dropzone
  const dz = document.getElementById("pdfDropzone");
  const fileIn = document.getElementById("pdfFileInput");
  dz.addEventListener("click", (e) => {
    if (e.target.closest("[data-remove-pdf-idx], .pill-remove")) return;
    fileIn.click();
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const dropped = [...(e.dataTransfer?.files || [])].filter((f) => f.name.toLowerCase().endsWith(".pdf"));
    if (dropped.length) {
      addSelectedPdfFiles(dropped);
    }
  });
  fileIn.addEventListener("change", () => {
    const picked = [...(fileIn.files || [])];
    if (picked.length) {
      addSelectedPdfFiles(picked);
    }
    fileIn.value = "";
  });
  document.getElementById("btnClearPdfFiles").addEventListener("click", () => {
    state.selectedPdfFiles = [];
    renderSelectedFiles();
    document.getElementById("pdfResultsContainer").innerHTML = "";
  });
  document.getElementById("btnRunPdfExtract").addEventListener("click", runPdfExtractions);
  document.getElementById("btnRefreshPlans").addEventListener("click", loadPlans);

  // Boot
  loadServiceInfo();
  loadWatches();
});
