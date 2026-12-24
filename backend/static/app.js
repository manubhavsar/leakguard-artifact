// Frontend logic. No framework, no build step — fetch() against the FastAPI
// backend on the same origin. Kept in one file deliberately for a localhost
// single-user tool.

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

// ---------------- view + tab switching ----------------
$$(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    $$(".view").forEach((v) => v.classList.remove("active"));
    $(`#view-${btn.dataset.view}`).classList.add("active");
    if (btn.dataset.view === "history") loadHistory();
  });
});

$$(".input-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".input-tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    $$(".input-mode").forEach((m) => m.classList.remove("active"));
    $(`#mode-${btn.dataset.mode}`).classList.add("active");
    validateInputs();
  });
});

// ---------------- upload input ----------------
const dropzone = $("#dropzone");
const fileInput = $("#file-input");
const fileChosen = $("#file-chosen");
const fileChosenName = $("#file-chosen-name");
let chosenFile = null;

function setFile(f) {
  chosenFile = f || null;
  if (chosenFile) {
    fileChosenName.textContent = `${chosenFile.name} (${(chosenFile.size / 1e6).toFixed(1)} MB)`;
    fileChosen.style.display = "flex";
  } else {
    fileChosen.style.display = "none";
  }
  validateInputs();
}

fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));
$("#file-clear").addEventListener("click", (e) => {
  e.preventDefault();
  fileInput.value = "";
  setFile(null);
});

["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("dragover"); }));
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("dragover"); }));
dropzone.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});

// ---------------- text input ----------------
const transcriptInput = $("#transcript-input");
transcriptInput.addEventListener("input", validateInputs);

function activeMode() {
  return $(".input-tab.active").dataset.mode;
}

function validateInputs() {
  const btn = $("#analyze-btn");
  const err = $("#input-error");
  err.style.display = "none";
  if (activeMode() === "upload") {
    btn.disabled = !chosenFile;
  } else {
    const words = transcriptInput.value.trim().split(/\s+/).filter(Boolean).length;
    btn.disabled = words < 50;
  }
}

// ---------------- analyze ----------------
const stageNames = ["audio", "asr", "acoustic_features", "text_features", "prediction"];

function setStage(name, state) {
  const li = $(`.stage-list li[data-stage="${name}"]`);
  if (!li) return;
  li.classList.remove("active", "done", "failed");
  if (state) li.classList.add(state);
}

function resetStages() { stageNames.forEach((s) => setStage(s, null)); }

async function analyze() {
  $("#analyze-btn").disabled = true;
  $("#input-error").style.display = "none";
  $("#results").style.display = "none";
  $("#results").innerHTML = "";
  $("#progress-card").style.display = "block";
  resetStages();
  setStage("audio", activeMode() === "upload" ? "active" : "done");
  if (activeMode() === "text") { setStage("asr", "done"); setStage("acoustic_features", "done"); }

  try {
    let resp;
    if (activeMode() === "upload") {
      const fd = new FormData();
      fd.append("file", chosenFile);
      resp = await fetch("/analyze/upload", { method: "POST", body: fd });
    } else {
      const body = { transcript: transcriptInput.value.trim() };
      const dur = $("#duration-input").value;
      if (dur) body.duration_sec = Number(dur);
      resp = await fetch("/analyze/text", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    }
    const data = await resp.json();
    if (!resp.ok) {
      if (data.stages) Object.entries(data.stages).forEach(([k, v]) =>
        setStage(k, (v === "ok" || String(v).startsWith("ok")) ? "done" : "failed"));
      throw new Error(data.error || data.detail || "Analysis failed");
    }
    if (data.stages) Object.entries(data.stages).forEach(([k, v]) => {
      const ok = v === "ok" || String(v).startsWith("ok") || v === "not needed" || v === "not supplied";
      setStage(k, ok ? "done" : (String(v).includes("too few") ? "done" : "failed"));
    });
    await new Promise((r) => setTimeout(r, 250));
    renderResults(data);
  } catch (e) {
    $("#input-error").textContent = e.message;
    $("#input-error").style.display = "block";
  } finally {
    $("#progress-card").style.display = "none";
    validateInputs();
  }
}

$("#analyze-btn").addEventListener("click", analyze);

// ---------------- explanation popover ----------------
function showExplain(target, title, body) {
  const pop = $("#explain-popover");
  $("#explain-title").textContent = title;
  $("#explain-body").textContent = body;
  const r = target.getBoundingClientRect();
  // .popover is `position: fixed`, so its coordinates are viewport-relative --
  // getBoundingClientRect() already is too, no scrollX/scrollY offset needed.
  pop.style.display = "block";
  let top = r.bottom + 8;
  let left = r.left;
  const maxLeft = window.innerWidth - 340;
  if (left > maxLeft) left = Math.max(10, maxLeft);
  if (top + pop.offsetHeight > window.innerHeight - 10) {
    top = Math.max(10, r.top - pop.offsetHeight - 8);
  }
  pop.style.top = `${top}px`;
  pop.style.left = `${left}px`;
}
document.addEventListener("click", (e) => {
  if (!e.target.closest(".claim") && !e.target.closest("#explain-popover")) {
    $("#explain-popover").style.display = "none";
  }
});

// ---------------- results rendering ----------------
function ordinal(n) {
  const s = ["th", "st", "nd", "rd"], v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

function claimCard(c) {
  const cls = c.verdict === "strength" ? "strength" : c.verdict === "watch" ? "watch" : "";
  return `
    <div class="claim ${cls}" data-name="${escapeHtml(c.name)}" data-explain="${escapeHtml(c.explain || "")}">
      <div class="claim-name">${escapeHtml(c.name)}</div>
      <div class="claim-text">${escapeHtml(c.statement)}</div>
      <div class="claim-hint">tap to learn what this means</div>
    </div>`;
}

function wireClaimClicks(root) {
  $$(".claim", root).forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      showExplain(el, el.dataset.name, el.dataset.explain || "No explanation available.");
    });
  });
}

function fmtTime(sec) {
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function renderResults(data) {
  const level = data.engagement_level;
  const perf = data.model_performance || {};
  const claims = data.claims || [];
  const speech = claims.filter((c) => c.category === "speech");
  const language = claims.filter((c) => c.category === "language");
  const v = data.verification || {};
  const moments = data.moments || [];

  // The backend retries once and falls back to a rule-only summary rather
  // than ever return an unverified narrative, so there is nothing to warn
  // about here by the time a result reaches the UI -- just a quiet confirmation.
  const verifyBadge = v.checked && v.passes
    ? `<span class="verify-badge pass">✓ grounded in your measured signals</span>`
    : "";

  const mediaHtml = data.media_url ? `
    <div class="card media-card">
      ${/\.(mp4|mov|webm|mkv)$/i.test(data.media_url)
        ? `<video id="player" src="${data.media_url}" controls></video>`
        : `<audio id="player" src="${data.media_url}" controls></audio>`}
      ${moments.length ? `
      <div class="moments-wrap">
        <div class="section-title">Personalized moments in your talk</div>
        ${moments.map((m) => `
          <div class="moment" data-seek="${m.start}">
            <span class="moment-time">${fmtTime(m.start)}</span>
            <div class="moment-body">
              <div class="moment-reason">${escapeHtml(m.reason)}</div>
              <div class="moment-quote">"${escapeHtml(m.quote)}"</div>
            </div>
          </div>`).join("")}
      </div>` : ""}
    </div>` : "";

  const levelMessage = {
    High: "Your delivery shows strong markers of an engaging presentation — the kind of signals that tend to hold an audience's attention throughout.",
    Medium: "Your delivery shows a mix of engaging and flatter stretches — some parts are likely to land well, others may lose part of the room.",
    Low: "Your delivery is closer to presentations that audiences tend to disengage from — the signals below point at what to focus on first.",
  }[level] || "";

  $("#results").innerHTML = `
    <div class="card level-card">
      <span class="level-badge ${level}">${level}</span>
      <div class="level-meta">
        <div>${escapeHtml(levelMessage)}</div>
        <div class="level-submeta">
          <span class="model-badge">${escapeHtml(data.model_used || "text-only")}</span>
          <button class="link-btn" id="accuracy-toggle">how confident is this?</button>
        </div>
        <div class="accuracy-detail" id="accuracy-detail" style="display:none">
          This prediction comes from a model that is right about
          <b>${((perf.cv_accuracy ?? 0) * 100).toFixed(0)}%</b> of the time when tested against
          presentations it hasn't seen before, versus <b>${((perf.majority_baseline ?? 0.33) * 100).toFixed(0)}%</b>
          for guessing randomly. It's a real signal, not a certainty — treat the level as a
          directional read on your delivery, not a verdict.
        </div>
      </div>
    </div>

    ${mediaHtml}

    ${speech.length ? `
    <div class="card">
      <div class="signal-group speech">
        <div class="signal-group-title speech"><span class="dot"></span>Speech &amp; delivery (from the audio)</div>
        <div class="claims-grid">${speech.map(claimCard).join("")}</div>
      </div>
    </div>` : (activeMode() === "upload" ? `
    <div class="card">
      <div class="speech-note">Speech &amp; delivery signals need at least a few seconds of clear,
      continuous speech to measure reliably. This recording didn't have enough — showing language
      signals from the transcript only.</div>
    </div>` : "")}

    ${language.length ? `
    <div class="card">
      <div class="signal-group language">
        <div class="signal-group-title language"><span class="dot"></span>Language &amp; structure (from the transcript)</div>
        <div class="claims-grid">${language.map(claimCard).join("")}</div>
      </div>
    </div>` : ""}

    ${data.narrative ? `
    <div class="card narrative-card">
      <div class="narrative-header">
        <div class="section-title" style="margin:0">Coaching feedback</div>
        ${verifyBadge}
      </div>
      <div class="narrative-text">${escapeHtml(data.narrative)}</div>
      <div class="narrative-footer">every claim above is derived from a measured percentile against
        real presentations, not asserted freely</div>
    </div>` : ""}

    <div class="card caveat-card">
      <b>Model scope.</b> ${escapeHtml(data.caveat || "")}
    </div>

    <div class="reset-row">
      <button class="btn-secondary" id="analyze-again">Analyze another presentation</button>
    </div>
  `;
  $("#results").style.display = "flex";
  wireClaimClicks($("#results"));
  const accToggle = $("#accuracy-toggle");
  if (accToggle) accToggle.addEventListener("click", () => {
    const d = $("#accuracy-detail");
    d.style.display = d.style.display === "none" ? "block" : "none";
  });

  const player = $("#player");
  if (player) {
    $$(".moment", $("#results")).forEach((el) => {
      el.addEventListener("click", () => {
        player.currentTime = Number(el.dataset.seek);
        player.play();
        window.scrollTo({ top: player.getBoundingClientRect().top + window.scrollY - 80, behavior: "smooth" });
      });
    });
  }

  $("#analyze-again").addEventListener("click", () => {
    setFile(null);
    fileInput.value = "";
    transcriptInput.value = "";
    $("#duration-input").value = "";
    $("#results").style.display = "none";
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s ?? "";
  return d.innerHTML;
}

// ---------------- history ----------------
async function loadHistory() {
  const resp = await fetch("/api/history?limit=50");
  const data = await resp.json();
  const stats = data.stats || {};
  $("#history-stats").innerHTML = `
    <div class="stat-pill"><b>${stats.n || 0}</b>total analyses</div>
    <div class="stat-pill"><b>${stats.high || 0}</b>predicted high</div>
    <div class="stat-pill"><b>${stats.medium || 0}</b>predicted medium</div>
    <div class="stat-pill"><b>${stats.low || 0}</b>predicted low</div>
  `;
  const list = data.analyses || [];
  if (!list.length) {
    $("#history-list").innerHTML = `<div class="history-empty">No analyses yet — run one from the New Analysis tab.</div>`;
    return;
  }
  $("#history-list").innerHTML = list.map((a) => {
    const when = new Date(a.created_at).toLocaleString();
    const label = a.filename || (a.source_type === "text" ? "Pasted transcript" : "Upload");
    return `
      <div class="history-row" data-id="${a.id}">
        <span class="history-level ${a.engagement_level}"></span>
        <div class="history-main">
          <div class="history-title">${escapeHtml(label)}</div>
          <div class="history-sub">${when} · ${a.transcript_words || 0} words · ${a.engagement_level}</div>
        </div>
      </div>`;
  }).join("");
  $$(".history-row").forEach((row) =>
    row.addEventListener("click", () => openHistoryItem(row.dataset.id)));
}

async function openHistoryItem(id) {
  const resp = await fetch(`/api/history/${id}`);
  if (!resp.ok) return;
  const rec = await resp.json();
  const overlay = $("#detail-overlay");
  const claims = rec.claims || [];
  const speech = claims.filter((c) => c.category === "speech");
  const language = claims.filter((c) => c.category === "language");
  $("#overlay-content").innerHTML = `
    <div class="level-card" style="padding:0 0 16px">
      <span class="level-badge ${rec.engagement_level}">${rec.engagement_level}</span>
      <div class="level-meta">${new Date(rec.created_at).toLocaleString()} ·
        ${rec.filename || "pasted transcript"} · ${rec.transcript_words || 0} words
        ${rec.model_used ? `· <span class="model-badge">${escapeHtml(rec.model_used)}</span>` : ""}</div>
    </div>
    ${speech.length ? `
    <div class="signal-group speech">
      <div class="signal-group-title speech"><span class="dot"></span>Speech &amp; delivery</div>
      <div class="claims-grid" style="margin-bottom:16px">${speech.map(claimCard).join("")}</div>
    </div>` : ""}
    ${language.length ? `
    <div class="signal-group language">
      <div class="signal-group-title language"><span class="dot"></span>Language &amp; structure</div>
      <div class="claims-grid" style="margin-bottom:16px">${language.map(claimCard).join("")}</div>
    </div>` : ""}
    ${rec.narrative ? `
    <div class="section-title">Coaching feedback</div>
    <div class="narrative-text">${escapeHtml(rec.narrative)}</div>` : ""}
  `;
  wireClaimClicks($("#overlay-content"));
  overlay.style.display = "flex";
}

$("#overlay-close").addEventListener("click", () => $("#detail-overlay").style.display = "none");
$("#detail-overlay").addEventListener("click", (e) => {
  if (e.target.id === "detail-overlay") $("#detail-overlay").style.display = "none";
});

// ---------------- about panel ----------------
function openAbout() {
  $("#overlay-content").innerHTML = `
    <div class="about-section">
      <h3>What this predicts</h3>
      <p>A score of Low, Medium or High for how a general audience is likely to
      engage with this presentation, based on patterns learned from thousands
      of real recorded talks and how their audiences actually reacted to them.</p>
    </div>
    <div class="about-section">
      <h3>How feedback is grounded</h3>
      <p>Every factual claim in the coaching feedback comes from comparing a
      measured feature of your talk (speaking rate, vocabulary variety, pitch
      variability, and more) against the same feature measured across the
      reference set. An AI model only phrases these measured facts into
      readable prose — it does not invent observations. Each response is
      automatically checked afterward to confirm it didn't introduce a number
      that wasn't in the original measurements.</p>
    </div>
    <div class="about-section">
      <h3>Two models, used honestly</h3>
      <p>When you paste a transcript, only language features are available, so
      a text-only model is used. When you upload audio or video with enough
      clear speech, a second model that also uses real acoustic features
      (pitch, loudness, voice quality, rhythm) is used instead — never
      estimated, always measured directly from your recording. The badge next
      to your result tells you which one ran.</p>
    </div>
    <div class="about-section">
      <h3>Honest limits</h3>
      <p>Cross-validated accuracy is shown with every prediction rather than
      hidden — this is a hard prediction problem, and the model beats random
      guessing by a real but modest margin. It was trained on professionally
      produced, English-language conference presentations, so predictions on
      very different registers of speaking should be treated with caution.</p>
    </div>
  `;
  $("#detail-overlay").style.display = "flex";
}
$("#about-btn").addEventListener("click", openAbout);
$("#about-link").addEventListener("click", openAbout);

validateInputs();
