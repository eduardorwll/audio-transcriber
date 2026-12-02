const VIDEO_EXTS = new Set([".mp4", ".m4v", ".mkv", ".mov", ".webm", ".avi", ".flv", ".ts"]);
const UPLOAD_CHUNK_BYTES = 8 * 1024 * 1024;

let pickedFile = null;
let currentJobId = null;
let pollTimer = null;
let uploadAbortCtrl = null;
let currentUploadId = null;
let activeTab = "transcript";
let latestTranscript = "";
let latestSummary = "";

const $ = (id) => document.getElementById(id);

function fmtBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

function fileKind(file) {
  if (file.type && file.type.startsWith("video/")) return "video";
  const dot = file.name.lastIndexOf(".");
  const ext = dot >= 0 ? file.name.slice(dot).toLowerCase() : "";
  return VIDEO_EXTS.has(ext) ? "video" : "audio";
}

function setFile(file) {
  pickedFile = file;
  const box = $("selectedFile");
  if (!file) {
    box.classList.add("hidden");
    box.innerHTML = "";
    $("startBtn").disabled = true;
    return;
  }
  const kind = fileKind(file);
  box.classList.remove("hidden");
  box.innerHTML = `
    <span class="file-pill">
      <span class="kind">${kind}</span>
      <span>${file.name}</span>
      <span style="color:var(--muted)">(${fmtBytes(file.size)})</span>
      <button type="button" id="clearFileBtn" title="Remove file">&times;</button>
    </span>
  `;
  $("clearFileBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    $("fileInput").value = "";
    setFile(null);
  });
  $("startBtn").disabled = false;
}

function showError(msg) {
  $("errorBanner").textContent = msg;
  $("errorBanner").classList.remove("hidden");
}

function resetButtons() {
  $("startBtn").disabled = !pickedFile;
  $("cancelBtn").classList.add("hidden");
}

function renderResultTab() {
  $("tabTranscript").classList.toggle("active", activeTab === "transcript");
  $("tabSummary").classList.toggle("active", activeTab === "summary");
  $("outputText").textContent = activeTab === "summary" ? latestSummary : latestTranscript;
}

function startPolling(jobId) {
  if (pollTimer) clearInterval(pollTimer);
  const poll = async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      const job = await res.json();
      $("phaseLabel").textContent = job.phase_label || job.status;
      $("jobMeta").textContent = `${job.elapsed_seconds}s elapsed`;

      if (job.status === "transcribing" || job.status === "done") {
        $("progressBar").style.width = `${job.progress}%`;
      } else if (job.status === "summarizing") {
        $("progressBar").style.width = "100%";
      }

      if (job.logs && job.logs.length) {
        const box = $("logBox");
        box.textContent = job.logs.join("\n");
        box.scrollTop = box.scrollHeight;
      }

      if (job.error) showError(job.error);

      if (job.transcript_text || job.summary_text) {
        latestTranscript = job.transcript_text || "";
        latestSummary = job.summary_text || "";
        $("resultCard").classList.remove("hidden");
        $("tabSummary").classList.toggle("hidden", !latestSummary);
        if (latestSummary && job.status === "done") activeTab = "summary";
        renderResultTab();

        const dl = $("downloads");
        dl.innerHTML = "";
        for (const f of job.files || []) {
          const a = document.createElement("a");
          a.className = "btn small";
          a.href = f.url;
          a.download = f.name;
          a.textContent = `Download ${f.name} (${fmtBytes(f.size)})`;
          dl.appendChild(a);
        }
      }

      if (["done", "error", "cancelled"].includes(job.status)) {
        clearInterval(pollTimer);
        pollTimer = null;
        currentJobId = null;
        resetButtons();
      }
    } catch (err) {
      console.error(err);
    }
  };
  poll();
  pollTimer = setInterval(poll, 1000);
}

function bindEvents() {
  const dz = $("dropzone");
  dz.addEventListener("click", () => $("fileInput").click());
  $("fileInput").addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) setFile(e.target.files[0]);
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.remove("dragover");
    });
  });

  dz.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files[0]) setFile(files[0]);
  });

  $("summarize").addEventListener("change", () => {
    $("llmOptions").classList.toggle("hidden", !$("summarize").checked);
  });

  $("fetchModelsBtn").addEventListener("click", async () => {
    const btn = $("fetchModelsBtn");
    btn.disabled = true;
    btn.textContent = "...";
    try {
      const baseUrl = $("llmBaseUrl").value.trim();
      const qs = baseUrl ? `?base_url=${encodeURIComponent(baseUrl)}` : "";
      const res = await fetch(`/api/llm-models${qs}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to fetch models");
      const list = $("llmModelList");
      list.innerHTML = "";
      for (const m of data.models || []) {
        const opt = document.createElement("option");
        opt.value = m;
        list.appendChild(opt);
      }
      if (data.models && data.models.length > 0 && !$("llmModel").value) {
        $("llmModel").value = data.models[0];
      }
      btn.textContent = `${(data.models || []).length} found`;
      setTimeout(() => { btn.textContent = "Fetch"; }, 2000);
    } catch (err) {
      alert(err.message);
      btn.textContent = "Fetch";
    } finally {
      btn.disabled = false;
    }
  });

  $("tabTranscript").addEventListener("click", () => {
    activeTab = "transcript";
    renderResultTab();
  });
  $("tabSummary").addEventListener("click", () => {
    activeTab = "summary";
    renderResultTab();
  });

  $("copyBtn").addEventListener("click", async () => {
    const txt = activeTab === "summary" ? latestSummary : latestTranscript;
    await navigator.clipboard.writeText(txt);
    $("copyBtn").textContent = "Copied!";
    setTimeout(() => { $("copyBtn").textContent = "Copy Active Text"; }, 1500);
  });

  $("startBtn").addEventListener("click", async () => {
    if (!pickedFile) return;

    const params = new URLSearchParams({
      filename: pickedFile.name,
      model: $("whisperModel").value,
      language: $("language").value.trim() || "auto",
      threads: $("threads").value || "6",
      audio_track: $("audioTrack").value || "0",
      mix_tracks: $("mixTracks").checked ? "1" : "0",
      keep_audio: $("keepAudio").checked ? "1" : "0",
      srt: $("genSrt").checked ? "1" : "0",
      timestamps: $("saveTimestamps").checked ? "1" : "0",
      no_gpu: $("noGpu").checked ? "1" : "0",
      summarize: $("summarize").checked ? "1" : "0",
      summary_style: $("summaryStyle").value,
      llm_base_url: $("llmBaseUrl").value.trim(),
      llm_model: $("llmModel").value.trim(),
      custom_prompt: $("customPrompt").value.trim(),
    });

    $("startBtn").disabled = true;
    $("cancelBtn").classList.remove("hidden");
    $("jobCard").classList.remove("hidden");
    $("resultCard").classList.add("hidden");
    $("errorBanner").classList.add("hidden");
    $("logBox").textContent = "";
    $("phaseLabel").textContent = "Uploading file...";
    $("jobMeta").textContent = `0% (${fmtBytes(pickedFile.size)})`;
    $("progressBar").style.width = "0%";

    const ctrl = new AbortController();
    uploadAbortCtrl = ctrl;
    currentUploadId = null;

    try {
      const initRes = await fetch(
        `/api/uploads?filename=${encodeURIComponent(pickedFile.name)}`,
        { method: "POST", signal: ctrl.signal }
      );
      const initData = await initRes.json();
      if (!initRes.ok || !initData.upload_id) {
        throw new Error(initData.error || `Failed to start upload (${initRes.status})`);
      }
      const uploadId = initData.upload_id;
      currentUploadId = uploadId;

      const total = pickedFile.size;
      let offset = 0;
      while (offset < total) {
        const end = Math.min(offset + UPLOAD_CHUNK_BYTES, total);
        const chunk = pickedFile.slice(offset, end);
        const putRes = await fetch(`/api/uploads/${uploadId}`, {
          method: "PUT",
          headers: { "Content-Type": "application/octet-stream" },
          body: chunk,
          signal: ctrl.signal,
        });
        if (!putRes.ok) {
          let errMsg = `Chunk upload failed (${putRes.status})`;
          try {
            const d = await putRes.json();
            if (d.error) errMsg = d.error;
          } catch (_ignore) {}
          throw new Error(errMsg);
        }
        offset = end;
        const pct = Math.round((offset / total) * 100);
        $("progressBar").style.width = `${pct}%`;
        $("phaseLabel").textContent = `Uploading ${pickedFile.name} (${pct}%)...`;
        $("jobMeta").textContent = `${fmtBytes(offset)} / ${fmtBytes(total)}`;
      }

      const commitRes = await fetch(`/api/uploads/${uploadId}/commit?${params.toString()}`, {
        method: "POST",
        signal: ctrl.signal,
      });
      const commitData = await commitRes.json();
      if (!commitRes.ok || !commitData.job_id) {
        throw new Error(commitData.error || `Upload commit failed (${commitRes.status})`);
      }

      uploadAbortCtrl = null;
      currentUploadId = null;
      currentJobId = commitData.job_id;
      $("progressBar").style.width = "0%";
      startPolling(currentJobId);
    } catch (err) {
      const aborted = err && err.name === "AbortError";
      const staleId = currentUploadId;
      uploadAbortCtrl = null;
      currentUploadId = null;
      if (staleId) {
        fetch(`/api/uploads/${staleId}`, { method: "DELETE" }).catch(() => {});
      }
      showError(aborted ? "Upload cancelled." : (err?.message || "Network error while uploading file."));
      resetButtons();
    }
  });

  $("cancelBtn").addEventListener("click", async () => {
    if (uploadAbortCtrl) {
      uploadAbortCtrl.abort();
      return;
    }
    if (currentJobId) {
      await fetch(`/api/jobs/${currentJobId}/cancel`, { method: "POST" });
    }
  });
}

async function init() {
  bindEvents();
  const res = await fetch("/api/config");
  const cfg = await res.json();

  const llmStatus = cfg.has_llm_key
    ? "configured"
    : cfg.is_local_llm
      ? "local endpoint"
      : "no key in .env";

  const badges = $("sysBadges");
  badges.innerHTML = `
    <span class="badge ${cfg.has_whisper_cli ? "ok" : "err"}">whisper-cli: ${cfg.has_whisper_cli ? "ready" : "missing"}</span>
    <span class="badge ${cfg.has_ffmpeg ? "ok" : "err"}">ffmpeg: ${cfg.has_ffmpeg ? "ready" : "missing"}</span>
    <span class="badge ${cfg.llm_ready ? "ok" : "warn"}">LLM: ${llmStatus}</span>
  `;

  const kb = $("keyBadge");
  kb.className = `badge ${cfg.llm_ready ? "ok" : "warn"}`;
  kb.textContent = cfg.has_llm_key
    ? "LLM_API_KEY loaded from .env"
    : cfg.is_local_llm
      ? "Local LLM endpoint (no API key needed)"
      : "Add LLM_API_KEY to .env (or use localhost)";

  const sel = $("whisperModel");
  sel.innerHTML = "";
  for (const m of cfg.whisper_models || []) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    if (m === cfg.default_whisper_model) opt.selected = true;
    sel.appendChild(opt);
  }
  $("language").value = cfg.default_language || "auto";
  $("threads").value = cfg.default_threads || 6;
  $("llmBaseUrl").value = cfg.default_llm_base_url || "";
  $("llmModel").value = cfg.default_llm_model || "";
}

init();
