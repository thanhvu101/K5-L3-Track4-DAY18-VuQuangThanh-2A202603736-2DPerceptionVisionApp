/* PPE Helmet Guard — Client-side ONNX Runtime Web inference & safety logic */

const state = {
  config: null,
  session: null,
  inputName: null,
  outputName: null,
  confThreshold: 0.25,
  streakTarget: 5,
  currentStreak: 0,
  webcamStream: null,
  webcamActive: false,
  lastSourceLabel: "Ảnh",
  lastImageElement: null,
  logs: [],
  audioCtx: null,
  lastBeepAt: 0,
};

const els = {
  modelStatus: document.getElementById("modelStatus"),
  modelStatusText: document.getElementById("modelStatusText"),
  fileInput: document.getElementById("fileInput"),
  webcamBtn: document.getElementById("webcamBtn"),
  stopWebcamBtn: document.getElementById("stopWebcamBtn"),
  webcamVideo: document.getElementById("webcamVideo"),
  outputCanvas: document.getElementById("outputCanvas"),
  dropZone: document.getElementById("dropZone"),
  emptyState: document.getElementById("emptyState"),
  samplesGrid: document.getElementById("samplesGrid"),
  latencyBadge: document.getElementById("latencyBadge"),
  fpsBadge: document.getElementById("fpsBadge"),
  alertBanner: document.getElementById("alertBanner"),
  alertTitle: document.getElementById("alertTitle"),
  alertDesc: document.getElementById("alertDesc"),
  helmetCount: document.getElementById("helmetCount"),
  noHelmetCount: document.getElementById("noHelmetCount"),
  compliancePct: document.getElementById("compliancePct"),
  complianceBar: document.getElementById("complianceBar"),
  confSlider: document.getElementById("confSlider"),
  confValue: document.getElementById("confValue"),
  optimalConfHint: document.getElementById("optimalConfHint"),
  resetConfBtn: document.getElementById("resetConfBtn"),
  streakSlider: document.getElementById("streakSlider"),
  streakValue: document.getElementById("streakValue"),
  currentStreak: document.getElementById("currentStreak"),
  soundToggle: document.getElementById("soundToggle"),
  logBody: document.getElementById("logBody"),
  exportCsvBtn: document.getElementById("exportCsvBtn"),
  clearLogBtn: document.getElementById("clearLogBtn"),
};

const preprocessCanvas = document.createElement("canvas");
const preprocessCtx = preprocessCanvas.getContext("2d", { willReadFrequently: true });

function setModelStatus(kind, text) {
  const dot = els.modelStatus.querySelector(".dot");
  dot.className = `dot ${kind}`;
  els.modelStatusText.textContent = text;
}

function playBeep() {
  if (!els.soundToggle.checked) return;
  const now = performance.now();
  if (now - state.lastBeepAt < 1200) return;
  state.lastBeepAt = now;
  try {
    if (!state.audioCtx) {
      state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    const osc = state.audioCtx.createOscillator();
    const gain = state.audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.value = 880;
    gain.gain.value = 0.08;
    osc.connect(gain);
    gain.connect(state.audioCtx.destination);
    osc.start();
    osc.stop(state.audioCtx.currentTime + 0.15);
  } catch (_) {
    // Ignore audio context restriction errors
  }
}

function preprocessImage(source, origW, origH, imgsz) {
  preprocessCanvas.width = imgsz;
  preprocessCanvas.height = imgsz;

  const scale = Math.min(imgsz / origH, imgsz / origW);
  const nw = Math.round(origW * scale);
  const nh = Math.round(origH * scale);
  const padX = Math.round((imgsz - nw) / 2 - 0.1);
  const padY = Math.round((imgsz - nh) / 2 - 0.1);

  preprocessCtx.fillStyle = "rgb(114, 114, 114)";
  preprocessCtx.fillRect(0, 0, imgsz, imgsz);
  preprocessCtx.drawImage(source, 0, 0, origW, origH, padX, padY, nw, nh);

  const imgData = preprocessCtx.getImageData(0, 0, imgsz, imgsz).data;
  const planeSize = imgsz * imgsz;
  const floatData = new Float32Array(3 * planeSize);
  for (let i = 0; i < planeSize; i++) {
    const p = i * 4;
    floatData[i] = imgData[p] / 255.0;
    floatData[planeSize + i] = imgData[p + 1] / 255.0;
    floatData[2 * planeSize + i] = imgData[p + 2] / 255.0;
  }
  const tensor = new ort.Tensor("float32", floatData, [1, 3, imgsz, imgsz]);
  return { tensor, scale, padX, padY };
}

function iouXYXY(a, b) {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter <= 0) return 0;
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

function decodeDetections(outputTensor, meta, origW, origH) {
  const { data, dims } = outputTensor;
  const confThr = state.confThreshold;
  const iouThr = state.config.iou_threshold || 0.45;
  const { scale, padX, padY } = meta;

  if (state.config.output_format === "end2end" || (dims.length === 3 && dims[2] === 6)) {
    const numBoxes = dims[1];
    const dets = [];
    for (let i = 0; i < numBoxes; i++) {
      const off = i * 6;
      const score = data[off + 4];
      if (score < confThr) continue;
      const cid = Math.round(data[off + 5]);
      const x1 = Math.max(0, Math.min(origW, (data[off] - padX) / scale));
      const y1 = Math.max(0, Math.min(origH, (data[off + 1] - padY) / scale));
      const x2 = Math.max(0, Math.min(origW, (data[off + 2] - padX) / scale));
      const y2 = Math.max(0, Math.min(origH, (data[off + 3] - padY) / scale));
      if (x2 > x1 && y2 > y1) {
        dets.push({ cid, score, x1, y1, x2, y2 });
      }
    }
    return dets;
  }

  // Raw [1, 4+nc, N] format with per-class NMS
  const channels = dims[1];
  const anchors = dims[2];
  const numClasses = channels - 4;
  const byClass = Array.from({ length: numClasses }, () => []);

  for (let i = 0; i < anchors; i++) {
    let bestCid = 0;
    let bestScore = -1;
    for (let c = 0; c < numClasses; c++) {
      const sc = data[(4 + c) * anchors + i];
      if (sc > bestScore) {
        bestScore = sc;
        bestCid = c;
      }
    }
    if (bestScore < confThr) continue;
    const cx = data[i];
    const cy = data[anchors + i];
    const w = data[2 * anchors + i];
    const h = data[3 * anchors + i];
    const x1 = Math.max(0, Math.min(origW, (cx - w / 2 - padX) / scale));
    const y1 = Math.max(0, Math.min(origH, (cy - h / 2 - padY) / scale));
    const x2 = Math.max(0, Math.min(origW, (cx + w / 2 - padX) / scale));
    const y2 = Math.max(0, Math.min(origH, (cy + h / 2 - padY) / scale));
    if (x2 > x1 && y2 > y1) {
      byClass[bestCid].push({ cid: bestCid, score: bestScore, x1, y1, x2, y2 });
    }
  }

  const kept = [];
  for (const list of byClass) {
    list.sort((a, b) => b.score - a.score);
    const active = new Array(list.length).fill(true);
    for (let i = 0; i < list.length; i++) {
      if (!active[i]) continue;
      kept.push(list[i]);
      for (let j = i + 1; j < list.length; j++) {
        if (active[j] && iouXYXY(list[i], list[j]) > iouThr) {
          active[j] = false;
        }
      }
    }
  }
  return kept;
}

function drawDetections(source, origW, origH, detections) {
  const canvas = els.outputCanvas;
  canvas.width = origW;
  canvas.height = origH;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(source, 0, 0, origW, origH);

  const lineW = Math.max(2, Math.round(Math.min(origW, origH) / 220));
  const fontSize = Math.max(13, Math.round(Math.min(origW, origH) / 36));
  ctx.font = `700 ${fontSize}px Inter, system-ui, sans-serif`;

  for (const d of detections) {
    const isSafe = d.cid === 0;
    const color = isSafe ? "#22c55e" : "#ef4444";
    const label = `${state.config.classes[d.cid] || d.cid} ${(d.score * 100).toFixed(0)}%`;

    ctx.strokeStyle = color;
    ctx.lineWidth = lineW;
    ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);

    const textW = ctx.measureText(label).width + 10;
    const tagH = fontSize + 8;
    const tagY = Math.max(0, d.y1 - tagH);
    ctx.fillStyle = color;
    ctx.fillRect(d.x1, tagY, textW, tagH);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, d.x1 + 5, tagY + fontSize);
  }
}

function updateDashboard(detections, latencyMs, sourceLabel, isStream) {
  const helmetCnt = detections.filter((d) => d.cid === 0).length;
  const noHelmetCnt = detections.filter((d) => d.cid === 1).length;
  const total = helmetCnt + noHelmetCnt;

  els.helmetCount.textContent = String(helmetCnt);
  els.noHelmetCount.textContent = String(noHelmetCnt);
  els.latencyBadge.textContent = `Latency: ${latencyMs.toFixed(1)} ms`;
  els.fpsBadge.textContent = `FPS: ${(1000 / Math.max(1, latencyMs)).toFixed(1)}`;

  if (total === 0) {
    els.compliancePct.textContent = "--%";
    els.complianceBar.style.width = "0%";
    els.complianceBar.style.background = "#64748b";
  } else {
    const pct = Math.round((helmetCnt / total) * 100);
    els.compliancePct.textContent = `${pct}%`;
    els.complianceBar.style.width = `${pct}%`;
    els.complianceBar.style.background = pct === 100 ? "#22c55e" : pct >= 50 ? "#f59e0b" : "#ef4444";
  }

  let statusText = "KHÔNG CÓ NGƯỜI";
  if (isStream) {
    if (noHelmetCnt > 0) {
      state.currentStreak += 1;
    } else {
      state.currentStreak = 0;
    }
    els.currentStreak.textContent = String(state.currentStreak);

    if (noHelmetCnt > 0 && state.currentStreak >= state.streakTarget) {
      els.alertBanner.className = "alert-banner danger";
      els.alertTitle.textContent = `CẢNH BÁO VI PHẠM (${state.currentStreak} frame)!`;
      els.alertDesc.textContent = `Phát hiện ${noHelmetCnt} người không đội mũ bảo hộ.`;
      statusText = "VI PHẠM";
      playBeep();
      appendLog(sourceLabel, helmetCnt, noHelmetCnt, statusText);
    } else if (noHelmetCnt > 0) {
      els.alertBanner.className = "alert-banner warn";
      els.alertTitle.textContent = `THEO DÕI (${state.currentStreak}/${state.streakTarget})`;
      els.alertDesc.textContent = "Đang xác nhận vi phạm qua N frame liên tiếp để tránh cảnh báo giả...";
      statusText = "THEO DÕI";
    } else if (helmetCnt > 0) {
      els.alertBanner.className = "alert-banner safe";
      els.alertTitle.textContent = "AN TOÀN (100%)";
      els.alertDesc.textContent = `Tất cả ${helmetCnt} người trong khung hình đều đội mũ bảo hộ.`;
      statusText = "AN TOÀN";
    } else {
      els.alertBanner.className = "alert-banner neutral";
      els.alertTitle.textContent = "QUAN SÁT";
      els.alertDesc.textContent = "Chưa phát hiện đầu người/mũ trong khung hình.";
    }
  } else {
    state.currentStreak = 0;
    els.currentStreak.textContent = "0";
    if (noHelmetCnt > 0) {
      els.alertBanner.className = "alert-banner danger";
      els.alertTitle.textContent = "CẢNH BÁO VI PHẠM!";
      els.alertDesc.textContent = `Phát hiện ${noHelmetCnt} người không đội mũ bảo hộ (${helmetCnt} người đội mũ).`;
      statusText = "VI PHẠM";
      playBeep();
    } else if (helmetCnt > 0) {
      els.alertBanner.className = "alert-banner safe";
      els.alertTitle.textContent = "ĐẠT AN TOÀN (100%)";
      els.alertDesc.textContent = `Phát hiện ${helmetCnt} người đội mũ bảo hộ, 0 vi phạm.`;
      statusText = "AN TOÀN";
    } else {
      els.alertBanner.className = "alert-banner neutral";
      els.alertTitle.textContent = "KHÔNG PHÁT HIỆN";
      els.alertDesc.textContent = "Không phát hiện đối tượng vượt ngưỡng confidence hiện tại.";
    }
    appendLog(sourceLabel, helmetCnt, noHelmetCnt, statusText);
  }
}

function appendLog(sourceLabel, helmetCnt, noHelmetCnt, statusText) {
  const now = new Date().toLocaleTimeString("vi-VN", { hour12: false });
  const entry = { time: now, source: sourceLabel, helmetCnt, noHelmetCnt, status: statusText };
  state.logs.unshift(entry);
  if (state.logs.length > 50) state.logs.pop();
  renderLogs();
}

function renderLogs() {
  els.logBody.innerHTML = state.logs
    .map(
      (r) => `
      <tr>
        <td>${r.time}</td>
        <td>${r.source}</td>
        <td>${r.helmetCnt} / ${r.noHelmetCnt}</td>
        <td class="${r.status === "VI PHẠM" ? "badge-bad" : "badge-ok"}">${r.status}</td>
      </tr>`
    )
    .join("");
}

async function runInference(source, origW, origH, sourceLabel, isStream = false) {
  if (!state.session) return;
  els.emptyState.classList.add("hidden");
  const t0 = performance.now();
  const meta = preprocessImage(source, origW, origH, state.config.imgsz);
  const outputs = await state.session.run({ [state.inputName]: meta.tensor });
  const outTensor = outputs[state.outputName];
  const detections = decodeDetections(outTensor, meta, origW, origH);
  const latencyMs = performance.now() - t0;

  drawDetections(source, origW, origH, detections);
  updateDashboard(detections, latencyMs, sourceLabel, isStream);
}

function loadImageFromUrl(url, label) {
  stopWebcam();
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.onload = async () => {
    state.lastImageElement = img;
    state.lastSourceLabel = label;
    await runInference(img, img.naturalWidth, img.naturalHeight, label, false);
  };
  img.src = url;
}

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const reader = new FileReader();
  reader.onload = (e) => loadImageFromUrl(e.target.result, file.name.slice(0, 20));
  reader.readAsDataURL(file);
}

async function webcamLoop() {
  if (!state.webcamActive) return;
  const video = els.webcamVideo;
  if (video.readyState >= 2 && video.videoWidth > 0) {
    await runInference(video, video.videoWidth, video.videoHeight, "Webcam", true);
  }
  if (state.webcamActive) {
    requestAnimationFrame(webcamLoop);
  }
}

async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
    state.webcamStream = stream;
    state.webcamActive = true;
    state.currentStreak = 0;
    els.webcamVideo.srcObject = stream;
    await els.webcamVideo.play();
    els.webcamBtn.classList.add("hidden");
    els.stopWebcamBtn.classList.remove("hidden");
    requestAnimationFrame(webcamLoop);
  } catch (err) {
    els.alertBanner.className = "alert-banner danger";
    els.alertTitle.textContent = "KHÔNG MỞ ĐƯỢC WEBCAM";
    els.alertDesc.textContent = err.message || "Trình duyệt từ chối quyền camera hoặc không có thiết bị.";
  }
}

function stopWebcam() {
  state.webcamActive = false;
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach((t) => t.stop());
    state.webcamStream = null;
  }
  els.webcamBtn.classList.remove("hidden");
  els.stopWebcamBtn.classList.add("hidden");
}

function exportLogsCsv() {
  const header = "time,source,helmet,no_helmet,status\n";
  const rows = state.logs
    .map((r) => `"${r.time}","${r.source}",${r.helmetCnt},${r.noHelmetCnt},"${r.status}"`)
    .join("\n");
  const blob = new Blob([header + rows], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "ppe-violation-log.csv";
  a.click();
  URL.revokeObjectURL(url);
}

function setupUIListeners() {
  els.fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
  els.webcamBtn.addEventListener("click", startWebcam);
  els.stopWebcamBtn.addEventListener("click", stopWebcam);

  els.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropZone.classList.add("dragover");
  });
  els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
  els.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropZone.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
  });

  els.confSlider.addEventListener("input", async (e) => {
    state.confThreshold = parseFloat(e.target.value);
    els.confValue.textContent = state.confThreshold.toFixed(2);
    if (!state.webcamActive && state.lastImageElement) {
      await runInference(
        state.lastImageElement,
        state.lastImageElement.naturalWidth,
        state.lastImageElement.naturalHeight,
        state.lastSourceLabel,
        false
      );
    }
  });

  els.resetConfBtn.addEventListener("click", async () => {
    if (!state.config) return;
    state.confThreshold = state.config.conf_threshold;
    els.confSlider.value = String(state.confThreshold);
    els.confValue.textContent = state.confThreshold.toFixed(2);
    if (!state.webcamActive && state.lastImageElement) {
      await runInference(
        state.lastImageElement,
        state.lastImageElement.naturalWidth,
        state.lastImageElement.naturalHeight,
        state.lastSourceLabel,
        false
      );
    }
  });

  els.streakSlider.addEventListener("input", (e) => {
    state.streakTarget = parseInt(e.target.value, 10);
    els.streakValue.textContent = String(state.streakTarget);
  });

  els.exportCsvBtn.addEventListener("click", exportLogsCsv);
  els.clearLogBtn.addEventListener("click", () => {
    state.logs = [];
    renderLogs();
  });
}

async function init() {
  setupUIListeners();
  try {
    const resp = await fetch("./model/config.json");
    if (!resp.ok) throw new Error("Không tải được ./model/config.json");
    state.config = await resp.json();

    state.confThreshold = state.config.conf_threshold;
    els.confSlider.value = String(state.confThreshold);
    els.confValue.textContent = state.confThreshold.toFixed(2);
    els.optimalConfHint.textContent = `Tối ưu trên Val: ${state.confThreshold.toFixed(2)}`;

    // Populate sample gallery
    els.samplesGrid.innerHTML = (state.config.samples || [])
      .map(
        (s, idx) => `
        <button class="sample-card" type="button" data-idx="${idx}">
          <img src="${s.path}" alt="${s.label}" />
          <span>${s.label}</span>
        </button>`
      )
      .join("");

    els.samplesGrid.querySelectorAll(".sample-card").forEach((btn) => {
      btn.addEventListener("click", () => {
        els.samplesGrid.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("active"));
        btn.classList.add("active");
        const s = state.config.samples[Number(btn.dataset.idx)];
        loadImageFromUrl(s.path, s.label);
      });
    });

    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
    state.session = await ort.InferenceSession.create(state.config.model_path, {
      executionProviders: ["wasm"],
    });
    state.inputName = state.session.inputNames[0];
    state.outputName = state.session.outputNames[0];
    setModelStatus("ready", `Sẵn sàng (${state.config.imgsz}×${state.config.imgsz}, ${state.config.output_format})`);

    // Auto-run first sample image so the user sees results immediately
    if (state.config.samples && state.config.samples.length > 0) {
      const firstCard = els.samplesGrid.querySelector(".sample-card");
      if (firstCard) firstCard.classList.add("active");
      loadImageFromUrl(state.config.samples[0].path, state.config.samples[0].label);
    }
  } catch (err) {
    console.error(err);
    setModelStatus("error", "Lỗi tải mô hình ONNX");
    els.alertBanner.className = "alert-banner danger";
    els.alertTitle.textContent = "KHÔNG TẢI ĐƯỢC MÔ HÌNH";
    els.alertDesc.textContent =
      "Hãy mở qua HTTP server (python3 -m http.server 8000 --directory docs) thay vì mở trực tiếp file://.";
  }
}

window.addEventListener("DOMContentLoaded", init);
