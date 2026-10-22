// TensorEdge-Vision Real-Time Industrial Inspection Client

let currentImageData = null;
let currentPrediction = null;
let currentThreshold = 0.35;

document.addEventListener("DOMContentLoaded", () => {
  initEventListeners();
  loadSample('wafer_nominal');
});

function initEventListeners() {
  const fileInput = document.getElementById("file-input");
  fileInput.addEventListener("change", handleFileUpload);

  const thresholdSlider = document.getElementById("threshold-slider");
  thresholdSlider.addEventListener("input", (e) => {
    currentThreshold = parseFloat(e.target.value);
    document.getElementById("threshold-val").textContent = currentThreshold.toFixed(2);
    if (currentPrediction) {
      updateDefectOverlay();
    }
  });

  // Setup drag-and-drop
  const dropZone = document.getElementById("drop-zone");
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length > 0) {
      processFile(e.dataTransfer.files[0]);
    }
  });
}

function handleFileUpload(e) {
  if (e.target.files && e.target.files[0]) {
    processFile(e.target.files[0]);
  }
}

function processFile(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    currentImageData = e.target.result;
    document.querySelectorAll(".sample-btn").forEach(btn => btn.classList.remove("active"));
    runInference(file);
  };
  reader.readAsDataURL(file);
}

async function loadSample(sampleType) {
  document.querySelectorAll(".sample-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.sample === sampleType);
  });

  setLoading(true);
  try {
    const response = await fetch(`/api/sample/${sampleType}`);
    if (!response.ok) throw new Error("Failed to load sample");
    
    const blob = await response.blob();
    const file = new File([blob], `${sampleType}.png`, { type: "image/png" });
    
    const reader = new FileReader();
    reader.onload = (e) => {
      currentImageData = e.target.result;
      runInference(file);
    };
    reader.readAsDataURL(file);
  } catch (err) {
    console.error("Error loading sample:", err);
    setLoading(false);
  }
}

async function runInference(file) {
  setLoading(true);
  const formData = new FormData();
  formData.append("file", file);

  const t0 = performance.now();
  try {
    const response = await fetch(`/predict?return_heatmap=true`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);
    const data = await response.json();
    const clientRoundTripMs = performance.now() - t0;

    currentPrediction = data;
    renderResults(data, clientRoundTripMs);
  } catch (err) {
    console.error("Inference failed:", err);
    alert("Inference failed: " + err.message);
  } finally {
    setLoading(false);
  }
}

function renderResults(data, roundTripMs) {
  // Update HUD
  const score = data.anomaly_score;
  const isAnomalous = score >= currentThreshold;

  const statusBadge = document.getElementById("hud-status");
  statusBadge.textContent = isAnomalous ? "DEFECT DETECTED" : "PASS (NOMINAL)";
  statusBadge.className = `status-tag ${isAnomalous ? 'status-fail' : 'status-pass'}`;

  document.getElementById("hud-score").textContent = score.toFixed(4);
  document.getElementById("hud-latency").textContent = `${data.inference_time_ms.toFixed(1)} ms`;
  document.getElementById("hud-fps").textContent = `${(1000 / Math.max(data.inference_time_ms, 1)).toFixed(1)} FPS`;

  // Render Input Image
  const inputImg = document.getElementById("img-input");
  inputImg.src = currentImageData;

  // Render Heatmap & Overlay
  updateDefectOverlay();
}

function updateDefectOverlay() {
  if (!currentPrediction) return;

  const data = currentPrediction;
  const isAnomalous = data.anomaly_score >= currentThreshold;

  const statusBadge = document.getElementById("hud-status");
  statusBadge.textContent = isAnomalous ? "DEFECT DETECTED" : "PASS (NOMINAL)";
  statusBadge.className = `status-tag ${isAnomalous ? 'status-fail' : 'status-pass'}`;

  // Filter bounding boxes based on threshold
  const filteredBoxes = (data.defect_bounding_boxes || []).filter(
    b => b.confidence >= currentThreshold * 0.8
  );

  document.getElementById("hud-defects").textContent = filteredBoxes.length;

  const totalArea = filteredBoxes.reduce((acc, b) => acc + b.area, 0);
  document.getElementById("hud-area").textContent = `${totalArea} px²`;

  // Render raw heatmap
  const hmImg = document.getElementById("img-heatmap");
  if (data.heatmap_base64) {
    hmImg.src = `data:image/png;base64,${data.heatmap_base64}`;
  }

  // Draw overlay canvas
  const overlayCanvas = document.getElementById("canvas-overlay");
  const ctx = overlayCanvas.getContext("2d");
  const baseImg = new Image();
  baseImg.onload = () => {
    overlayCanvas.width = baseImg.width;
    overlayCanvas.height = baseImg.height;

    // Draw base overlay if provided, else draw input
    if (data.heatmap_base64) {
      const hm = new Image();
      hm.onload = () => {
        ctx.drawImage(baseImg, 0, 0);
        ctx.globalAlpha = 0.45;
        ctx.drawImage(hm, 0, 0);
        ctx.globalAlpha = 1.0;
        drawBoxes(ctx, filteredBoxes);
      };
      hm.src = `data:image/png;base64,${data.heatmap_base64}`;
    } else {
      ctx.drawImage(baseImg, 0, 0);
      drawBoxes(ctx, filteredBoxes);
    }
  };
  baseImg.src = currentImageData;

  // Populate Defect Telemetry Table
  renderDefectTable(filteredBoxes);
}

function drawBoxes(ctx, boxes) {
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 2;
  ctx.font = "bold 10px monospace";

  boxes.forEach((b, idx) => {
    const width = b.xmax - b.xmin;
    const height = b.ymax - b.ymin;
    ctx.strokeRect(b.xmin, b.ymin, width, height);

    ctx.fillStyle = "rgba(16, 185, 129, 0.9)";
    const label = `#${idx + 1} (${(b.confidence * 100).toFixed(0)}%)`;
    ctx.fillRect(b.xmin, Math.max(0, b.ymin - 14), ctx.measureText(label).width + 6, 14);

    ctx.fillStyle = "#000000";
    ctx.fillText(label, b.xmin + 3, Math.max(10, b.ymin - 3));
  });
}

function renderDefectTable(boxes) {
  const tbody = document.getElementById("defect-table-body");
  tbody.innerHTML = "";

  if (boxes.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" style="text-align:center; color:var(--text-muted);">No localized defect regions exceeding threshold.</td></tr>`;
    return;
  }

  boxes.forEach((b, idx) => {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>#${idx + 1}</td>
      <td>[${b.xmin}, ${b.ymin}] - [${b.xmax}, ${b.ymax}]</td>
      <td>${b.area} px</td>
      <td>${(b.confidence * 100).toFixed(1)}%</td>
      <td><span class="status-tag status-fail">ANOMALOUS</span></td>
    `;
    tbody.appendChild(row);
  });
}

function setLoading(isLoading) {
  document.querySelectorAll(".loading-spinner").forEach(spinner => {
    spinner.style.display = isLoading ? "block" : "none";
  });
}
