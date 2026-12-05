const video = document.getElementById("video");
const canvas = document.getElementById("stage");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");
const wordEl = document.getElementById("mood-word");
const metaEl = document.getElementById("mood-meta");
const barsEl = document.getElementById("bars");
const othersEl = document.getElementById("others");
const startBtn = document.getElementById("start");
const snapBtn = document.getElementById("snap");
const fileInput = document.getElementById("file");

const grab = document.createElement("canvas");
const grabCtx = grab.getContext("2d");

let stream = null;
let running = false;
let inflight = false;
let latest = null;
let lastSent = 0;
let mode = "idle";
let requestId = 0;

canvas.width = 960;
canvas.height = 600;
drawIdle();

startBtn.addEventListener("click", () => {
  if (running) stopCamera();
  else startCamera();
});

snapBtn.addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = canvas.toDataURL("image/jpeg", 0.92);
  link.download = "mood.jpg";
  link.click();
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files && fileInput.files[0];
  if (file) loadStill(file);
});

async function startCamera() {
  requestId += 1;
  if (running) stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 } },
      audio: false,
    });
  } catch (error) {
    setStatus("Camera permission was blocked, or no camera is available.");
    return;
  }
  video.srcObject = stream;
  await video.play();
  canvas.width = video.videoWidth || 960;
  canvas.height = video.videoHeight || 600;
  running = true;
  mode = "live";
  latest = null;
  startBtn.textContent = "Stop camera";
  setStatus("Looking for a face...");
  requestAnimationFrame(tick);
}

function stopCamera() {
  running = false;
  mode = "idle";
  requestId += 1;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  inflight = false;
  startBtn.textContent = "Start camera";
  latest = null;
  drawIdle();
  renderReadout(null);
  setStatus("Camera is off.");
}

function tick(now) {
  if (!running) return;
  drawMirroredFrame();
  if (!inflight && now - lastSent > 160) {
    lastSent = now;
    sendBlob(snapshot());
  }
  if (latest) drawFaces(latest);
  requestAnimationFrame(tick);
}

function drawMirroredFrame() {
  ctx.save();
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  ctx.restore();
}

function drawIdle() {
  ctx.fillStyle = "#100e0c";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#a89b8c";
  ctx.font = "18px Segoe UI, sans-serif";
  ctx.fillText("Start the camera or upload a photo.", 28, 48);
}

async function loadStill(file) {
  requestId += 1;
  if (running) stopCamera();
  const url = URL.createObjectURL(file);
  try {
    const image = await fileToImage(url);
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    ctx.drawImage(image, 0, 0);
  } catch (error) {
    setStatus("Could not read that image.");
    return;
  } finally {
    URL.revokeObjectURL(url);
  }
  mode = "still";
  latest = null;
  setStatus("Reading the photo...");
  await sendBlob(snapshot());
}

function fileToImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Could not read that image."));
    image.src = url;
  });
}

function snapshot() {
  grab.width = canvas.width;
  grab.height = canvas.height;
  grabCtx.drawImage(canvas, 0, 0);
  return new Promise((resolve) => grab.toBlob(resolve, "image/jpeg", 0.8));
}

async function sendBlob(blobPromise) {
  const id = ++requestId;
  inflight = true;
  try {
    const blob = await blobPromise;
    if (!blob || id !== requestId) return;
    const body = new FormData();
    body.append("frame", blob, "frame.jpg");
    const response = await fetch("/api/detect", { method: "POST", body });
    if (id !== requestId || mode === "idle") return;
    if (!response.ok) {
      setStatus("The detector could not read that frame.");
      return;
    }
    const data = await response.json();
    latest = data;
    if (mode === "still") drawFaces(data);
    renderReadout(data);
    const count = data.faces.length;
    const timing = Number(data.inference_ms).toFixed(0);
    if (count === 0) setStatus(`No face found. ${timing} ms`);
    else setStatus(`${count} face${count === 1 ? "" : "s"} · ${timing} ms`);
  } catch (error) {
    if (id === requestId) setStatus("Lost the connection to the local detector.");
  } finally {
    if (id === requestId) inflight = false;
  }
}

function drawFaces(data) {
  const scaleX = canvas.width / data.width;
  const scaleY = canvas.height / data.height;
  ctx.lineWidth = 3;
  ctx.font = "600 18px Segoe UI, sans-serif";
  data.faces.forEach((face) => {
    const [x, y, w, h] = face.box;
    const left = x * scaleX;
    const top = y * scaleY;
    const width = w * scaleX;
    const height = h * scaleY;
    ctx.strokeStyle = face.color;
    ctx.strokeRect(left, top, width, height);
    const text = `${face.headline}  ${Math.round(face.confidence * 100)}%`;
    const pad = 6;
    const metrics = ctx.measureText(text);
    const boxTop = Math.max(0, top - 30);
    ctx.fillStyle = face.color;
    ctx.fillRect(left, boxTop, metrics.width + pad * 2, 26);
    ctx.fillStyle = "#1a1612";
    ctx.fillText(text, left + pad, boxTop + 18);
  });
}

function renderReadout(data) {
  const face = data && data.faces[0];
  if (!face) {
    wordEl.textContent = "—";
    wordEl.style.color = "";
    metaEl.textContent = data ? "No face in this frame." : "Waiting for a face.";
    barsEl.innerHTML = "";
    othersEl.innerHTML = "";
    return;
  }
  wordEl.textContent = face.headline;
  wordEl.style.color = face.color;
  metaEl.textContent = `${Math.round(face.confidence * 100)}% confidence`;
  barsEl.innerHTML = face.scores
    .map((item) => {
      const width = Math.max(0, Math.min(100, item.score * 100));
      return `<li>
        <span>${escapeHtml(item.label)}</span>
        <span class="track"><span class="fill" style="width:${width}%;background:${item.color}"></span></span>
        <span class="pct">${Math.round(item.score * 100)}%</span>
      </li>`;
    })
    .join("");
  othersEl.innerHTML = data.faces
    .slice(1)
    .map((item, index) => {
      const line = `Face ${index + 2}: ${item.headline} · ${Math.round(item.confidence * 100)}%`;
      return `<li>${escapeHtml(line)}</li>`;
    })
    .join("");
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function setStatus(text) {
  statusEl.textContent = text;
}
