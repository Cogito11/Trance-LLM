"use strict";

const byId = id => document.getElementById(id);
const screenImage = byId("screen");
const caption = byId("caption");
const enlarge = byId("enlarge");
const views = {
  chat: [caption.textContent, screenImage.alt],
  compare: ["Send a prompt to two models in turn, then compare their answers side by side.",
            "Two models explaining the same concept in the Compare view"],
  train: ["Follow training and validation loss as your own model learns from text.",
          "Training dashboard with a sample loss curve and run settings"],
  tools: ["Choose which tools show up in Chat and which start enabled.",
          "Tool preferences with individual visibility and default state controls"]
};

const buttons = document.querySelectorAll("[data-view]");
for (const button of buttons) {
  button.addEventListener("click", () => {
    const key = button.dataset.view;
    for (const item of buttons) item.setAttribute("aria-pressed", String(item === button));
    [caption.textContent, screenImage.alt] = views[key];
    enlarge.href = screenImage.src = "./assets/" + key + ".png";
  });
}

const viewer = byId("lightbox");
if (viewer.showModal) {
  const picture = viewer.querySelector("img");
  enlarge.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    picture.src = screenImage.src;
    picture.alt = screenImage.alt;
    viewer.showModal();
  });
  viewer.addEventListener("click", event => {
    if (event.target !== picture) viewer.close();
  });
}

// Match the native Transformer in gui/config_builder.py. Count weights, not optimizer state.
function updateSize() {
  const [layers, d, context] = ["layers", "width", "context"].map(id => {
    const value = byId(id).valueAsNumber;
    byId(id + "Value").value = value.toLocaleString("en-US");
    return value;
  });
  const vocab = 1024;
  const f = 4 * d;
  const params = 2*vocab*d + context*d + 2*d + vocab + layers*(4*d*d + 2*d*f + 9*d + f);
  byId("params").textContent = (params / 1e6).toFixed(2) + "M";
  byId("size").textContent = (params * 4 / 1048576).toFixed(1) + " MiB";
}
byId("config").addEventListener("input", updateSize);
updateSize();

// Draw a static ribbon at the display resolution, leaving the center clear for the headline.
const wave = byId("wave");
function drawWave() {
  const ctx = wave.getContext("2d");
  if (!ctx) return;
  const w = wave.clientWidth, h = wave.clientHeight;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  wave.width = w * scale;
  wave.height = h * scale;
  ctx.scale(scale, scale);
  const ink = ctx.createLinearGradient(0, 0, w, 0);
  ink.addColorStop(0, "#39dcc6");
  ink.addColorStop(.12, "#5dffe0");
  ink.addColorStop(.32, "#39dac000");
  ink.addColorStop(.68, "#627dff00");
  ink.addColorStop(.88, "#7998ff");
  ink.addColorStop(1, "#8870ff");
  ctx.strokeStyle = ink;
  ctx.lineWidth = .85;
  for (let line = 0; line < 64; line++) {
    const t = line / 63;
    ctx.globalAlpha = (.12 + .32 * t ** 3) * Math.min(1, (w / 900) ** 2);
    ctx.beginPath();
    for (let x = 0; x <= w + 3; x += 3) {
      const u = x / w;
      const y = .57 + .13 * Math.sin(19*u - 1.3 + 3*t)
                    + .16 * Math.sin(11*u + .7 - 4*t)
                    + .05 * Math.cos(32*u - 2*t);
      ctx.lineTo(x, y * h);
    }
    ctx.stroke();
  }
}
drawWave();
window.addEventListener("resize", drawWave);
