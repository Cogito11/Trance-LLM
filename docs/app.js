"use strict";

const byId = id => document.getElementById(id);
const menu = document.querySelector(".menu");
const links = byId("links");
menu.hidden = false;
function showLinks(open) {
  menu.setAttribute("aria-expanded", String(open));
  links.classList.toggle("open", open);
}
menu.addEventListener("click", () => showLinks(!links.classList.contains("open")));
document.addEventListener("click", event => {
  if (!menu.contains(event.target)) showLinks(false);
});
document.addEventListener("focusin", event => {
  if (!menu.contains(event.target) && !links.contains(event.target)) showLinks(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && links.classList.contains("open")) {
    showLinks(false);
    menu.focus();
  }
});

// Keep the tour and the enlarged view on the same screen.
const screenImage = byId("screen");
const enlarge = byId("enlarge");
const descriptions = {
  chat: screenImage.alt,
  compare: "Two models explaining the same concept in the Compare view",
  train: "Training dashboard with a sample loss curve and run settings",
  tools: "Tool preferences with individual visibility and default state controls"
};
const buttons = Array.from(document.querySelectorAll("[data-view]"));
const viewer = byId("lightbox");
const picture = viewer.querySelector(".picture");
const image = picture.querySelector("img");
const zoom = byId("zoom-view");
let current = 0;

function setZoom(expanded) {
  picture.classList.toggle("zoomed", expanded);
  zoom.setAttribute("aria-label", expanded ? "Fit to window" : "Zoom in");
  zoom.querySelector("use").setAttribute("href", expanded ? "#expand" : "#zoom");
  picture.scrollLeft = Math.max(0, (picture.scrollWidth - picture.clientWidth) / 2);
  picture.scrollTop = 0;
}

function showScreenshot() {
  byId("view-name").textContent = buttons[current].textContent;
  image.src = screenImage.src;
  image.alt = screenImage.alt;
  setZoom(false);
}

function selectView(index) {
  current = (index + buttons.length) % buttons.length;
  const button = buttons[current];
  const key = button.dataset.view;
  buttons.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
  screenImage.alt = descriptions[key];
  enlarge.href = screenImage.src = "./assets/" + key + ".png";
  enlarge.setAttribute("aria-label", "Enlarge " + button.textContent + " screenshot");
  if (viewer.open) showScreenshot();
}

buttons.forEach((button, index) => {
  button.addEventListener("click", () => selectView(index));
  button.addEventListener("keydown", event => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    selectView(index + (event.key === "ArrowLeft" ? -1 : 1));
    buttons[current].focus();
  });
});

if (viewer.showModal) {
  enlarge.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    showScreenshot();
    viewer.showModal();
  });
  byId("prev").addEventListener("click", () => selectView(current - 1));
  byId("next").addEventListener("click", () => selectView(current + 1));
  byId("close-view").addEventListener("click", () => viewer.close());
  viewer.addEventListener("click", event => {
    if (event.target === viewer) viewer.close();
  });
  viewer.addEventListener("keydown", event => {
    if (picture.classList.contains("zoomed")) return; // Arrow keys pan the zoomed screenshot.
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    selectView(current + (event.key === "ArrowLeft" ? -1 : 1));
  });
  function toggleZoom() {
    setZoom(!picture.classList.contains("zoomed"));
    picture.focus({preventScroll: true});
  }
  zoom.addEventListener("click", toggleZoom);
  image.addEventListener("click", toggleZoom);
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
const reset = document.querySelector('[form="config"]');
reset.hidden = false;
byId("config").addEventListener("input", updateSize);
byId("config").addEventListener("reset", () => requestAnimationFrame(updateSize));
updateSize();

// Draw a static ribbon at the display resolution, leaving the center clear for the headline.
const wave = byId("wave");
function drawWave() {
  const ctx = wave.getContext("2d");
  if (!ctx) return;
  const w = wave.clientWidth, h = wave.clientHeight;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  if (wave.width === Math.floor(w * scale) && wave.height === Math.floor(h * scale)) return;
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
if ("ResizeObserver" in window) {
  new ResizeObserver(drawWave).observe(wave);
} else {
  window.addEventListener("resize", drawWave);
}
