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

// Use the exact files in a single published release. The static links still work
// without JavaScript or when the GitHub API is rate limited.
const releaseFiles = {
  setup: /^TranceLLM-[\w.+-]+-windows-x86_64-setup\.exe$/,
  winzip: /^trance(?:-v[\w.+-]+)?-windows-x86_64\.zip$/,
  appimage: /^TranceLLM-[\w.+-]+-x86_64\.AppImage$/,
  deb: /^trance-llm_[\w.+~-]+_amd64\.deb$/,
  linuxzip: /^trance(?:-v[\w.+-]+)?-linux-x86_64\.zip$/
};

function detectSystem(userAgent) {
  if (/Android|iPhone|iPad|CrOS|arm64|aarch64|armv\d/i.test(userAgent)) return "";
  if (/Windows NT/i.test(userAgent) && /Win64|WOW64|x64/i.test(userAgent)) return "windows";
  return /Linux.*(?:x86_64|amd64)/i.test(userAgent) ? "linux" : "";
}

function selectRelease(releases) {
  if (!Array.isArray(releases)) return null;
  const choices = releases.filter(r => r && !r.draft && Array.isArray(r.assets) &&
    (r.tag_name === "rolling" || (!r.prerelease && /^v[\w.+-]+$/.test(r.tag_name))));
  choices.sort((a,b) => Number(a.tag_name === "rolling") - Number(b.tag_name === "rolling") ||
    Date.parse(b.published_at) - Date.parse(a.published_at));
  for (const release of choices) {
    const files = {};
    for (const [key, pattern] of Object.entries(releaseFiles)) {
      const file = release.assets.find(a => a.state === "uploaded" && a.size > 0 && pattern.test(a.name));
      if (file) files[key] = file;
    }
    if (files.setup && files.appimage && files.deb) return {tag: release.tag_name, files};
  }
  return null;
}

function highlightPlatform() {
  const os = detectSystem(navigator.userAgent);
  if (!os) return;
  const card = document.querySelector('[data-platform="' + os + '"]');
  card.classList.add("recommended");
  card.querySelector("h3 small").hidden = false;
  for (const link of card.querySelectorAll("a")) link.classList.remove("featured");
  card.querySelector("a:not([hidden])")?.classList.add("featured");
}

async function resolveDownloads() {
  highlightPlatform();
  const status = byId("release-status");
  status.textContent = "Showing rolling previews while checking for a stable release…";
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), 7000);
  try {
    const response = await fetch("https://api.github.com/repos/Cogito11/Trance-LLM/releases?per_page=20", {signal: abort.signal});
    if (!response.ok) throw new Error();
    const release = selectRelease(await response.json());
    if (!release) throw new Error();
    for (const link of document.querySelectorAll("[data-package]")) {
      const asset = release.files[link.dataset.package];
      link.hidden = !asset;
      if (!asset) continue;
      link.href = "https://github.com/Cogito11/Trance-LLM/releases/download/" +
        encodeURIComponent(release.tag) + "/" + encodeURIComponent(asset.name);
      link.querySelector(".bytes").textContent = Math.ceil(asset.size / 1048576) + " MiB";
    }
    status.textContent = release.tag === "rolling" ? "Rolling build · Preview releases may be unstable" :
      "Stable release · " + release.tag;
    highlightPlatform();
  } catch {
    status.textContent = "Release details unavailable. These portable ZIPs are rolling previews.";
  } finally {
    clearTimeout(timer);
  }
}
resolveDownloads();
