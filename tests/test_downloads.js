// Run with node --test tests/test_downloads.js. No network or browser needed.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(__dirname + "/../docs/app.js", "utf8");
const html = fs.readFileSync(__dirname + "/../docs/index.html", "utf8");
const downloads = source.slice(source.indexOf("const releaseFiles"), source.lastIndexOf("resolveDownloads();"));
const names = ["TranceLLM-1.2.3-windows-x86_64-setup.exe", "trance-v1.2.3-windows-x86_64.zip",
  "TranceLLM-1.2.3-x86_64.AppImage", "trance-llm_1.2.3_amd64.deb", "trance-v1.2.3-linux-x86_64.zip"];
const stable = {tag_name: "v1.2.3", assets: names.map(name => ({name, size: 1048576, state: "uploaded"}))};
const rolling = {tag_name: "rolling", prerelease: true,
  assets: stable.assets.map(a => ({...a, name: a.name.replace("-v1.2.3-", "-")}))};
const {selectRelease, detectSystem} = vm.runInNewContext(downloads + "\n({selectRelease, detectSystem})");

test("recommend only supported desktop platforms", () => {
  assert.equal(detectSystem("Windows NT 10.0; Win64; x64"), "windows");
  assert.equal(detectSystem("X11; Linux x86_64"), "linux");
  for (const ua of ["Windows NT 10.0; ARM64", "Linux aarch64", "Linux x86_64; Android", "Macintosh"])
    assert.equal(detectSystem(ua), "");
});

test("prefer complete stable releases and never mix assets across versions", () => {
  const incomplete = {...stable, assets: stable.assets.slice(1)};
  assert.equal(selectRelease([rolling, stable]).tag, stable.tag_name);
  assert.equal(selectRelease([incomplete, rolling]).tag, "rolling");
  assert.equal(selectRelease([incomplete, {...stable, draft: true}, {...stable, prerelease: true}]), null);
  assert.equal(selectRelease({message: "limit reached"}), null);
});

test("populate direct links from release assets and preserve rolling ZIPs on failure", async () => {
  for (const release of [stable, rolling, null]) {
    const links = [...html.matchAll(/<a data-package="(\w+)"([^>]*)>/g)].map(([, key, attrs]) => ({
      dataset: {package: key}, hidden: attrs.includes("hidden"), href: attrs.match(/href="([^"]+)"/)?.[1],
      querySelector: () => ({})
    }));
    const status = {};
    await vm.runInNewContext(downloads + "\nresolveDownloads()", {
      document: {querySelectorAll: () => links}, navigator: {userAgent: ""}, byId: () => status,
      fetch: async () => ({ok: Boolean(release), json: async () => [release]}), AbortController, setTimeout, clearTimeout
    });
    const visible = links.filter(link => !link.hidden).map(link => link.href);
    const expected = release ? release.assets : rolling.assets.filter(a => a.name.endsWith(".zip"));
    assert.deepEqual(visible, expected.map(a =>
      "https://github.com/Cogito11/Trance-LLM/releases/download/" + (release || rolling).tag_name + "/" + a.name));
    assert.match(status.textContent, release === stable ? /Stable release/ : /rolling/i);
  }
});
