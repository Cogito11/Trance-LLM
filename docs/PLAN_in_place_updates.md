# Plan: in-place updates

**Verdict: feasible for the Linux AppImage, and not very hard. Not worth attempting for source checkouts, and
not yet possible for Windows.** The app already has most of the groundwork; the missing pieces are mainly in how
releases are published, not in the GUI.

## Where things stand (0.7.1)

Done in this change:

- The version is shown at the top of More → Settings, with how this copy was installed. `gui/version.py` reports
  `install_kind()` (AppImage / packaged app / source) and `can_update_in_place()`, which is true only for an AppImage
  in a writable folder. That is the one question an updater has to ask first.
- The version already has a single source, `APP_VERSION` in `gui/__init__.py`; the build scripts and the AppImage file
  name both derive from it.

Already true and helpful:

- **Everything the user owns lives outside the AppImage** (`configs/`, `data/`, `models/`, chat history), so replacing
  the one file cannot lose data.
- `tools/build_appimage.py` already produces `<name>.sha256` and a JSON manifest, and already publishes by renaming a
  finished temporary file into place so a mounted copy keeps its inode. The same rename is exactly how a running
  AppImage can safely replace itself on Linux.
- The packaging uses `appimagetool` 1.9.1, which supports embedded update information.

## What is missing

1. **Releases do not publish the AppImage by itself.** Both release workflows attach only zips (`trance-<tag>-linux-x86_64.zip`
   holding the AppImage, the `trance` engine and the three project folders). An updater would have to download and
   unpack the whole zip, then take just the AppImage from it. Publishing the bare AppImage and its `.sha256` as separate
   release assets removes that.
2. **No checksum is published with a release.** The `.sha256` is built but never uploaded, so a downloaded update could
   not be verified. (Same-origin hashes only catch corruption, not a compromised release; see Security below.)
3. **No update metadata is embedded.** Building with `appimagetool -u gh-releases-zsync|Cogito11|Trance-LLM|latest|TranceLLM-*-x86_64.AppImage.zsync`
   and uploading the `.zsync` file would allow delta updates, so an update downloads only what changed instead of the
   whole bundle (Qt, Python and cuBLAS make the AppImage large).
4. **Version comparison.** Tags look like `v12` or `v0.14`, while `APP_VERSION` is `0.7.1`. The tagged workflow should
   check that the tag and `APP_VERSION` agree, and the updater should compare parsed versions, never strings. The
   rolling release is a replaced pre-release and has no version to compare, so it must be ignored: only tagged
   releases count.
5. **Windows has no packaged GUI today** (the release is `trance.exe`, the cuBLAS DLLs and folders; the GUI runs from
   source). A running `.exe` also cannot overwrite itself, so Windows needs a helper process to swap files after exit.
   Not worth building before there is a frozen Windows GUI.

## Proposed design (AppImage only)

1. **Check** (user-initiated only): a *Check for updates* button beside the version badge. One request to
   `https://api.github.com/repos/Cogito11/Trance-LLM/releases/latest`; unauthenticated limits (60/hour per IP) are fine
   for a manual button. No check at launch, because the README promises the app makes no network requests on its own.
2. **Offer**: show the new version and its release notes; do nothing until the user accepts.
3. **Download** the new AppImage and its `.sha256` next to the running one as `.TranceLLM-<v>.AppImage.part` (same folder,
   so the final rename is atomic on one filesystem). Reuse the resumable, verified downloader in `gui/huggingface.py`;
   it is generic apart from the URL layout.
4. **Verify** SHA-256 (and, ideally, a signature; see Security), then `chmod +x`.
5. **Swap**: `os.replace(new, $APPIMAGE_path)`. The running process keeps its old inode, so nothing breaks mid-session.
   Offer *Restart now*, which re-executes the new file with the same arguments.
6. **Guards**: refuse while a training run or a download is active (detached training workers launch their own AppImage
   runtime, so swap only when none is running); keep the previous AppImage as `.previous` for one-step rollback;
   if the folder is not writable (for example a root-owned location), say so and link to the download page instead.

## Security

A hash published beside the file only protects against a damaged download, not a tampered release. Before shipping
auto-install, sign releases (for example minisign / ed25519) and embed the public key in the app, so a compromised
release page cannot push code. Updates run code with the user's privileges, so this is the part not to skip.

## Rough effort

These are estimates, not measurements.

| Piece | Size |
|---|---|
| Publish bare AppImage + `.sha256` (+ `.zsync`) as release assets, tag/version check in CI | small, about half a day |
| Update check, version compare, UI (button, dialog, progress) | about a day |
| Download, verify, atomic swap, restart, guards, rollback | about a day, plus testing on a real AppImage |
| Signing and key handling | about a day, mostly process rather than code |
| Windows | a separate project; needs a frozen GUI first |

The riskiest step is the swap-and-restart on real hardware (FUSE-less systems using `--appimage-extract-and-run`, read-only
folders, and a training worker running at the time), none of which can be exercised in CI; plan manual testing there.
