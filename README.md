# Trance LLM

Trance LLM is a local desktop app for training small language models and chatting with them, built around an educational, GPU-accelerated decoder-only Transformer written in CUDA and C. It also chats with standard **GGUF** models through llama.cpp, so one app covers both the models you train yourself and the ones the rest of the ecosystem uses.

- **The engine** (`trance.cu`) is a from-scratch GPT: byte-level BPE tokenizer, learned position embeddings, pre-norm LayerNorm blocks, multi-head causal attention, GELU, cross-entropy and Adam, all on the GPU. Matrix multiplication uses cuBLAS; the tokenizer, configuration, sampling and command line run on the CPU. It needs only `nvcc`, the CUDA Toolkit and cuBLAS.
- **The desktop app** (`gui/`, PySide6) provides streaming chat with saved history, side-by-side model comparison, a training dashboard with checkpointed stop and resume, a config builder, a model browser and Hugging Face search, runtime management, and a bundled library of offline articles that explain how it all works.

Everything runs on your computer. The app makes no network requests on its own; see [Privacy](#privacy).

---

## Contents

- [Download and run](#download-and-run)
- [Updating](#updating)
- [Run from source](#run-from-source)
- [The desktop app](#the-desktop-app)
- [Training a model](#training-a-model)
- [Command line](#command-line)
- [Architecture](#architecture)
- [Building and releasing](#building-and-releasing)
- [Testing](#testing)
- [Project layout](#project-layout)
- [Learning more](#learning-more)

---

## Download and run

[Download TranceLLM for Windows or Linux](https://cogito11.github.io/Trance-LLM/#download). The website recommends a platform and links to the release files on GitHub.

| You are on | Download | Updates from Settings |
|---|---|---|
| Windows | `TranceLLM-<version>-windows-x86_64-setup.exe`, the installer | Yes: it runs the newer installer for you |
| Debian or Ubuntu 24.04+ | `trance-llm_<version>_amd64.deb`: `sudo apt install ./trance-llm_<version>_amd64.deb` | Yes: it installs the newer package through apt (a password prompt appears) |
| Any other Linux x86_64 | `TranceLLM-<version>-x86_64.AppImage`, one file | Yes: it replaces the file |
| Windows x64 | Portable ZIP | Yes, in a writable folder with Windows PowerShell |
| Linux x86_64 | Portable ZIP | Yes, for the AppImage inside the ZIP |

The Windows installer installs for the current user only (no administrator prompt) into `%LOCALAPPDATA%\Programs\Trance LLM`. The `.deb` installs into `/opt/trance-llm` with a `trance-llm` command and a menu entry. On first launch, both suggest **Documents/TranceLLM**. Portable versions suggest a single **TranceLLM** folder next to the executable. You can choose another location before any home folders are created. Updates and uninstallers leave the home alone.

The portable ZIPs include the desktop app, command-line engine and license.

- `trance-linux-x86_64.zip` includes the AppImage and `trance`.
- `trance-windows-x86_64.zip` includes `TranceLLM.exe`, its required `_internal` folder, `trance.exe` and the cuBLAS DLLs. Keep `_internal` beside the executable. The CUDA Toolkit is not required.

The **rolling** pre-release is published manually from `main` and may be unstable. It is also where the in-app updater looks (see [Updating](#updating)). Tagged releases (`v*`) carry the version in their zip names and are the stable choice.

An NVIDIA GPU with a current driver is required for training and for Trance models. GGUF models can run on the CPU or other GPUs through llama.cpp.

### The Linux AppImage

The AppImage bundles Python, Qt, the engine and the cuBLAS libraries, so it needs no Python environment and no CUDA compiler. Extract the zip anywhere, make the file executable and double-click it, or launch it from a terminal:

```bash
chmod +x TranceLLM-<version>-x86_64.AppImage
./TranceLLM-<version>-x86_64.AppImage
```

- **Home folder.** The AppImage uses the location chosen at setup, independent of the working directory. See [Where data lives](#where-data-lives). Keep each model’s `.bin` and `.bin.tok` files together.
- **FUSE.** If the system cannot mount AppImages, install FUSE 2 (`sudo apt install libfuse2t64` on Ubuntu 24.04) or add `--appimage-extract-and-run`.
- **Graphics libraries.** The AppImage uses the machine's own OpenGL stack, so it needs `libGL.so.1` and `libEGL.so.1` (`sudo apt install libgl1 libegl1` on a minimal install). Without them the app says so in plain words instead of printing a traceback.
- **Checking a build.** A locally built AppImage comes with a `.sha256` file: run `sha256sum -c` on it from the `dist/` folder.

The Linux build is produced on Ubuntu 24.04 (glibc 2.39). Older distributions have not been verified, and it is x86_64 only.

Training survives closing the window: each training job is owned by a detached supervisor, and reopening the app with the same project reconnects to it.

### Updating

**Settings > About > Updates** shows **Check for updates**, **Download update** and **Restart to update** as needed. Nothing is checked until you press the first button, and nothing is installed until you press the last. A check fetches a small manifest from the rolling release. The app offers an update when the published version is higher than your installed version.

- **Windows installer:** the app closes, the installer runs quietly over the existing copy and the app opens again.
- **.deb:** the app closes, your desktop asks for your password (`pkexec apt-get install`) and the app opens again. If your system has no `pkexec`, the card shows the `sudo apt install` command to run yourself.
- **AppImage:** the new AppImage replaces the original file at the same path, so existing shortcuts keep working. The filename stays the same even if it contains an older version number. Check **About** for the running version. The updater keeps the old file as `<name>.previous` until the new version has run for 30 seconds.
- **Windows portable ZIP** updates in the same writable folder using Windows PowerShell. It replaces the desktop executable, its `_internal` folder, the command-line engine, bundled CUDA libraries and license. Keep your files outside `_internal`. If replacement fails, the updater tries to restore the previous program. Older copies without this feature need one manual ZIP upgrade first.
- **Linux portable ZIP** uses the AppImage updater. The standalone command-line engine stays at its existing version.
- **Source checkouts** show the available version. Update the checkout with Git.

Finish training, downloads and replies before choosing Restart to update. The app checks the package size and SHA-256 against the release manifest after download and again before installation. Interrupted transfers can resume. Manifest signature verification is enabled only in builds with an `UPDATE_PUBLIC_KEY` in [gui/__init__.py](gui/__init__.py). This source tree leaves that key empty.

---

## Run from source

Build the engine, set up the GUI environment and start the app:

```bash
nvcc -O3 -o trance trance.cu -lcublas
./tools/setup_gui.sh      # creates .venv-gui and installs gui/requirements.txt; never uses sudo
./trance-gui
```

If CUDA rejects a newer system GCC, point `nvcc` at an older one, for example `nvcc -ccbin g++-12 -std=c++14 -O3 -o trance trance.cu -lcublas`.

`./trance-gui` works from any current directory and suggests `TranceLLM/` inside the checkout on first launch. The native engine stays in the checkout even if your home is elsewhere. Rebuild `trance` whenever it predates the engine protocol the app expects. Opening the app never starts training, and a single-instance lock keeps two windows from overwriting the same chat history.

On Windows, create a virtual environment, install `gui/requirements.txt`, build `trance.exe` and run `python -m gui` from the project root. Windows is not verified from source. Cancelling a reply there restarts the engine process, where on Linux the loaded model is kept.

Run `./trance test` before trusting a build; see [Testing](#testing).

---

## The desktop app

The sidebar has a **Chat / Train / More** switcher, and the list below it follows the section. Each section reopens the last page you used in it.

| Section | Pages |
|---|---|
| **Chat** | New chat, Temporary chat, a search box and the saved conversations |
| **Train** | Train, Configs, Compare and Recent runs |
| **More** | Settings, My models, Find models, Downloads, Runtimes and Documentation |

A status card at the bottom shows whether the engine is idle, ready, generating or training, with the GPU's name beneath it. Both side panels collapse; **Ctrl+B** toggles the sidebar and **Ctrl+Shift+B** the generation panel. The window can be narrowed enough to snap to half of a 1920 px screen, and if the generation panel would not fit it closes by itself.

**Chat.** Pick a model with the button under the message box, left of Send; picking loads it, and only one chat model is in memory at a time (Eject is in the picker). Replies stream and are rendered as markdown, with language-aware code highlighting, callouts and readable math, and a reply in one chat keeps streaming while you read another. You can copy, edit, branch and delete single messages, stop a reply, keep temporary chats that never touch history, and branch or duplicate saved ones. Drag saved chats into nested folders and reorder them in the sidebar. Long chats get a column of ticks down the side for jumping between messages. A reply's links to its own sections work. **Documents** (PDF, DOCX, PPTX, XLSX, plain text, Markdown, code, CSV and JSON) can be attached to any model that writes: each is copied into the chat's workspace, and small ones also send their extracted text straight into the model's context (a setting turns that off). A **Think** toggle controls reasoning for GGUF models whose template supports it, with Low, Medium and High levels where the model has them; the reasoning shows in a collapsible box above the reply. **Pictures and speech** work with GGUF models that come with a multimodal projector (`mmproj-*.gguf` beside the model): vision models can be sent pictures (the round + button, paste or drop), text-to-speech models turn a message into audio, and a model such as LFM3-Audio writes a reply and speaks it. Spoken replies play inside the app and can be downloaded. Speech models get reference-voice cloning, language and speed options; Find models downloads a model's projector with it. The **Generation** tab has the same layout for every model: sampling (temperature, top P, top K, seed), output (max tokens, thinking, voice) and the context window, with sliders and input boxes. Settings that do not apply to the loaded model are dimmed rather than hidden. Each GGUF model starts from the sampling values its file or authors recommend, remembers your changes, and applies a new context size with **Apply and reload**. The article *Chatting: features and shortcuts* covers all of it.

**Voice memos.** Choose **+ → Voice memo** with an audio-capable chat model like LFM3 Omni. Record up to six one-minute clips per message (32 MiB combined). Preview, pause or remove each inline waveform card before sending. Sent memos are saved in `Chats/media/`. The same menu offers **Image** and **File**.

**Dictation and Read aloud.** Both controls appear by default and can be hidden individually. Choose each runtime and model independently in **More → Runtimes → Speech**. The microphone adds text to your draft. The speaker beneath a message starts playback when the first part is ready. Follow the estimated word highlight, pause, resume or jump 10 seconds in either direction within the audio generated so far. Audio stays in memory.

- **llama.cpp** supports compatible GGUF models such as LFM3-Omni with its matching projector. The separate speech server uses the GPU when available and unloads after two idle minutes.
- **Live English dictation** uses [Moonshine Streaming](https://github.com/handy-computer/transcribe.cpp/blob/v0.6.0/docs/models/moonshine-streaming.md). In **More → Runtimes → Speech**, download the shared Whisper / Moonshine runtime and a Tiny, Small or Medium model. Select **Moonshine Streaming** in **Runtimes → Speech**. Dimmed words can change while you speak. Stop to finalize your draft. Whisper and llama.cpp still transcribe after recording.
- **Whisper and Piper** are optional CPU alternatives on Linux and Windows x86-64. Open **More → Runtimes → Speech** to download [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp/releases/tag/v0.6.0) with a [Whisper model](https://huggingface.co/handy-computer/whisper-base-gguf) or [standalone Piper](https://github.com/rhasspy/piper/releases/tag/2023.11.14-2) with a [voice](https://huggingface.co/rhasspy/piper-voices). Choose the active runtime and model directly below the downloads. Whisper detects the language automatically unless you choose a language there. In **More → My models**, search and filter by format or speech capability to select or delete a model or voice. Models stay in `Models/Whisper`, `Models/Moonshine` and `Models/Piper` when a runtime is removed. Check the voice model card for its license.

**Loading settings.** Enable **Open Loading Settings Upon Selection** at the bottom of the model picker to choose context, GPU layers, KV cache precision and cache placement before loading a GGUF model. These settings are saved per model and are also available under **Generation → Model → Apply and reload**. The status bar shows prompt processing progress when the engine reports it.

**Tool profiles** start with **Use Defaults** as the only choice. In the chat’s **Tools** sidebar, set the switches you want, choose **Save current selection…** and name the profile to reuse it across chats. You can overwrite, rename or delete your profiles. **Use Defaults** always restores this chat’s tool defaults. Hidden tools stay off, and profiles leave shared context and approvals unchanged.

**More → Tools** controls which tools appear in the sidebar and which start enabled. Hiding a tool also turns it off. In chat, **All** and **None** change the visible switches in one section. These chat-specific choices last until you close the app. Set the shared tool call limit and default file approval policy here. By default you review file changes. The sidebar can override that choice for one chat.

**Workspace approval** offers *Always ask for approval* (default), *Auto Review* and *Always approve*. Auto Review uses the loaded model in a fresh, tool-free context to approve a file change, ask you or reject it. The review appears under **Worked**. Failed or incomplete reviews ask you. The model can make mistakes and edits cannot be undone. Terminal reviews are advisory and commands always require your approval.

**Tools → Shared Context** lets you share the local date and time, time zone, context usage, model details, hardware, generation settings and conversation details independently. Each switch starts off and previews what it will share when enabled. The app adds the selected details to new and regenerated prompts in this chat only.

**Tools → Workspace and Utilities** lets a GGUF model use tools, each with its own switch, all off at first. The *Workspace* file tools can list, search, read, create, edit and rename text files, and create folders, in one folder and nowhere else: the chat's own (`Workspace/<chat>/`), another workspace, or a folder you choose on your computer. Attached files are copied to its `attachments/` folder, where the model can work on them like any other file; your originals are never touched. A vision model can use *Read files* to look at a picture there again. Deleting a chat asks what to do with its files, and Settings lists every workspace to export or delete. Workspace changes follow your approval setting. *Utilities* are a calculator, unit converter, date arithmetic, random numbers, a word and character counter, a JSON formatter and validator, and CSV/Excel analysis (all offline), a tool that names the chat, and *Ask a question*. The model can offer a recommended choice and alternatives above your draft. Select one, write your own answer or decline. A slider sets how many tool calls one reply can make (1 to 64, 20 at first), and a collapsible activity log shows each call, reasoning block and intermediate response in order. The article *Chatting: features and shortcuts* has the details.

**Tools → Timers & tasks** provides countdowns, local alarms, a stopwatch and approved one-time or recurring prompts. Reminders have a popup with snooze and dismiss. Pending prompts appear below the conversation for editing and cancellation. Only tasks in saved chats survive restarts. Nothing runs while the app is closed and missed occurrences are skipped.

**Tools → Chats & models** can list saved chats and local chat models, retrieve a reply, start a conversation or send a prompt to another chat. **Consult model** automatically reuses the loaded model with a fresh prompt and optional role, up to three times per turn. Consultations have no chat history or tools. Switching models or sending prompts to other chats requires approval. TranceLLM returns to the original model afterward.

**Search** finds literal matches in supplied text, a file, a subfolder or the whole workspace. It can return matching excerpts without **Read files**. Enable **Read files** for surrounding lines, line ranges, long-line continuation, PDF pages, slides and worksheets. **Edit files** can propose up to 32 non-overlapping replacements in one file for a single approval. If any replacement fails validation, the file stays unchanged.

**Create documents** writes new PDFs, Word documents, PowerPoint slides and Excel spreadsheets. **Read files** and **Search** extract text from the same formats. Scanned pages require OCR before import.

**Terminal command** is off by default. After you confirm enablement, the model can propose a command, explain what it does and say why it needs it. Review or edit the command and choose **Run once** to execute it. File auto-approval never approves a command. Click **View script** to inspect recognized workspace scripts before running them.

Commands run directly in the working folder with your permissions, using Bash on Linux or Windows PowerShell on Windows. They can access the network and change files outside the folder. **More → Tools → Terminal settings** lets you set timeout and output limits and adjust ten safeguards. These checks recognize common operations and filter environment variables. They cannot control everything a program does. Commands and output go to the model and saved chat history.

**Compare** runs the same prompt and sampling settings through model A, then model B. Browse saved results in History, re-run a pair, inspect text differences, mark a preferred answer or continue either response in a new chat. Batch compares Model A with each selected model for each line of input. Each pair saves separately. Stop ends the batch.

**Chat shortcuts.** Press Ctrl+/ for the shortcut list, Ctrl+F to find a message, Ctrl+Shift+F to search saved conversations and Ctrl+R to generate another version. Use the arrows below the answer to choose which version enters future prompts. Click the context ring for a token estimate. During a reply, choose **Queue message** to add text follow-ups. Edit or cancel them below the conversation. Switching chats pauses the queue. Unsent messages stay in memory only.

**Models.** *My models* groups chat models, dictation models and voices by their main use, with search and filters for file type and capabilities. Expand **Details** to see model metadata. Choose **Delete…** to review and permanently delete model files. For external files the confirmation warns that the model may also become unavailable to LM Studio or other apps. Symbolic links are removed without deleting their targets. *Find models* searches Hugging Face for GGUF models by words or pasted link, filters by publisher and size, suggests the file that suits this computer, and downloads with resume and hash checking. *Downloads* keeps every model and runtime download in one list, with progress, Cancel and Resume. A download that is stopped, fails or is cut off by closing the app keeps what it fetched and can be resumed there, even after a restart, and closing the app while one is running asks first.

**Runtimes.** GGUF models need `llama-server`. *Runtimes* lists the built-in Trance engine and every llama.cpp build this system can download, each with a version tag (the installed build, or the one a download would fetch). **Check for updates** asks GitHub for the newest numbered llama.cpp release (v1.1.1 and so on), and Download and Update install that build; a checkbox opts in to the newest development builds instead. Every file is checked against the SHA-256 GitHub lists for it before it is unpacked, and if GitHub cannot be reached the app installs the build it was tested with, whose hashes are built in. A model picked before any runtime is installed offers the download on the spot.

**Settings.** The *About* block at the top shows the version, how this copy was installed (installer, .deb, AppImage, portable app or source), the system, the developer and the **Updates** row. The **GitHub**, **Website** and **Bishop Development** buttons open the repository, project website and developer portfolio. Below **About** are six themes (Teal, Indigo, Amber, Black, White and System default), applied immediately and saved, and the default model to load at launch, chosen in the same searchable model picker the message box uses. Teal is the default. System default is Black or White to match the system's dark or light setting, and follows it while the app is open. Palettes live in `gui/theme.py`; add one to `PALETTES` and its card appears.

**Documentation** bundles offline articles on tokens, attention, training, the engine and the app itself; see [Learning more](#learning-more).

### Where data lives

On first launch, the welcome panel walks you through choosing a home and optional downloads. The second step shows the suggested location, available space and folders. **Choose location** selects a parent for a new `TranceLLM/` folder. **Use existing home** opens a home or backup created by this version. Use **Back** to revisit your choice until you start a download or select **Finish**. Closing setup before then leaves your files untouched.

The last step offers llama.cpp for chat, Whisper / Moonshine for dictation and Piper for read aloud on supported platforms. The starter model list suggests LFM3 1.7B, Gemma 4 E4B or Gemma 4 12B QAT based on GPU memory. All downloads are optional. **Finish** takes you into the app while downloads continue in **More → Downloads**. Each speech download can include its starter model or voice (Moonshine Streaming Small for English dictation and Lessac for US English read aloud). On a fresh setup these are selected automatically once installed. Change either selection in **Runtimes → Speech**.

| Folder | Contents |
|---|---|
| `Models/` | Downloaded GGUF files, trained models and checkpoints |
| `Configs/` | Training configurations |
| `Datasets/` | Training and validation text |
| `Chats/` | One JSON per chat, nested sidebar folders, `media/` and `comparisons/` |
| `Workspace/` | One folder per chat for attached files and the files a model creates with the Workspace tools |
| `Presets/` | Reserved for presets |
| `Training/runs/` | Training snapshots, status and logs |
| `Runtimes/` | Managed llama.cpp installations |
| `Settings/` | Preferences, approved schedules in `tasks.json`, update state and the `home.txt` marker |

**Chat files.** In Chat, use the **New folder** icon beside search, then a folder’s **⋯ → New subfolder**. Drag chats and folders to organize them. **Show in folder** opens a saved chat’s directory in your file manager. Deleting a folder moves its chats and subfolders up one level. Workspace files stay separate.

The app uses `.sidebar.json` for manual order, folder IDs, expansion state and a cache of chat titles, workspace references and attachment names. On launch it checks each file against this cache and reads new or changed files. It loads conversations as you open them. Search reads unopened chats in the background and keeps its text index in memory only.

Titles become file names, with a number added for duplicates. Older `chats.json` and `folders.json` files are converted automatically. Their originals remain in `Chats/` as `.bak` files and can contain conversations later deleted in the app.

**More → Settings → Storage** shows the active home, folder sizes and free space. Click a folder name to open it. Add GGUF search folders to use models on another drive. Clearing partial downloads asks first and applies only to tracked, unfinished model downloads under `Models/`.

**Change home** takes effect on the next launch and leaves the current files in place. The location is remembered in the operating system’s user settings, separately for each portable directory. If it becomes unavailable, setup opens again. **Back up home** copies the nine folders to a new dated directory, including large models and runtimes. External files are excluded. Use **Change home → Use existing home** to work directly in the backup, or select a copy to preserve the original backup.

For a single launch, `--project PATH` or `TRANCE_PROJECT_DIR` selects an existing directory as the home itself. The command-line option takes priority. Neither changes the saved choice.

### Privacy

The app makes no network requests on its own. The only network uses are buttons you press yourself: downloading a llama.cpp runtime (github.com), Settings > Check for updates and Download update (github.com, one small file to look, the update itself only if you press Download), and the Find models page (huggingface.co, only when you search or filter results, open a model or download). Setup from source also downloads Python packages. Pictures you attach and speech a model produces stay on this computer: they go only to the local server, and playback never leaves the machine. Afterwards the llama.cpp server listens on `127.0.0.1` only, on a random port, behind a random per-launch API key, and stops when you switch engines, start training or close the app.

---

## Training a model

Training starts only when **Start training** is clicked; preparing or viewing a config does not start anything.

1. **Configs → create a config.** The Model, Training and Data & output tabs expose every supported setting with tooltips, and the JSON preview shows exactly what will be saved. Start from a preset or load an existing config as a template. Saving writes a new file under `Configs/` and never replaces an existing one; it checks the architecture, the data files and the output path first.
2. **Train.** Choose the config. A summary card shows parameters, FP32 weight size, layers × width, context, steps and learning rate; **Edit JSON** reveals the raw file. Each run gets an immutable config snapshot under `Training/runs/<run>/` with `events.jsonl`, `status.json` and supervisor logs. A finished model can never be overwritten from the GUI.
3. **Watch.** The dashboard shows loss, steps, elapsed and remaining time (the estimate begins after 25 steps) and checkpoint paths. Validation follows the config's eval interval. Starting a run frees the inference GPU memory, and chat and compare are disabled until it ends.
4. **Stop and resume.** **Stop & save checkpoint** stops at a safe step boundary and writes `OUTPUT.interrupted.bin` with the optimizer state. **Resume checkpoint** prepares a config with the remaining step budget; resuming needs an optimizer checkpoint with a matching architecture. The sampling RNG state is not stored in the model format, so a resumed run does not reproduce the exact sampling of an uninterrupted one.

**First run** walks through preparing examples and a config. **Check data** previews UTF-8 datasets, counts conversation markers and checks formatting. The GPU buffer estimate includes model, gradient, optimizer and activation memory. Allow extra space for CUDA and its libraries. Hover the chart for loss values, use Ctrl+wheel to zoom and double-click to reset. Dashed lines mark checkpoints. **Compare runs** lists the latest logged metrics for up to 100 runs. The dashboard tracks runs started through the app. Desktop completion alerts require the app to be running and a compatible system tray.

### Training data

Training text is plain UTF-8 with three literal markers:

```
<user>
What's the capital of France?

<assistant>
The capital of France is Paris.

<eot>
```

The loss is computed only on the assistant's turn. Keep validation conversations separate from training ones.

### Configuration file

A config is a JSON file; the builder writes it for you, but you can also edit one by hand. Relative paths start in your home folder in the app, or the working directory in the CLI.

```json
{
  "vocab_size": 1024,
  "context_length": 1024,
  "embedding_dim": 448,
  "layers": 12,
  "attention_heads": 8,
  "feed_forward_dim": 1792,
  "batch_size": 4,
  "training_steps": 50000,
  "eval_interval": 1000,
  "checkpoint_interval": 5000,
  "learning_rate": 0.0002,
  "gradient_clip": 1.0,
  "seed": 4004,
  "train_data": "Datasets/train.txt",
  "validation_data": "Datasets/validation.txt",
  "output_model": "Models/my-model.bin"
}
```

| Key | Meaning |
|---|---|
| `vocab_size` | Target BPE vocabulary size, 259 to 1024 |
| `context_length` | Tokens per training window, at most 1024 |
| `embedding_dim` | Model width; must be divisible by `attention_heads` |
| `layers`, `attention_heads`, `feed_forward_dim` | Number of blocks, heads per block, hidden width of the feed-forward layer |
| `batch_size`, `training_steps` | Sequences per step and total optimizer steps |
| `eval_interval`, `checkpoint_interval` | Steps between validation checks and checkpoint saves (0 disables checkpoints) |
| `learning_rate`, `gradient_clip` | Adam and clipping hyperparameters |
| `seed` | RNG seed |
| `train_data`, `validation_data` | Comma-separated file paths |
| `output_model` | New path for the final model. Both the model path and its `.tok` path must be free. |
| `resume_model` | Optional optimizer checkpoint. Use its actual vocabulary size and matching architecture. |

The engine validates the whole file up front, so a malformed config fails immediately with a clear message. The parameter count in the builder is an estimate of model storage, not of GPU memory.

---

## Command line

The engine runs on its own, without the app.

```bash
./trance                                   # interactive console (trance>): help, status, load, chat, prompt, generate, train, inspect
./trance train --config Configs/my-run.json
./trance generate --model Models/my-model.bin --prompt "Explain a proton." --max-new-tokens 80 --temperature 0.8
./trance chat --model Models/my-model.bin --temperature 0.7 --top-k 40 --top-p 0.9
./trance evaluate --model Models/my-model.bin --data Datasets/validation.txt   # validation loss
./trance inspect --model Models/my-model.bin                               # architecture and training step
./trance test                                                              # numerical self-tests
```

`./trance engine` is the persistent JSON-lines mode the app uses, and `./trance train --config CONFIG --json-events --stop-file PATH` emits machine-readable progress events; both are described in the article *Files on disk and the engine protocol*.

---

## Architecture

| Parameter | Description |
|---|---|
| **Model type** | Decoder-only Transformer |
| **Precision** | FP32 weights, with TF32 tensor-core matrix math where the GPU supports it |
| **Tokenizer** | Custom byte-level BPE, vocabulary up to 1024, with atomic `<user>`, `<assistant>` and `<eot>` tokens |
| **Positions** | Learned positional embeddings |
| **Normalization** | LayerNorm, pre-norm |
| **Activation** | GELU |
| **Optimizer** | Adam with gradient clipping |

Linear layers and attention products run through cuBLAS (SGEMM and strided-batched SGEMM); embeddings, LayerNorm, GELU, softmax, cross-entropy and Adam are small CUDA kernels. Generation caches keys and values for each layer and reuses them within a reply. Training uses unpacked contexts. The article *How the CUDA engine is built* walks through the source, and the other articles explain the ideas behind it.

---

## Building and releasing

### Project website

Open [docs/index.html](docs/index.html) directly to preview the website. To publish on GitHub Pages, select **Deploy from a branch**, branch `main` and folder `/docs` in the repository’s **Settings → Pages**. The page uses relative links and local assets. It needs no build step or extra workflow. The examples in the tour use sample conversations and training data.

### Release builds on GitHub

Three workflows in `.github/workflows/` do the work:

- `build.yml` is a reusable workflow (`workflow_call`). For Linux (Ubuntu 24.04) and Windows (Windows 2022) it installs CUDA 12.6, compiles the engine with `-arch=all-major`, builds and verifies the desktop app (the Linux AppImage with `tools/build_appimage.py` and `tools/verify_appimage.py`, the Windows program folder with `tools/build_windows.py` and `tools/verify_windows.py`), lays out the zip described above and uploads it as a workflow artifact retained for one day. Published release files are separate. Its one input, `package_prefix`, names the zip and the folder inside it.
- `rolling-release.yml` runs only on request. In GitHub, open **Actions → Rolling Release → Run workflow**, select **main**, and click **Run workflow**. This replaces the `rolling` pre-release and then publishes `update-manifest.json` for the in-app updater. The workflow signs the manifest when the `UPDATE_SIGNING_KEY` secret is set. Selecting another branch builds the packages without publishing them.
- `tagged-release.yml` runs when a `v*` tag is pushed and publishes a normal GitHub Release with generated notes, naming the zips `trance-<tag>-<platform>.zip`.

Before either release, bump `APP_VERSION` in `gui/__init__.py` and `TRANCE_VERSION` in `trance.cu`. To offer the new version in Settings, run the rolling workflow from `main`. To publish a tagged release, push a version tag.

### Building the installers locally

The `.deb` is built from the app folder the AppImage build leaves behind (`build/packaging/TranceLLM.AppDir`), so run `tools/build_appimage.py` first, then:

```bash
python tools/build_deb.py          # dist/trance-llm_<version>_amd64.deb
python tools/verify_deb.py         # checks its metadata and layout; add --install to install, start and remove it
```

The Windows installer packs the folder `tools/build_windows.py` makes. It needs [Inno Setup](https://jrsoftware.org/isinfo.php) 6.3 or newer (`choco install innosetup`):

```powershell
python tools\build_windows.py --engine trance.exe
python tools\build_installer.py   # dist\TranceLLM-<version>-windows-x86_64-setup.exe
python tools\verify_installer.py  # installs it into a scratch folder, starts it, upgrades it, uninstalls it
```

### Building the AppImage locally

```bash
./tools/build_release.sh                    # package the existing ./trance
./tools/build_release.sh --compile-engine   # compile the engine into build/native/ first, then package it
```

The script sets up an isolated packaging environment, checks the downloaded tools, builds the app, verifies it with CPU-only checks and removes its intermediate files. It never replaces the live `./trance` binary or touches an active training job. `TRANCE_NVCC` and `TRANCE_HOST_COMPILER` override the compiler programs. It needs CUDA 12 cuBLAS libraries and their copyright notices under the standard Ubuntu paths.

Packaging details worth knowing:

- **Pinned tools.** `tools/download_appimage_tools.py` fetches `appimagetool` 1.9.1 and `type2-runtime` 20251108 and checks their SHA-256 hashes; if upstream replaces an asset it fails rather than accepting a different binary. After changing a pin in `tools/build_appimage.py`, run the downloader once to refresh your cache. Packaging Python dependencies are pinned in `packaging/requirements.txt`.
- **cuBLAS.** The build looks for `libcublas.so.12` and `libcublasLt.so.12` in `TRANCE_CUBLAS_DIR`, then `$CUDA_PATH/lib64`, `/usr/local/cuda/lib64`, the toolkit's `targets` folder and `/lib/x86_64-linux-gnu`. Their license text is collected from `/usr/share/doc/libcublas*/copyright` and the toolkit's `EULA.txt`; the build stops if none is found, because it must ship with the libraries. `TRANCE_DOC_ROOT` overrides `/usr/share/doc` for tests.
- **Bundled libraries.** The X11 and xkb libraries Qt's window plugin needs are copied from the build machine, and `tools/build_appimage.py` stops with the exact `apt install` command if one is missing. OpenGL (`libgl1`, `libegl1`) is deliberately not bundled.
- **Verification.** `tools/verify_appimage.py` starts the real executable, captures its layout, checks that Configs and Documentation open and that the bundled articles are present, and uses a mock engine to confirm that a worker survives its parent and completes a checkpointed stop. It checks the image's checksum and writes `dist/AppImage-verification.json`. It never runs CUDA. On hosted runners AppImages run with `APPIMAGE_EXTRACT_AND_RUN=1`, since they have no FUSE.
- **Outputs.** A build writes the AppImage, a checksum and a JSON manifest naming the engine, runtime libraries, Python version and packaging dependencies. The AppImage is published by renaming a temporary file, so an existing mounted copy is never overwritten. Byte-identical output across machines is not guaranteed. Packaging output and downloaded tools are ignored by Git.
- **llama.cpp pin.** The app carries one build it was tested with (the offline fallback, and a floor: nothing older is ever offered). `python tools/pin_llama_runtime.py` re-verifies its hashes; `--tag bNNNN --write` moves the pin to a newer build.

---

## Testing

The native host checks require the CUDA toolkit to compile and can run without a GPU. They check the model file layout, checkpoint compatibility and grid sizing. The Python integration tests use local loopback sockets for the fake servers.

```bash
./trance test                                                       # engine: gradients, batching, masking, serialization
g++ -std=c++14 -O2 tests/test_json.cpp -o /tmp/trance-json-tests && /tmp/trance-json-tests
nvcc -O2 tests/test_native_host.cu -lcublas -o /tmp/trance-host-tests && /tmp/trance-host-tests
QT_QPA_PLATFORM=offscreen .venv-gui/bin/python -m unittest discover -s tests -v
```

`./trance test` compares finite-difference gradients with backpropagation and checks that batching does not change the math, which is what catches a subtly wrong CUDA kernel. The Python suite covers storage and config validation, the GGUF and Hugging Face clients against fake servers, the Qt interface, packaging and, where a GPU and a model are present, native engine integration. Training checks use temporary miniature models and never touch a real one. Tests that need a built `trance` binary or a model in `models/` are skipped or fail without them.

While a training run is occupying the GPU, the CPU-only files are safe to run: `test_gui_navigation.py`, `test_gui_storage.py`, `test_packaging_runtime.py`, `test_updates.py`, `test_deb_package.py` and `test_windows_installer.py`. To capture the window for a layout check without starting inference or training:

```bash
QT_QPA_PLATFORM=offscreen ./trance-gui --screenshot /tmp/trance-llm.png
```

---

## Project layout

| Path | What it is |
|---|---|
| `trance.cu` | CUDA entry point, tokenizer, model, training and CLI |
| `native/` | Inference cache, sampler, engine protocol and JSON headers |
| `gui/` | The PySide6 app; `gui/articles/` holds the offline documentation |
| `gui/backends/` | Chat backends: the Trance engine and managed `llama-server`, behind one interface |
| `packaging/` | AppImage entry point, desktop file, the `.deb` launcher (`deb/`), the Windows installer script (`windows/`) and packaging requirements |
| `tools/` | Build, packaging and setup scripts, and the llama.cpp pin tool |
| `tests/` | Python and C++ tests with fake engine, server and Hugging Face hub |
| `docs/` | How updating works (`UPDATES.md`) and design notes for work not done yet |
| `.github/workflows/` | Release builds |

---

## Learning more

**In the app,** open More → Documentation for offline, searchable articles, grouped as:

- *Getting started*: what a language model is, tokens and BPE, how training learns.
- *Using the app*: chat features and shortcuts, GGUF models and runtimes, My models and Find models.
- *Inside Trance*: embeddings, attention, feed-forward blocks and LayerNorm, the output head, CUDA and memory, how the engine is built, and the file formats and engine protocol.
- *Training and use*: loss and overfitting, how a reply is generated, creating configs, conversation data, checkpoints and the background processes.

They assume no machine-learning background and need no network. Each is a short Markdown file in `gui/articles/`, listed in `gui/articles/index.json`.

**Design notes** for work that has not been built yet:

- [docs/PLAN_external_models.md](docs/PLAN_external_models.md): connections to OpenAI-compatible servers, Apple silicon through MLX, and export from Trance.
- [docs/PLAN_in_place_updates.md](docs/PLAN_in_place_updates.md): updating the AppImage from inside the app.

Trance is released under the license in [LICENSE](LICENSE).
