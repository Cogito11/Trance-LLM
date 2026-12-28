# My models and Find models

Both pages are in the **More** section of the sidebar.

## My models

Search by name, file path, format or model details. Combine search terms with the **All**, **Trance**, **GGUF**, **Speech to text (STT)** or **Text to speech (TTS)** filter. The count and disk usage reflect the results. A model with both speech abilities appears in either speech filter and counts once in **All**.

**Use for dictation** selects a Whisper or Moonshine Streaming model. **Use for read aloud** selects a Piper voice. For a compatible llama.cpp model, choose either action from **⋯**. Open **Speech settings** to enable a feature or adjust its settings. Selecting a model keeps your existing on/off choices.

To remove a voice or model, choose **⋯ → Delete…** and review the files before confirming. A Piper voice includes its `.onnx` and matching `.onnx.json` file. Deleting the selected voice or dictation model clears its selection and keeps the runtime installed.

Each row shows the format, total size, file location and source. Chat models also show about how much memory the model will take once loaded, and says so if that looks like more than this computer has. It is worked out from the file's size, the context window you have chosen and, for a model that sees or speaks, its projector. Treat it as a guide: the real figure varies with the model's design and the llama.cpp build, and nothing is refused because of it.

- **Details** shows what the file says about itself: architecture, parameter count, context length, layers, width, heads, license and tensor count for GGUF; parameters, layers, width, heads, vocabulary, training step and whether it is a finished model or a training checkpoint for Trance.
- **Load** loads the model, **Details** shows everything known about it, and **Add a model file…** adds one from anywhere without loading it. The **⋯** button on each model holds **Show folder**, **Remove from list** (only for files you added with **Add a model file…**) and **Delete…**.
- **Remove from list** only forgets a model you added; the file on disk is not touched, and you can add it again later.
- **Delete…** asks first, listing every file it would remove (all parts of a split model, a Trance model's `.tok` file) and how much space that frees, and only deletes after you confirm. It cannot be undone, and it is not available for the loaded model: eject it first. Models that belong to LM Studio or the Hugging Face cache are listed with a warning, since other programs use those files. A link to a file elsewhere is removed on its own and the file it points to is kept. Helper files in the same folder (a vision projector, say) are kept too, because other models may use them, and the dialog says so. Deleting the checkpoint of a stopped training run warns you that the run can no longer be resumed. Folders left empty inside your models folder are tidied away.

Files that are not models by themselves are never listed: multimodal projectors (`mmproj-*`), MTP drafters (`mtp-*`, used to speed up a full model) and importance matrices (`imatrix*`, calibration data used to make quantized files).

## Find models

Searches Hugging Face for GGUF models. Before the first search, pick a model family, press **Show popular models**, or type in the box.

**Searching.** Type words in any order (`qwen 7b instruct`); every result contains all of them. Add a file format (`qwen 7b q5`) to have that file picked out for you. Paste a Hugging Face link, or type `owner/name`, to go straight to one model. If few results turn up, use **Load more results** or **Search further**.

**Speech models.** Choose **Speech to text (STT)** or **Text to speech (TTS)** in the task filter. Leave the search box empty to browse the selected task. These filters use Hugging Face task labels, which include models built for other runtimes. For Whisper and Moonshine Streaming, look for **handy-computer** GGUF releases built for transcribe.cpp. You can also download Whisper models, Moonshine Streaming models and Piper voices directly in **More → Runtimes → Speech**. These go into `Models/Whisper`, `Models/Moonshine` and `Models/Piper` in your home folder. To add your own Piper voice, put the `.onnx` file and its matching `.onnx.json` file together in `Models/Piper`. Reopen Runtimes to refresh the list. For llama.cpp, check that a release supports your runtime and download its matching projector if required. **Runtimes → Speech** lists local models for each feature.

**Filters.** Narrow by publisher, by size (parameter count, or *Fits this computer*), and hide models that need a login. Sort by most downloaded, trending, most liked or recently updated. Changing a filter after a search repeats the search.

**Results** show the publisher, parameter count, context length, popularity and last update, with *Fits GPU*, *Fits RAM* or *Too large*, and *Downloaded* for models already on disk.

**Model details** open beside the list (below a certain width they replace it; **Back to results** returns). The card at the top is the file suggested for this computer, with the reason: usually Q4_K_M, a smaller one if that is what fits your GPU memory. **All files** lists every quantization, smallest first, with size, fit and a short note on quality. **More from** shows the same publisher's other models.

Fit labels are estimates from your memory and the file or parameter size; they are a guide, never a limit. With several NVIDIA cards the memory is added together, since llama.cpp spreads a model across them. On Apple silicon the GPU shares the Mac's memory, so about two thirds of it (three quarters on Macs with more than 36 GB) is counted as GPU memory. Until the memory has been read, the page shows no fit labels rather than guessing.

**Download** saves into `Models/<owner>/<repo>/` in your home folder (change it with **Change folder…**), so the model appears in My models and the picker as soon as it finishes. A bar at the bottom shows progress, speed and time left while you keep browsing. **Cancel** keeps what was fetched and **Resume** continues; **Load now** loads a finished one. **More → Downloads** lists every download, model or runtime, running or not, and keeps the list between launches: a download that is stopped, fails or is cut off by closing the app keeps what it fetched and can be resumed there, even after a restart. Closing the app while one is running asks first. Files are checked against the SHA-256 Hugging Face publishes and discarded if they do not match, and file names from the network are checked so nothing can be written outside the download folder.

The page opens empty and contacts huggingface.co only when you search (including choosing a family, loading more or changing a filter after a search), open a model or download. Models that need a Hugging Face login are not supported yet.

To run a GGUF model you also need a runtime; see [GGUF models and runtimes](article://gguf).
