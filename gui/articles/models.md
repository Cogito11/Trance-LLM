# My models and Find models

Both pages are in the **More** section of the sidebar.

## My models

Lists every model the app has found, in two groups, Trance and GGUF. Each row shows the format (and quantization for GGUF), the total size on disk (split models are added up), where the file lives, and where it came from: the project `models/` folder, LM Studio, the Hugging Face cache, a file you added, or a download.

- **Details** shows what the file says about itself: architecture, parameter count, context length, layers, width, heads, license and tensor count for GGUF; parameters, layers, width, heads, vocabulary, training step and whether it is a finished model or a training checkpoint for Trance.
- **Load** loads the model, **Show folder** opens its folder, and **Add a model file…** adds one from anywhere without loading it.

## Find models

Searches Hugging Face for GGUF models. Pick a result to see its files grouped by quantization, smallest first. Each file shows its size and an estimate of whether it fits in GPU memory or RAM; that is a guide, never a limit. Q4_K_M carries a *Recommended* tag as the usual balance of size and quality.

**Download** saves into `models/<owner>/<repo>/` in your project folder (change it with **Change folder…**), so the model appears in My models and the picker as soon as it finishes. Downloads show progress, speed and time left. **Cancel** keeps what was fetched and **Resume** continues. Files are checked against the SHA-256 Hugging Face publishes and discarded if they do not match, and file names from the network are checked so nothing can be written outside the download folder.

The page opens empty and contacts huggingface.co only when you press **Search**, **Show popular models**, select a result or press **Download**. Models that need a Hugging Face login are not supported yet.

To run a GGUF model you also need a runtime; see [GGUF models and runtimes](article://gguf).
