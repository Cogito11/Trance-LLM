# GGUF models and runtimes

Besides Trance `.bin` checkpoints, Trance can chat with **GGUF** models, the format used by llama.cpp, LM Studio and Ollama. Trance models run on the built-in CUDA engine, which is also what trains them. GGUF models run through **llama.cpp**'s `llama-server`, started on demand.

## Finding GGUF files

GGUF files are listed automatically from the home’s `Models/` folder, LM Studio's model folders and the Hugging Face cache. Use **Browse…** in the model picker to add one from anywhere; it is remembered. Split models are listed once, and multimodal projector files are ignored. See [My models and Find models](article://models).

## Loading settings

Enable **Open Loading Settings Upon Selection** at the bottom of the model picker to review a GGUF model before loading it. **Load model** remembers the settings for that model. **Cancel** leaves the current model alone. To change a running model, use **Model settings** beside **Eject** in the picker, or open **Generation → Model** and choose **Apply and reload**. A default model loads automatically at launch with its saved settings.

- **Context** sets how many tokens the model can work with at once.
- **GPU layers** starts on **Auto**. Set 0 to keep the model layers on the CPU. Higher numbers move more layers onto the GPU if supported. When the layer count is known the maximum includes the output layer.
- **KV cache** stores attention keys and values. **FP16** is the default. **Q8** saves memory and **Q4** saves more, with a possible loss of quality. Both request Flash Attention. If the model or runtime cannot use it, select FP16.
- **KV offload** on **Auto** lets the runtime place the cache with the layers. **CPU** keeps the cache in system memory, which can free GPU memory but slow down generation.

The estimate covers total memory across CPU and GPU. Hover over the estimate in Loading settings to see the context cache portion. It changes with context and cache precision. The estimate uses per-layer attention, local windows and shared cache information when present. Runtime working space can vary. If the model fails to load, use **Defaults** in the loading popup and try again.

## The runtimes page

**More → Runtimes** lists the **Trance engine** (built in, read-only, "Runs models trained with Trance") and every llama.cpp build this system can download ("Runs GGUF models").

- Each row has a small **version tag**: the installed build for a runtime on disk, or the newest build the app can download for one that is not.
- A build that is not installed shows its size and a **Download** button; the recommended one carries a *Recommended* tag. An installed build shows its path, an **In use** badge, **Open folder**, and **Use** or **Remove**.
- Runtimes you did not download here (a path chosen with **Choose existing…**, a bundled one, or `llama-server` on your PATH) are listed under *Already on this computer*. **Stop using** never deletes them.
- Downloads go to `Runtimes/llama.cpp/<build>-<flavor>/`, and several can sit side by side. The app looks for a chosen path first, then a downloaded runtime, then a bundled one, then `llama-server` on your PATH.
- **Check for updates** (top of the llama.cpp runtime card) asks GitHub for the newest numbered release and says whether your runtime is behind. A download older than that shows **Update available**. Update installs the new build beside the old one, checks it, and only then removes the old one; if anything fails the old runtime stays in use.
- **Download** always installs the latest release, looked up at that moment. If GitHub cannot be reached it installs the build this version of Trance was tested with and tells you.
- **Also offer the newest builds** switches from numbered releases to the newest development build. These have the latest model support and fixes, and may also have new bugs. Numbered releases are the default.

The recommendation uses the detected GPU and driver. On NVIDIA it favors CUDA 13 on Turing or newer hardware with drivers from the 580 series or later. Older drivers may work best with CUDA 12. On older GPUs such as the MX130, the app prefers Vulkan when a compatible device is available. Vulkan is also an option for AMD and Intel GPUs. Apple silicon uses Metal. Without a supported GPU the app suggests CPU only. These are starting points. Compare reply speeds with the same model and settings to find the best build for your computer.

Choosing a GGUF model while no runtime is installed opens a popup that offers to download the recommended one (with its size) and then loads your model automatically.

## Privacy and safety

Downloads come from the official `ggml-org/llama.cpp` GitHub releases and every file is checked against the SHA-256 GitHub lists for it before anything is unpacked (the tested build the app falls back to uses hashes built into the app). Checking for updates, downloading a runtime and the Find models page are the only network use, and only when you click. The server then listens on `127.0.0.1` only, on a random port, behind a random per-launch API key, and stops when you switch engines, start training or close the app.

## Behavior notes

- One model is loaded at a time and stays loaded until you Eject it (in the model picker), pick another, start training or close the app.
- The context window starts at 8,192 tokens (16,384 for models that think), never more than the model's own limit. Change it in the sidebar's MODEL section; it applies when you press **Apply and reload**.
- Temperature, top P, top K, maximum tokens and the seed are sent as request parameters, starting from the values each model's file or authors recommend (see [Chatting](article://chat)). The server applies the model's own chat template.
- To move the build the app falls back to (and never offers anything older than), run `python tools/pin_llama_runtime.py --tag bNNNN --write`. Without `--write` it re-verifies the current pin.
