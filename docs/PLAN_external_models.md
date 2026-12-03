# Plan: what is left for standard model formats

Chat with GGUF files is done: a backend interface, a managed `llama-server` that is detected or downloaded
(pinned and hash-checked), and GGUF models in the picker. See `gui/runtimes.py`, `gui/backends/` and
`tools/pin_llama_runtime.py`. This file lists only what has not been built.

## Decisions that still apply

- Engines run as managed local servers behind the OpenAI-compatible HTTP API, not as in-process bindings. Each
  GPU flavor would otherwise need its own build, versions drift quickly, and a native crash would take the GUI
  down. The cost is that we manage a process (port, health, shutdown), pin engine versions, and get only the
  per-token control the HTTP API exposes.
- Runtime delivery is detect, then offer a pinned, hash-checked download. Nothing is bundled. The "bundled" slot
  in the resolver exists, so bundling later is a packaging change.
- Network use stays explicit. The only built-in network use today is the optional runtime download, and the
  privacy wording says so. A connections feature has to keep that: local-only by default.
- The native CUDA engine stays focused on training and on running Trance `.bin` files. It is also the
  reference for checking exported models.

## 1. Connections to OpenAI-compatible servers

Settings gets a Connections section: a base URL plus an optional key, with presets for LM Studio (`:1234`),
Ollama (`:11434`) and llama-server (`:8080`). Models are listed from `/v1/models` and the connection is a new
backend kind (`remote`) beside `trance` and `gguf`. The streaming client (`gui/backends/openai_stream.py`) already
exists, so what remains is the settings UI, storing the key, model listing, a `remote` badge in the picker, and
saving the backend kind with each chat. This opens the whole GGUF and MLX ecosystem with no binary management, so
it is the best next step.

Test it with the fake OpenAI-compatible server in `tests/fake_openai.py`: streaming, cancel, errors and listing.

## 2. Apple silicon through `mlx_lm.server`

macOS on arm64 only. Detect an existing install, or create an app-owned virtual environment with `mlx-lm`. Training
is CUDA-only, so Mac users get chat and compare but not training, and the UI should say so plainly. Confirm the
license terms of anything redistributed.

## 3. Export from Trance

`tools/export_gguf.py` (Trance `.bin` to GGUF with the `gguf` Python package) and a Hugging Face safetensors
export for MLX and transformers. Trance is a GPT-2-style model (learned positions, LayerNorm, GELU), which llama.cpp
supports. Known risks, all to be checked by a harness that compares logits between the native engine and llama.cpp
on a fixed prompt set, using a tiny random model:

- Tokenizer parity: Trance uses a custom byte-level BPE with its own encoder. Merge order and special tokens must
  reproduce exactly.
- The separate output head with a bias may not map to llama.cpp's GPT-2 loader, which expects a tied head. Check
  against the pinned version.
- Chat format: embed a Jinja chat template for Trance's `<user>`, `<assistant>` and `<eot>` markers so conversations
  are formatted correctly.

## Later, separate decisions

A modern-architecture option in the trainer (RoPE, RMSNorm, SwiGLU) so exports land on Llama-family formats, bf16 or
mixed precision, and fine-tuning imported models (LoRA). These are large and should not block the three items above.
