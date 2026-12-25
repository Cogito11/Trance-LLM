# Files on disk and the engine protocol

## Model and tokenizer files

Both are custom binary formats.

- **Model files** start with the magic `TAIGPT1` and format version 2, then the architecture (vocabulary, context, width, layers, heads, feed-forward width) and the training step, then every tensor's weights. A **checkpoint** also stores Adam's moment buffers so training can resume exactly where it stopped; a finished model does not, which makes it about a third of the size. See [checkpoints](article://checkpoints).
- **Tokenizer files** start with `TAITOK3` and are saved beside the model as `MODEL.bin.tok`: the vocabulary size and each token's byte sequence. Keep the two together.

The magic and version are bumped whenever the format changes in a way that could be silently misread, and older files are rejected rather than loaded wrongly. The app checks the header, the architecture limits and the exact file size before listing a model.

## Where the app keeps things

The first launch suggests a single **TranceLLM** folder beside the portable program or in Documents for installed copies. Pick another location to keep large models on a separate drive. You can open any folder from **More → Settings → Storage**.

- **Models** holds downloaded and trained models. **Configs** and **Datasets** hold training configurations and text.
- **Chats** contains history, attachments and comparisons. **Training** holds run records and logs.
- **Runtimes** contains inference engines. **Settings** stores preferences and the home marker. **Workspace** has one folder per chat for attached files and for the files a model creates with the [Workspace tools](article://chat); renaming a chat renames its own folder, and deleting a chat asks whether its files go too. **Settings → Workspaces** lists, exports and deletes these folders. **Presets** is reserved for presets.

Use **Back up home** to make a dated copy, including models and runtimes. External model folders stay in place. To use a backup or switch homes, choose **Change home → Use existing home**, then open the app again. Switching leaves your previous home untouched.

## The engine protocol

The app talks to the engine through `./trance engine`, a persistent JSON-lines mode on stdin and stdout. It prints a `ready` event and accepts requests with numeric IDs: `load`, `generate`, `unload` and `shutdown`. Commands and events share the request ID.

```json
{"id":1,"command":"load","model":"Models/my-model.bin"}
{"id":2,"command":"generate","messages":[{"role":"user","content":"Hi!"}],"temperature":0.8,"top_k":40,"top_p":0.95,"max_new_tokens":160,"seed":4004}
```

A generation emits `generation_started`, then `delta` events, then `done`. Delta payloads are hex-encoded bytes that the app decodes incrementally, because a BPE token boundary can split a UTF-8 character. `done` carries the stop reason, the token count and the elapsed time. On Linux and macOS, SIGUSR1 cancels the active generation and keeps the model loaded; on Windows, cancelling restarts the process. A malformed request returns an error and leaves the engine usable, while a fatal CUDA or weight-loading error exits the process and the app shows it.

A chat prefix ends at the atomic `<assistant>` marker. The model then predicts the formatting newline (its BPE token may also contain the first letters of the answer), and the engine hides that one leading newline in the displayed text while keeping it in the token history. Completed assistant turns have their trailing newline normalized before history is rebuilt.

## Training events

```
./trance train --config CONFIG --json-events --stop-file PATH
```

emits stage, progress, checkpoint, complete and stopped events. Creating the stop file, or sending SIGINT or SIGTERM, requests a stop at a safe step boundary that writes `OUTPUT.interrupted.bin` with the optimizer state. Plain terminal runs keep their human-readable output. See [the GUI and background processes](article://processes).
