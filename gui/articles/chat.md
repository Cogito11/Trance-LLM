# Chatting: features and shortcuts

Each saved chat has its own JSON file under `Chats/` in your home folder. The folders on disk match the sidebar. Replies stream in as they are written; **Enter** sends the message. **Shift+Enter** adds a line. While a reply is being written the circular **Send** arrow changes to a **Stop** square. Click it to cancel. You can keep typing during a reply, but Enter and Send wait until it has finished or been stopped; the box keeps what you typed.

## Chats and history

- **Drafts and temporary chats.** A new chat stays a draft until you send the first message, and empty drafts never appear in history. A **temporary chat** lives only in memory: it never gets a chat file, and it is discarded when you switch chats or close the app. **Save Chat** (top right) keeps it.
- **The ⋯ menu.** Right-click a saved chat, or use its ⋯ button, for **Show in folder**, **Rename**, **Duplicate**, **Export** and **Delete**. Export opens two choices to its side: **Export as Markdown** and **Export as JSON**. Markdown is for reading or sharing: your name and the model's name as headings, replies as written, reasoning quoted above its reply, and a note under any reply that did not finish. JSON keeps everything the app stores about the chat. Duplicate copies the whole chat as `<title> (copy)` (without an unfinished reply). Deleting the open chat opens a neighbor or a fresh draft. The menu keeps working while a reply is written, except that the chat being written into cannot be deleted until the reply is done.
- **Folders.** Use the **New folder** icon beside search. Click a folder to open or close it. Its ⋯ menu lets you create a subfolder, rename the folder or delete it. Deleting a folder moves its contents up one level. **Show in folder** opens the saved chat’s location in your file manager.
- **Reordering.** Drag a chat onto a folder to file it or onto **CHATS** to bring it back to the top level. Drag a folder onto the middle of another folder to nest it, or to its top or bottom edge to reorder it. **Esc** cancels a drag. Clear search to enable dragging.
- **Other chats while a reply is written.** You can open another chat while a reply continues in the original one. A dot marks the original chat in the sidebar. Choose **View chat** in the banner above the message box to return to the reply. In other chats you can type, but nothing is sent until the reply has stopped or finished. A reply in a temporary chat keeps the view where it is.
- **Scrolling.** The view follows a reply while you are at the end of the chat. Scroll up and it stays where you put it; scroll back to the end and it follows again. The scroll bar can be dragged at any time, even while a reply streams in.
- **Jumping around.** In a longer chat a column of small ticks runs down the right side, one for each message and reply (yours are the longer ones). Hover a tick to see how that message starts, and click it to jump there. If there are more ticks than fit, scroll the wheel over them.
- **Links within a reply.** When a reply links to one of its own sections, such as a table of contents, clicking the link scrolls to that section.
- **Search.** Ctrl+Shift+F focuses Search chats in the left sidebar. It matches titles and message text. Choose a matching excerpt to jump to the message. Ctrl+F opens Find in chat beside the ⋯ menu. Use Enter and Shift+Enter for the next and previous matches, and Escape to close. The search includes earlier pages of the current conversation.
- **Queue message.** Type during a reply and choose **Queue message**. Each text follow-up appears in gray at the end of the conversation with **Edit** and **Cancel** below it. Messages send in order after successful replies. Switching chats, changing permissions, reaching a response limit or stopping a reply pauses the queue. It also pauses on errors or if the reply finishes during an edit. Choose **Resume queue** under the first message to continue. Queued messages never answer approval prompts. Unsent items are kept in memory and are discarded when you close the app.
- **Return to the latest message.** Click the circular down arrow above the composer to resume following new text. When you scroll past a code block’s heading, a floating Copy button in the upper-right corner copies the entire block.
- **Context.** Completed earlier exchanges are sent with your next message. The engine drops the oldest whole exchanges when the context window is full. Interrupted or failed exchanges stay visible but are never sent back. The **Context** ring shows how much of the window is in use as the reply arrives. Hover for token counts. Click the ring for a live meter and a separate projection of the next prompt. The breakdown estimates conversation text, replayed tool calls and results, tool definitions, shared context, documents, template overhead and your draft. On compatible GGUF runtimes the app also uses the loaded tokenizer to refine the total for text prompts. Image and audio tokens are excluded from the projection. With a reply limit set, the app shows the space left after budgeting for that many tokens. An active queue uses the next queued message for this estimate. Estimates are marked until the engine reports its counts. The percentage can drop when you send a message. The new prompt leaves out earlier thinking, and the model may trim older exchanges to make room.

## Under each message

Every message ends with small buttons:

- **Copy** puts the text on the clipboard, markdown included.
- **Read aloud** plays the message when enabled in **Runtimes → Speech**.
- **Regenerate** (Ctrl+R on the latest reply) keeps earlier versions and adds a new answer with the loaded model and current settings. The arrows beside the version number select the answer used in future prompts. Changing versions leaves existing later messages and workspace changes intact. Delete removes the reply and all its versions. JSON export includes all versions, while Markdown shows the selected one.
- **Edit** opens a popup (Ctrl+Enter or **Save** applies). Later prompts use the edited text. Editing your message does not write a new reply.
- **Branch** copies the chat up to and including that exact message, yours or a reply, into a new chat titled `<title> (branch)` and opens it. Branching at your message leaves the reply it got behind. The original is untouched.
- **Delete** removes that one message and nothing else. Click once, then again within three seconds to confirm. Deleting the last message in a saved chat deletes the chat. The model is only ever sent a strictly alternating conversation: a message of yours whose reply was deleted is sent together with your next one, and a reply whose message was deleted is joined to the reply before it (or left out if none comes before).

A message of yours that nothing has answered (a branch ends on one, and so does a chat whose reply you deleted) shows a **Generate response** button instead, which writes the reply it never got.

A reply also shows its speed (for example `42.7 tok/s`) and, when it ended early, why: `stopped`, `response limit reached` or `context window full`. Hover the speed to see total tokens, elapsed time and how long the engine took to return its first token. This includes reasoning or tool calls. When available, prompt processing time shows how many tokens the server actually evaluated. A reply with tools reports these startup timings for its first request. For GGUF models the speed is the server's generation speed and leaves out the time spent reading your prompt.

While the model reads the prompt, the status bar shows how many tokens it has processed and how many it could reuse from cache when the runtime reports those counts. Short prompts may finish before you see the bar. Older runtimes show **Preparing context** until generation begins.

## Think

The **Think** toggle turns on a model's thinking mode. It works only for GGUF models whose chat template supports it, and is greyed out with an explanation otherwise. The reasoning starts collapsed above the reply. While the model thinks, the box previews the last three lines. Once the answer starts, only the header remains. Click the header to open or close the box at any time. Your choice stays in effect for that reply. Reasoning is never sent back to the model on later turns.

Some models have several levels (a template that takes `reasoning_effort`, as gpt-oss does). For those, **Think** opens a list with **Low**, **Medium** and **High**, plus **Off** and **Minimal** when the template allows them.

## Attaching files

Click the round **+** beside **Think** and choose **Image** or **File** to attach files to your next message. You can also paste them (**Ctrl+V**) or drop them into the message box. They wait above the box, each with a button to remove it, and a message can be sent with files and no text.

- **Text files** work with any model that writes: plain text, Markdown, code, CSV, JSON, logs and any other file that is really text, up to 4 MB and ten per message.
- **PDF, Word (.docx), PowerPoint (.pptx) and Excel (.xlsx)** work through the same **File** picker. TranceLLM reads their text locally while you continue typing. Each can be up to 20 MB and two million extracted characters. Wait for **Reading…** to change to a token estimate before sending. Pages, slides, sheets and cells are labeled. Pictures, layout and charts are not included. Scanned pages need OCR first. Remove any password before attaching a document.
- **Pictures** need a vision model (see below).
- **A copy goes into the chat's workspace**, in its `attachments/` folder, and the model is told it is there. With the workspace tools on, the model can read and rename copies, edit plain text and add files beside them, using that chat’s workspace approval setting. Your own files where you attached them from are never touched, and what the chat shows stays as you sent it. A temporary chat only writes them when a workspace tool is on, or when you save the chat.
- **Small files also send their text straight into the model's context**, so no tool is needed. "Small" depends on the context window: one file up to about 30% of it, all files together about 40%, newest first (at the usual 8192 tokens, roughly 7,000 characters per file). Larger files are only named to the model, which opens them with **Read files**; if that is off, the status bar says the model did not see the file. To name files only and never paste them in, turn off **Settings → Add text documents directly to model context if small enough**.

Files stay part of the conversation for later questions. The figure beside a waiting file is a rough estimate of the tokens it would take.

## Voice memos

When the loaded chat model accepts speech, choose **+ → Voice memo** to speak to it directly. Wait for the recording timer and speak for up to one minute. Click **Finish recording** to attach the memo or **×** to discard it. Switching chats during recording also discards the unfinished recording.

Each recording appears beside your images and files with a waveform and duration. Click play to preview, click again to pause or click **×** on a card to remove it. Choose **+ → Voice memo** again to add another. You can send up to six recordings (32 MiB combined) in one message, with or without text. They go to the model in recording order. Dictation can stay off.

Draft audio stays in memory until you send. Sent recordings go into `Chats/media/` and can be replayed or downloaded from the chat. The model receives the recording with your message. For follow-up questions, the app includes up to 32 MiB of recorded audio, giving the newest memos priority. Models without audio input skip the recordings. The files remain available for playback.

## Dictation and Read aloud

Open **More → Runtimes → Speech**. Both controls are shown by default. Choose a runtime and model or voice for each. Uncheck **Enable** to hide a control. Each feature remembers its choices separately. You can use speech with any chat model, or while no chat model is loaded.

For dedicated speech on Linux or Windows x86-64, open **More → Runtimes → Speech**. Download the shared **Whisper / Moonshine** runtime and a dictation model, or **Piper** and a voice such as **Lessac** for reading. Select the active runtime and model below the downloads. The square on the dictation button fills as your microphone picks up sound. Both run on CPU, keep audio in memory and release resources when finished. You can also keep llama.cpp selected for either feature.

For live English dictation, download **Moonshine Streaming Small** from the dictation list. **Tiny** uses less memory and **Medium** may take longer to update. If you already use Whisper, the shared runtime is installed. In **Runtimes → Speech**, turn on **Dictation**, select **Moonshine Streaming** and pick the downloaded model.

Click the microphone and wait for **Live dictation**. Words appear in the message box as you speak. Dimmed words may change. Stop recording to finish recognition and edit the draft. **×** discards the live text and keeps what you typed before starting. Selecting **Whisper** or **llama.cpp** restores transcription after recording. Each option remembers its own model.

If Whisper Base misses words, try **Whisper Small**. It needs more memory and may take longer. **Whisper language** defaults to **Auto-detect**. Choose the language you speak if Whisper guesses incorrectly, especially on short questions. You can switch or delete speech models and voices in **More → My models**.

- **Dictation** adds the recognized words to your draft. Click the microphone next to the model picker, wait for **Recording**, then speak. Click the square to finish, or let recording stop after one minute. The transcript is added to the end of your draft. Review it before pressing **Send**. Click **×** to discard the recording.
- **Read aloud** uses your Piper voice or a llama.cpp speech model such as Qwen3-TTS. Click the speaker below your message or a reply. Click it again to stop. For long messages, **Processing, please wait…** shows which part the model is preparing. **Reading aloud** shows which part is playing. For replies, the reader skips thinking and intermediate tool steps. Playback starts when the first part is ready. Scrolling manually stops automatic following. Pause, resume or jump 10 seconds to bring the spoken word back into view. The highlight estimates which word is playing using the length of each audio part. It may run ahead or behind the voice, especially near pauses. Use the controls above the message box to pause, resume, or jump 10 seconds back or forward across parts. You can skip ahead as far as the audio generated so far. Slower devices may pause between parts. To customize a llama.cpp voice, load the speech model in the chat picker and adjust its voice and speech options in **Generation**. Read aloud uses the saved options for that model.
- **For llama.cpp**, model support depends on the runtime version. The lists show local GGUF models that indicate support for each feature. The app checks the model’s capabilities again when it loads. A model that can transcribe and speak appears in both lists. Keep any required `mmproj-*.gguf` next to its model. If recognition or synthesis is unavailable, check **More → Runtimes** for an update.
- Dictation and Read aloud run **locally**. The app keeps their audio in memory and discards it after use. Switching chats or leaving Chat cancels speech. With llama.cpp, one separate speech model loads on demand and unloads after two minutes of inactivity. It uses the GPU by default when available. If GPU memory runs out while loading or transcribing, the app retries once on CPU and keeps your recording for that retry. The next fresh load will try the GPU again. Turn off **Use GPU for speech** to reserve GPU memory for chat.

## Pictures and speech

What a model can take in and put out depends on the files it comes with, and the app follows whatever the running llama.cpp server reports for the loaded model. The picker's list hints at it before you load anything: **Vision**, **Hears speech**, **Speaks** or **Text to speech** after a model's details.

- **Pictures (vision models).** A vision model comes with a projector file named `mmproj-*.gguf` in the same folder. The app finds it and starts the model with it. When the loaded model can read pictures, attach them with the round **+** button, or paste or drop them into the message box. Up to six pictures wait above the box as thumbnails, each with a button to remove it. They go with your next message and appear above it in the chat; click one to open it full size. A picture can be sent without any text. Pictures are scaled down to at most 1568 pixels on the long side, and WebP files are converted, because llama.cpp cannot read WebP. Pictures stay part of the conversation for later questions. If you continue the chat with a model that cannot see, the pictures are left out and the reply says how many.
- **Speech (text-to-speech and audio models).** A model that can speak is told apart by what the server reports: a **speech-only** model (a text-to-speech model) turns each message you send into audio, and the box asks for "the text to be spoken". A model that writes *and* speaks, such as LFM3-Audio, gets a speaker button beside Think: with it on, the reply is written first and then spoken, so you can read it while the audio is made; with it off you get an ordinary text reply. The **Voice** row in the generation panel picks among the voices the model offers, and each model remembers its own.
- **Speech options.** The **Speech** section of the generation panel has what a speech model can take beyond the voice, and each model remembers its own. **Reference voice** is a short recording (wav or mp3, 30 seconds or less) of a voice to copy, and **Reference text** is what is said in it; models such as Qwen3-TTS and Chatterbox clone a voice this way, and a few (Pocket TTS) need one to speak at all. A reference replaces the predefined **Voice**. A model with no voice of its own, such as the Qwen3-TTS Base model, makes one up for each request and can even change it between sentences. When a model offers no voices and you have not chosen a reference clip, the app speaks it one sentence at a time and gives it the first sentence's audio as the voice to follow, so the whole reply stays in one voice; a model that refuses a reference is spoken to in the ordinary way instead. Choosing your own reference clip is still the way to get a particular voice. **Language** is a code such as `en`, `de` or `zh`, and **Speed** is relative to the model's own pace. Models differ in what they accept, so an option a model does not support is refused by the server and the message is shown under the reply, which keeps its written text. A model's written reply is spoken without its Markdown marks, with code blocks and addresses summarised. Long text is sent in pieces of a few sentences, because a speech model stops after a fixed number of audio frames (around 40 seconds), and the audio is joined, so nothing is cut off.
- **Which models.** The model must be a llama.cpp speech model: a GGUF with its `mmproj-*.gguf` beside it. Find models downloads the projector together with the model (the row says "with projector"). Files that belong to other programs, such as the `qwen-tokenizer-*` codec of the `qwentts.cpp` project, are not llama.cpp models and are hidden from the list.
- **Playing and saving.** A spoken reply shows a player under it: a play/pause button, a bar you can click or drag to move through the clip, the time, and a download button that saves the clip as a `.wav` file wherever you choose. Playback happens inside the app using Qt Multimedia (`PySide6-Addons`). On Linux the first time you press Play, a short helper copy of the app checks that the computer has a sound output, because Qt Multimedia crashes a program that looks for one on a machine with none. If there is no sound output, or the package is missing, **Play** opens the clip in the default audio player instead and says why once; Download works either way.
- **Where it is kept.** Pictures and audio are stored as files in `Chats/media/` and a message only remembers the file's name, so the history file stays small. A file is deleted when no chat uses it any more (a deleted chat or message, a discarded temporary chat). Duplicates and branches share the files. Markdown export mentions pictures and audio by name; the files themselves are not included.
- **Limits.** Comparison is text only. A model's speech sampling comes from its own GGUF, so Temperature, Top P and Top K do not change how it speaks.

## Generation settings

Open **Generation** in the right sidebar to change how the model replies. The settings come in groups (Sampling, Output, Model, and Speech for a model that can speak), each in its own rounded outline; click a group's title to fold it away or open it again, and the panel remembers which are folded. Every setting is always shown, in the same place, for every model. A setting that does not apply to the loaded model is dimmed, and its tooltip says why (a Trance model has no thinking mode and a fixed context window, for example). Hover or select a setting and its description appears at the bottom of the panel. The line under **Generation** names the model the values belong to.

- **Sampling.** Temperature, Top P and Top K have a slider and a box, so you can drag or type. **Seed** repeats a reply when you give the same one. **Reset** goes back to the model's starting values.
- **Output.** **Max tokens** caps the reply length (**No limit** lets the model finish; GGUF models default to it, Trance models to 160). **Thinking** turns on a model's reasoning, with Low, Medium and High where the model has levels. It is the same setting as the **Think** button under the message box.
- **Model.** **Context** is the window the model can keep in mind, conversation and reply together, as a slider and a box. It applies to GGUF models, which start at 8,192 tokens (16,384 for models that think, because their reasoning uses a lot of the window) and can go up to what the file supports. Larger windows use more memory, and the line under the slider estimates how much the model will take with the size you have picked. A new size takes effect when the model is reloaded: set it, then press **Apply and reload**. Trance models show their fixed window.
- **GPU layers, KV cache and KV offload** control where the model runs and how much memory its context takes. Set them here and press **Apply and reload**, or enable **Open Loading Settings Upon Selection** in the model picker to review them before loading. See [GGUF models and runtimes](article://gguf).

Trance models share one set of sampling values and a fixed seed, so a reply can be repeated. **Each GGUF model has its own values.** It starts from what its file recommends, since many GGUF files carry the sampling values their authors suggest. If the file lists none, Trance uses the settings the authors publish where it knows them (gpt-oss, for example, wants temperature 1.0, top P 1.0 and top K 0) and llama.cpp's usual defaults otherwise. A line under the sampling values says which applies. Your changes and context choice are remembered for that model only, and its seed starts as **Random**. A model's own page is the best source when it recommends something different.

If a model repeats itself, try the values on its page, a larger context, or a different seed. Generation settings lock while the model writes a reply.

## Tools and Shared Context

Open **Tools → Shared Context** in the right sidebar. All tools start off on a fresh installation. For example, enable **Date and time** to ask the model what day next Friday falls on. **Time zone** is a separate choice. Each enabled row previews the value that goes to the model.

- **Context usage** gives the previous token count and the active window size. The app labels estimates. The count excludes your new message.
- **Model information** shares the model name, format and available architecture and quantization details.
- **Hardware information** shares the CPU architecture, logical CPU count and available memory specifications.
- **Generation settings** shares the sampling values, reply limit and thinking mode when supported.
- **Conversation information** shares the number of prior messages and the age of the chat when known.

Trance LLM adds the selected details to the prompt when you send or regenerate a message. They take up a little context space. The original message stays unchanged in history and exports. The model may repeat shared information in its reply.

The **Tool profile** menu at the top of **Tools** starts with **Use Defaults**. Choose it at any time to clear this chat’s tool overrides. To make a profile, set the callable tools you want, choose **Save current selection…** and enter a name. You can save a selection with every tool off.

Hover over a saved profile to see its tools, then select it to apply it to this chat. **Overwrite profile** replaces a saved selection with the current switches. **Rename profile** and **Delete profile** leave the switches unchanged. Profiles skip hidden tools, leave shared context and approvals unchanged, and still ask before turning on terminal commands.

Use **All** or **None** to switch a whole section on or off for this chat. In **More → Tools**, use **Show in sidebar** to choose which tools appear and **Default state** to set each one to **On** or **Off**. **All on** and **All off** change the defaults for all visible tools in that section. Hiding a tool disables it for every chat and clears its default. Group actions skip hidden tools.

New chats, temporary chats, copies and branches start with your defaults. A change in the sidebar overrides that tool's default for this chat until you close the app. Compare and speech-only models skip Shared Context.

## Workspace and Utilities

Below Shared Context, **Tools** has switches that let the model *do* things. The same defaults and per-chat switches apply here. A switch you turn on applies from your next message or regenerated reply; one you turn off stops working at once, even in a reply already being written.

Tools need a **GGUF model**, and one trained to call them: the panel says so when a model's chat template does not mention tools. Trance and speech-only models cannot use them. The switched-on tools are described to the model with every message, which takes up context, so turn on what you need.

File operations and utilities run in the background, one call at a time. **Stop** discards unfinished reads and cancels pending calls. If the app has already started an approved file change, it finishes that change before stopping.

**Tool call limit per turn** is the most calls the reply to one message can make, from 1 to 64 (20 at first). After the last one the model has to answer in words. Set it in **More → Tools** or the chat sidebar. Both controls update the same saved limit for all chats.

The **Workspace** file tools work in one folder, initially `Workspace/<chat>/` in your home folder, or one you choose (see below). Absolute paths, `..` and links are refused.

- **List files** can focus on a subfolder, depth or file extensions. Large listings include instructions for getting the next page.
- **Search** combines filename and content search with searches of supplied text. Ask for a phrase in a file, a folder and its subfolders, or the entire workspace. The model can count occurrences, match case, filter by extension and continue from the last result. Search can see filenames and matching excerpts even when **Read files** is off. To include up to three surrounding lines from files, enable **Read files**.
- **Read files** can request a line range, continue inside a long line, or pick a PDF page, a PowerPoint slide or an Excel worksheet. Line and column numbers start at one. Text files must be UTF-8 and at most 4 MB. A vision model can also use this tool to view an image.
- **Present files** lets the model show up to 20 existing workspace files per call as cards below its answer. Choose **Open** to use your system’s default application for that file type. Trance asks for confirmation before opening recognized executables and launchers. The **⋯** button beside it offers **Save as…**, **Show in folder** and **Copy path**. **Save all** keeps existing files and numbers new copies when names collide. Cards reference the original files. If a file changes or moves, ask the model to present it again.
- **Edit files** supports up to 32 replacements in one text file per call. Each original passage must be unique. Replacements cannot overlap. You can review the combined changes together. If a passage is missing, another edit conflicts or the file changes while approval is pending, the entire batch is skipped.
- **Create folders**, **Create files** and **Rename files** work inside the workspace. Creating a file also creates missing parent folders. Rename moves one file to a new name or subfolder. Neither action overwrites an existing file. The model can write up to 256 KB of text at once. A chat's folder can grow to 200 files and 100 folders.
- **Create documents** saves a new PDF, Word document, slide deck or Excel workbook. Ask for headings and bullets, slides with a title and short points, or a table with a header row. Approval shows the proposed text. To revise a document, enable **Read files** and ask for a new copy. Existing documents keep their original formatting and contents.

### Terminal commands

**Terminal command** is off at first. Confirm when enabling it for this chat or as a default, including through **All**. If you previously used Isolated mode, enable the tool again to use it with your account permissions.

Commands run directly in the real workspace through Bash on Linux or Windows PowerShell on Windows. They can read, change or delete files outside the workspace and use the network. The app refuses to run commands when started with administrator or root privileges.

Each request shows the command, what the model expects it to do, why it needs it and the working directory. You can edit the command. The explanation still describes the original proposal. Choose **Run once**, **Decline** or **Stop reply**. File auto-approval never approves a command. Commands and output go to the model and saved chats retain them. Check for sensitive information first.

When TranceLLM recognizes a script such as `python report.py`, use **View script** to inspect the workspace file, then **Back to command**. Preview supports visible UTF-8 scripts up to 256 KB in total. Previewing alone does not send the contents to the model. If the previewed script has changed when the app checks it before launch, the command needs another approval.

Under **More → Tools → Terminal settings**, expand **Command safeguards**. Ten checks start on. Nine look for destructive commands, privilege escalation, system changes, chaining, redirection, inline code, nested shells, network utilities and package installation. Turning off a check allows matching commands with a warning. The tenth limits environment variables passed to programs. Turning it off can expose credentials. **Restore recommended defaults** turns all ten back on.

These checks only recognize common patterns. A program can still access files, use the network or run other programs. Review scripts and build files carefully.

Commands stop after 30 seconds or 16,000 characters of output by default. Change these limits to 1–300 seconds and 1,000–64,000 characters in **Terminal settings**. **Stop** cancels a running command. Changes already made can persist.

### Workspace approvals

Set the **Workspace approval** default under **More → Tools**. For this chat, use the selector just below **Workspace folder** at the top of the Tools sidebar.

- **Always ask for approval** (the choice for every chat at first) shows you the whole new file, the lines an edit removes and adds, or the old and new name. Choose **Approve**, **Decline** (also Escape) or **Stop reply**. An edit is refused if the file changed while you were deciding.
- **Auto Review** asks the loaded model to check each proposed change in a fresh context. It receives the current request, clarifications you gave during this turn and the proposed operation. It has no tools. It can approve a change, ask you to decide or reject it. A rejection leaves the file untouched and tells the original model why. Another proposal for that path during the same turn requires your decision. If a review fails or the input is too large, you decide.
- **Always approve** makes each change as soon as the model asks. It applies from your next message; switching back to asking applies at once. When you close the app, each chat returns to the saved default.

Expand a tool under **Worked** to see the review and its reason. Reviews require an additional generation and do not use your tool or consultation limits. **Consult model** can stay off. For a terminal command, the reviewer considers the command, its stated effect and its purpose. You still choose **Run once**. Editing the command invalidates the recommendation.

The same model can repeat its mistakes. There is **no undo** for text edits. Copy anything you cannot lose before allowing automatic changes. Editing a file in `attachments/` changes the workspace copy, not the file you attached.

### Choosing a chat's workspace

The **Workspace folder** button at the top of Tools, below the shared tool call limit, names the folder this chat works in. Click it to:

- **Pick an existing workspace**, for example to carry on with the files of a chat you deleted. Two chats can share one.
- **Create a new workspace** with a name of your own.
- **Choose a folder** anywhere on your computer, such as a project. Hidden files and folders (names starting with a dot, like `.git` or `.env`) are excluded from file tools, `node_modules`, `venv` and `__pycache__` are left out of listings and searches, and file scans cover up to 2,000 files per batch. Your home folder itself, whole drives, system folders, hidden folders and the app's own folders cannot be chosen. Remember that the model can then read your files there, and change them with your approval.
- **Open folder** to see the files. You can put your own there for the model to read.

Switching moves no files, and the chat goes back to asking before every change. You cannot switch while a reply is being written.

### Files when chats are copied or deleted

Branching or duplicating a chat gives the copy its own copy of the files, except that a workspace you picked or a folder you chose stays shared. Deleting a chat whose workspace has files asks whether to keep them or delete them too; a workspace another chat uses is kept, and a folder you chose elsewhere is never deleted. **Settings → Workspaces → View and manage** lists every folder in `Workspace/`, with the chats using it, and can open, export (as a zip) or delete them. A temporary chat's files stay on disk after the chat is gone.

### Chats & models

Enable each action in **Tools → Chats & models**. The model can use **List chats** to see the titles and IDs of all saved chats. **Get response from chat** reads the latest assistant answer in another chat, or a particular answer by request ID. These read actions run without further confirmation when enabled. **Rename chat** still affects only the current conversation.

- **Create chat** starts a separate saved conversation. Try “Start a packing list in a new chat using my travel dates.”
- **Send message to chat** adds a prompt and its answer to an existing conversation. That model sees its own text history and the approved prompt.
- **List models** returns up to ten local chat models per call. Each entry gives an ID, name, format, loaded state, capability hints, maximum context and estimated memory for the configured context. Parameter counts and quantization appear when known. Tool and thinking hints come from the chat template. Dedicated speech models stay out of this list. Use the ID to choose between files with identical names.
- **Consult model** asks for a fresh answer using only the supplied prompt and optional role. Try “Consult the current model as a code reviewer and ask it to check this function.” The loaded model handles the request automatically, including when it is the only model installed. Choosing another model requires your approval. Expand the consultation under **Worked** to inspect its input and result. Each consultation counts toward the turn limit and you can run up to three per turn.

New chats and messages to existing chats always ask for approval. Consultations and delegated replies run one turn without tools or further delegation. TranceLLM loads one model at a time and switches back to continue the original reply. For a new or existing chat, `return_response` defaults to true. When false, the caller gets only the chat and request IDs with a completion receipt. The destination still keeps the answer.

### Timers and tasks

Enable individual clocks in **Tools → Timers & tasks**. They start off.

- **Timer** — “Remind me to check the oven in 5 minutes.” This starts a countdown.
- **Alarm** — “Remind me to leave tomorrow at 8 am.” Specify a date, today or tomorrow. A local time alone means the next occurrence.
- **Stopwatch** — “Time my practice session.” Ask for elapsed time, pause, resume, reset or stop it.
- **Manage timers** — “Add two minutes to the oven timer.” The model can list and cancel clocks in this chat and adjust timers and alarms.
- **Schedule task** — “Quiz me on our notes every Monday and Friday at 8 am.” Review the exact prompt, model, tools, local time and repeat rule. Approve once for the whole series or decline.

Timers and alarms request a system beep and show a popup. Choose **Snooze 5 minutes** or **Dismiss**. They never call the model. Closing the app cancels timers, alarms and stopwatches.

A scheduled task appears in gray below the conversation until it runs. Copy it, listen to it, edit its prompt or schedule, or double-click Delete to cancel it. A pending prompt stays out of the model’s context. Use the timer indicator or **View timers & schedules** to manage tasks across chats, pause, resume or skip the next occurrence. Choose once, daily, weekdays, weekly or a custom selection of weekdays.

The task runs in the original chat with the original model. It can use only approved read-only tools that are still enabled. It cannot access the internet, change files or schedule further tasks. A busy engine finishes first. If another model is loaded, switch back or eject it. The status bar links to a completed task in another chat.

Approved tasks in saved chats survive restarts in `Settings/tasks.json`. Nothing runs while TranceLLM is closed. Missed one-time tasks expire and recurring tasks move to the next future date. Disabling **Schedule task** cancels that chat’s pending tasks. Deleting a chat or discarding a temporary chat removes its clocks.

### Utilities and activity

**Utilities** run offline. They include **Calculator**, **Unit converter** (volumes are US measures), **Date arithmetic**, **Random numbers**, **Word and character counter**, **JSON formatter** and **CSV and Excel analysis**. The last three work on text the model passes to them, and also on workspace files while **Read files** is on. For an Excel workbook, ask for a sheet by name or use the first sheet. Analysis uses saved values and does not recalculate formulas.

**Ask a question** lets the model pause and offer two to four choices above the message box. The first choice is the model's recommendation. Select one or type your own answer, then press **Answer**. Your regular draft stays separate. **Decline** tells the model to continue without an answer. **Stop** ends the reply. Submitted answers are stored with the tool call in saved chats. File approval settings never answer questions for you.

**Rename chat** lets the model set the chat's name. While it is on and the chat still has the name the app gave it, your message is sent with a short instruction asking the model to name the chat; the instruction is not shown or saved. That first naming does not count against the call limit.

Renaming a chat, whether you do it or the model does, also renames its own workspace folder (not one you picked or chose, or one another chat shares). The letters and numbers at the end, which identify the chat, stay the same. If the folder cannot be renamed (because it is open in another program, say), the chat takes the new name and the folder keeps the old one.

Expand **Working…** to follow live tool previews as the model writes each call. The collapsed step shows the latest three lines and elapsed time. Click it to follow the formatted fields or choose **Raw** for the incoming JSON. Some models send the whole call at once. Only finished calls can run, and existing approval rules still apply. Stopping a draft keeps it for inspection and marks it as incomplete.

After you approve a terminal command, its output appears as the program sends it. Some programs buffer output until they finish. The preview follows recent text, and **Copy result** copies the output received so far within the configured output limit. Stopping a running command cannot undo changes it has already made.

When a reply uses tools, **Working…** shows the steps in order. While the model thinks, the current collapsed thinking step previews its last three lines. The preview disappears when the next step or the answer begins. Click a step to inspect a thought, an intermediate response, or a tool call. Expanded tool calls open in **Formatted** view. Each call has its own **Formatted / Raw** selector. Questions show the offered choices and your answer. File edits show added and removed lines from the recorded replacements, including whether the change was applied. Large edits may use separate before and after excerpts. Clock readings reflect the time of the call. Choose **Raw** for the original **Parameters**, **Auto Review** when used, and **Result**. Each **Copy** button copies the full original text, even when the preview is shortened or JSON is formatted for readability. The group folds into **Worked for …** when the reply ends. The final answer stays visible. The timer excludes time waiting for your answers or file approvals and stops when the final answer begins. Older chats keep their thoughts together if the original order was never recorded. **Stop** ends the whole sequence. Exports list the tools a reply used.

## Reply formatting

Replies are drawn from markdown: headings, lists, tables, quotes, links and callouts (`> [!NOTE]`, `TIP`, `WARNING` and the common Obsidian types). Code blocks name their language, carry a **Copy** link and are colored for that language: comments, strings, numbers, keywords, types, built-in names and more, for well over a hundred languages and formats (an unknown label gets general coloring). Math written as `$...$` or `$$...$$` is shown as readable Unicode, a text approximation rather than typesetting; anything it does not understand stays as the original LaTeX. Raw HTML in a reply is shown as text, never interpreted, and links open in your browser only when you click them.

## Long conversations

To stay responsive, a long chat shows its latest messages. Scroll to the top (or click **Show earlier messages**) to load more. A very long stretch of reasoning opens in pages too: scroll to its end, or click the link there, for the next part.

## Layout and shortcuts

Press **Ctrl+/** to list the shortcuts.

- **Ctrl+N** starts a chat and **Ctrl+Shift+N** starts a temporary chat.
- **Ctrl+M** opens the model picker. Filter by capability, runtime, memory, favorites or recent models. Right-click a row to toggle its star. Hardware and capability estimates can change when a model loads.
- **Ctrl+O** attaches files and **Ctrl+L** focuses the message box.
- **Ctrl+Shift+C** copies the latest answer.
- **Ctrl+,** opens Settings. Ctrl+F focuses search in Settings and Tools.
- Right-click a chat message and choose **Compare this prompt** to copy its prompt text to Compare. Comparison results are saved separately.

- **Ctrl+B** hides or shows the sidebar on any screen; **Ctrl+Shift+B** hides or shows the generation panel on Chat and Compare. The choices are remembered.
- The window can be made narrow enough to snap to half of a 1920 px screen. If the generation panel would not fit, it closes by itself and can be reopened once there is room.
- The **model button** sits under the message box, just left of **Send**, since the model is a choice about the next reply. It reads "Select a model" until one is loaded, then shows the model's name. It opens a searchable picker with **Browse…**, **Refresh list** and **Eject**.
- Picking a chat model replaces the previous chat model. **Eject** in the picker frees it. While a model loads, the picker's button reads **Cancel loading**. The status bar shows measured loading progress when available. GGUF models with multiple loading stages give each stage an equal share of the bar. After the weights load, initialization can take a little longer. Older runtimes may only show an animated indicator. **Default model** in Settings loads one at launch.

To compare two models on the same prompt, use **Compare**. It loads model A, then model B, with identical settings; with a fixed seed, two identical selections give matching output.
