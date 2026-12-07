# Chatting: features and shortcuts

Chats are stored on your computer, under `data/gui/` in your project folder. Replies stream in as they are written; **Enter** sends and **Shift+Enter** adds a line. While a reply is being written the **Send** button becomes **Stop** and cancels it. You can keep typing during a reply, but Enter and Send wait until it has finished or been stopped; the box keeps what you typed.

## Chats and history

- **Drafts and temporary chats.** A new chat stays a draft until you send the first message, and empty drafts never appear in history. A **temporary chat** lives only in memory: it is never written to the history file, and it is discarded when you switch chats or close the app. **Save Chat** (top right) keeps it.
- **The ⋯ menu.** Right-click a saved chat, or use its ⋯ button, for **Rename**, **Duplicate**, **Export** and **Delete**. Export opens two choices to its side: **Export as Markdown** and **Export as JSON**. Markdown is for reading or sharing: your name and the model's name as headings, replies as written, reasoning quoted above its reply, and a note under any reply that did not finish. JSON keeps everything the app stores about the chat. Duplicate copies the whole chat as `<title> (copy)` (without an unfinished reply). Deleting the open chat opens a neighbor or a fresh draft. The menu keeps working while a reply is written, except that the chat being written into cannot be deleted until the reply is done.
- **Other chats while a reply is written.** You can open any other chat. The reply carries on in its own chat, a dot beside that chat in the sidebar shows where it is, and its text lands there whichever chat you are looking at. In other chats you can type, but nothing is sent until the reply has stopped or finished. A reply in a temporary chat keeps the view where it is.
- **Scrolling.** The view follows a reply while you are at the end of the chat. Scroll up and it stays where you put it; scroll back to the end and it follows again. The scroll bar can be dragged at any time, even while a reply streams in.
- **Search.** The search box matches titles and message text.
- **Context.** Completed earlier exchanges are sent with your next message. The engine drops the oldest whole exchanges when the context window is full. Interrupted or failed exchanges stay visible but are never sent back. A **Context** counter under the message box shows how full the window is; hover it for exact counts.

## Under each message

Every message ends with small buttons:

- **Copy** puts the text on the clipboard, markdown included.
- **Regenerate** (newest reply only) throws that reply away and writes a new one from the same message, with the model that is loaded and the generation settings as they are now. The message box is left alone. It waits while another reply is being written.
- **Edit** opens a popup (Ctrl+Enter or **Save** applies). Later prompts use the edited text. Editing your message does not write a new reply.
- **Branch** copies the chat up to and including that exact message, yours or a reply, into a new chat titled `<title> (branch)` and opens it. Branching at your message leaves the reply it got behind. The original is untouched.
- **Delete** removes that one message and nothing else. Click once, then again within three seconds to confirm. Deleting the last message in a saved chat deletes the chat. The model is only ever sent a strictly alternating conversation: a message of yours whose reply was deleted is sent together with your next one, and a reply whose message was deleted is joined to the reply before it (or left out if none comes before).

A message of yours that nothing has answered (a branch ends on one, and so does a chat whose reply you deleted) shows a **Generate response** button instead, which writes the reply it never got.

A reply also shows its speed (for example `42.7 tok/s`) and, when it ended early, why: `stopped`, `response limit reached` or `context window full`. Hover the speed for the total tokens and seconds. For GGUF models the speed is the server's generation speed and leaves out the time spent reading your prompt.

## Think

The **Think** toggle turns on a model's thinking mode. It works only for GGUF models whose chat template supports it, and is greyed out with an explanation otherwise. The reasoning appears above the reply in a rounded, outlined box, open while the model thinks. Click its header at any time to collapse it; a collapsed box that is still thinking shows only the line being written. When the answer starts, a box you have not touched folds to "Thought for N s"; one you opened or closed yourself stays as you left it, and you can click any finished box to open or close it. Reasoning is never sent back to the model on later turns.

Some models have several levels (a template that takes `reasoning_effort`, as gpt-oss does). For those, **Think** opens a list with **Low**, **Medium** and **High**, plus **Off** and **Minimal** when the template allows them.

## Generation settings

The right-hand panel is the one place to change how any model generates. Every setting is always shown, in the same place, for every model. A setting that does not apply to the loaded model is dimmed, and its tooltip says why (a Trance model has no thinking mode and a fixed context window, for example). Hover or select a setting and its description appears at the bottom of the panel. The line under **GENERATION** names the model the values belong to.

- **Sampling.** Temperature, Top P and Top K have a slider and a box, so you can drag or type. **Seed** repeats a reply when you give the same one. **Reset** goes back to the model's starting values.
- **Output.** **Max tokens** caps the reply length (**No limit** lets the model finish; GGUF models default to it, Trance models to 160). **Thinking** turns on a model's reasoning, with Low, Medium and High where the model has levels. It is the same setting as the **Think** button under the message box.
- **Model.** **Context** is the window the model can keep in mind, conversation and reply together, as a slider and a box. It applies to GGUF models, which start at 8,192 tokens (16,384 for models that think, because their reasoning uses a lot of the window) and can go up to what the file supports. Larger windows use more memory. A new size takes effect when the model is reloaded: set it, then press **Apply and reload**. Trance models show their fixed window.

Trance models share one set of sampling values and a fixed seed, so a reply can be repeated. **Each GGUF model has its own values.** It starts from what its file recommends, since many GGUF files carry the sampling values their authors suggest. If the file lists none, Trance uses the settings the authors publish where it knows them (gpt-oss, for example, wants temperature 1.0, top P 1.0 and top K 0) and llama.cpp's usual defaults otherwise. A line under the sampling values says which applies. Your changes and context choice are remembered for that model only, and its seed starts as **Random**. A model's own page is the best source when it recommends something different.

If a model repeats itself, try the values on its page, a larger context, or a different seed. The panel locks while a reply is being written.

## Reply formatting

Replies are drawn from markdown: headings, lists, tables, quotes, links and callouts (`> [!NOTE]`, `TIP`, `WARNING` and the common Obsidian types). Code blocks name their language, carry a **Copy** link and use simple syntax colors. Math written as `$...$` or `$$...$$` is shown as readable Unicode, a text approximation rather than typesetting; anything it does not understand stays as the original LaTeX. Raw HTML in a reply is shown as text, never interpreted, and links open in your browser only when you click them.

## Layout and shortcuts

- **Ctrl+B** hides or shows the sidebar on any screen; **Ctrl+Shift+B** hides or shows the generation panel on Chat and Compare. The choices are remembered.
- The window can be made narrow enough to snap to half of a 1920 px screen. If the generation panel would not fit, it closes by itself and can be reopened once there is room.
- The **model button** sits under the message box, just left of **Send**, since the model is a choice about the next reply. It reads "Select a model" until one is loaded, then shows the model's name. It opens a searchable picker with **Browse…**, **Refresh list** and **Eject**.
- Picking a model loads it and replaces the previous one; only one is in memory. **Eject** in the picker frees it. While a model loads, the picker's button reads **Cancel loading**. **Default model** in Settings loads one at launch.

To compare two models on the same prompt, use **Compare**. It loads model A, then model B, with identical settings; with a fixed seed, two identical selections give matching output.
