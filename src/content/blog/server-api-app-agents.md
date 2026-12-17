---
title: "App, API, Server: How Agents Actually Work"
pubDate: 2026-12-17
description: "An app turns tokens into actions. An API standardizes the conversation. A server runs the model. Follow one real request through pi, the OpenAI API, and llama.cpp to see how they fit together."
category: "AI"
tags: ["AI", "llama.cpp", "agents", "inference", "llm", "tutorial"]
---

# App, API, Server
My first experience with agents came when Amazon's Kiro gave me a free subscription to its beta program. I remember prompting the agent to analyze data from the MLPerf 5.0 results and boom: it went off running, reading files, creating scripts, making graphs, etc. I had never seen anything like it. However, as the honeymoon wore off, I began to realize there was a sophisticated interplay between the model and the Kiro software: if models are token-generation factories whose tokens get translated to text, how does a model tell the app that it wants to act in its digital world? That interplay is exactly what we will uncover here.

## 10,000-Foot View
Agents are everywhere now, and the ecosystem is evolving rapidly; however, almost any interaction with an agent goes through the same three layers:

| Layer | Examples | What it does | On my Mac Studio |
|---|---|---|---|
| **App** | pi, Open WebUI, ADK, your own loop | Keeps the transcript, translates it to and from the API through an adapter, executes tool calls, loops | pi terminal |
| **API** | OpenAI-compatible `/v1/chat/completions` | The contract: messages and tools in, a completion (maybe a tool call) out | OpenAI JSON over HTTP |
| **Server** | llama.cpp, vLLM, SGLang | Owns the model: renders the chat template, runs the forward pass with its own engine and optimizations, parses the output back into JSON | `llama-server` running Qwen4-35B-A3B (8-bit GGUF, Metal GPU) |

On my Mac Studio, one request travels through those layers like this:

<div class="diagram-scroll">
  <img src="/assets/images/server-api-app-overview.png" width="2400" height="1140" alt="Diagram of one agent request, end to end. In the app (pi, Open WebUI), your prompt and tool output are added to the transcript, and an adapter turns it into JSON. The API carries messages, tools, and reasoning_effort to the server (llama-server). The server renders the JSON through a chat template into text, Qwen4-35B-A3B predicts the next token, and a parser turns the output text back into JSON. The API returns reasoning_content, tool_calls, and content to the app, where an adapter adds them to the transcript." />
</div>

Notice how the `SERVER` abstracts everything about the model: it loads its weights, accepts incoming requests, renders each request into the model's chat template, runs the forward pass, and translates the output back into JSON. In contrast, the `APP` never touches the model; it keeps the conversation in its own transcript, runs tool calls, and uses an **adapter** to translate that transcript to and from the API's JSON. Linking these two together, the `API` is the contract that promises the `APP` one way to talk to any model, and promises the `SERVER` one way to talk to any app. In other words, it standardizes the conversation between the two.

To see how it all fits together, we will follow a single request from my pi terminal all the way down to the model and back up again.

## Request Lifecycle

### 1. The app builds the request
When you enter a prompt in pi (or similar), it gets packaged into JSON in the OpenAI API format: the system prompt, rules, tools, thinking level, and your prompt. Here is the request we will follow (pi's real system prompt is ~2,400 tokens, so it's trimmed, along with all tools but two):

```json
{
  "model": "qwen4-35b-a3b",
  "stream": true,
  "reasoning_effort": "xhigh",
  "messages": [
    { "role": "system", "content": "You are a coding assistant running inside pi, a coding agent harness. …\n<tools>\n- read: Read file contents\n- bash: Execute bash commands (ls, grep, find, etc.)\n</tools>\n<rules>\n- Use read to examine files instead of cat or sed.\n- Be concise in your responses\n</rules>" },
    { "role": "user", "content": [{ "type": "text", "text": "what port and context size does qwen4 run with? check models/llamacpp/models.conf" }] }
  ],
  "tools": [{
    "type": "function",
    "function": {
      "name": "read",
      "description": "Read the contents of a file. …",
      "parameters": {
        "type": "object",
        "properties": {
          "path":   { "type": "string", "description": "Path to the file to read (relative or absolute)" },
          "offset": { "type": "number", "description": "Line number to start reading from (1-indexed)" },
          "limit":  { "type": "number", "description": "Maximum number of lines to read" }
        },
        "required": ["path"]
      }
    }
  }, { "…": "bash" }]
}
```

Notice that the tools show up twice. The `<tools>` list inside the system prompt is just pi's one-line summary: plain text that nothing parses. The `tools` field is the real registration: a JSON Schema per tool, telling the model exactly which arguments exist. But how did pi know which piece goes in which field? We will explore that next.

### 2. Pi speaks the API
One of the key responsibilities of an app is to create and parse JSON that complies with the OpenAI API standard. However, this does not mean the app has to use that standard to keep its own history. For example, below is the same conversation as step 1 from pi's own transcript (`~/.pi/agent/sessions/…/*.jsonl`, trimmed):

```json
{ "role": "system",
  "sections": {
    "preamble": "You are a coding assistant running inside pi, a coding agent harness. …",
    "tools":    "<tools>\n- read: Read file contents\n- bash: Execute bash commands (ls, grep, find, etc.)\n…</tools>",
    "rules":    "<rules>\n- Use bash for file operations like ls, rg, find\n- Use read to examine files instead of cat or sed.\n…</rules>",
    "docs": "…", "project_context": "…", "cwd": "<cwd>\n/Users/esalum/Developer/HomeGateway\n</cwd>"
  },
  "toolsAdded": [
    { "name": "read", "description": "Read the contents of a file. …", "parameters": { … } },
    { "name": "bash", … }, { "name": "edit", … }, { "name": "write", … }
  ] }

{ "role": "user",
  "content": [{ "type": "text", "text": "what port and context size does qwen4 run with? check models/llamacpp/models.conf" }],
  "timestamp": 1797335325722 }
```
Comparing this to the JSON from step 1, you will see the following differences:
* In pi, the system prompt is a set of named `sections`; in the API request, it's one long `content` string. 
* In pi, the tools live *inside* the system record, as `toolsAdded`; in the API request, they get their own top-level `tools` field. 

The difference gets starker once the model replies. Below is a thought followed by a tool call, from pi's own transcript:

```json
{ "role": "assistant",
  "content": [
    { "type": "thinking", "thinking": "Let me look at the file.", "thinkingSignature": "reasoning_content" },
    { "type": "toolCall", "id": "K4uNhVm5…", "name": "read", "arguments": { "path": "models/llamacpp/models.conf" } }
  ],
  "usage": { "input": 4, "output": 38, "cacheRead": 2933, "reasoning": 7, … },
  "stopReason": "toolUse",
  "durationMs": 345,
  "thinkingLevel": "xhigh" }

{ "role": "toolResult",
  "toolCallId": "K4uNhVm5…",
  "toolName": "read",
  "content": [{ "type": "text", "text": "# llama.cpp models served natively on the Mac Studio (Metal GPU).\n…" }],
  "isError": false,
  "durationMs": 3 }
```

In the OpenAI API request, those same records become:

```json
{ "role": "assistant",
  "content": null,
  "reasoning_content": "Let me look at the file.",
  "tool_calls": [{
    "id": "K4uNhVm5…",
    "type": "function",
    "function": { "name": "read", "arguments": "{\"path\":\"models/llamacpp/models.conf\"}" }
  }] }

{ "role": "tool",
  "tool_call_id": "K4uNhVm5…",
  "content": "# llama.cpp models served natively on the Mac Studio (Metal GPU).\n…" }
```

Comparing and contrasting, we find that:

* **Same facts, different shape.** Pi keeps the reply as a list of typed blocks (`thinking`, `toolCall`); the request splits them into separate fields (`reasoning_content`, `tool_calls`). Even the arguments change: an object in pi, a JSON string in the request.
* **Different names.** Pi says `toolResult`, the standard says `tool`.
* **Some fields never leave pi.** `usage`, `stopReason`, `durationMs`, `thinkingLevel`, and `isError` are in pi's log, but nowhere in the messages it sends.

The last point is important because it means that pi's own transcript can be more fine-grained than what the OpenAI API requires. For example, pi knows whether a tool failed, but a `tool` message in this API has no field for it, so pi's adapter leaves `isError` out. Point pi at Anthropic's API, which does have one, and the same record goes out with `is_error`. In other words, the app isn't bound by the standard: it records whatever it needs, and only translates when it's time to talk.

This translation happens in pi's `openai-completions` adapter, which walks the transcript and maps each record to the shape the standard expects:

| Pi's transcript | OpenAI request |
|---|---|
| `system` → `sections` | `messages[]`: `{ role: "system" }` |
| `system` → `toolsAdded` | `tools[]` |
| `user` | `{ role: "user" }` |
| `assistant` → `text` / `thinking` / `toolCall` | `{ role: "assistant" }` → `content` / `reasoning_content` / `tool_calls[]` |
| `toolResult` | `{ role: "tool", tool_call_id }` |
| thinking level (`xhigh`) | `reasoning_effort` |

> NOTE: the transcript is pi's own way of organizing data history, while the adapter is the serializer that conforms to specific API standards. Pi ships with several adapters (`openai-completions`, `openai-responses`, `anthropic-messages`, …), so pointing pi at a different kind of API swaps only the serializer. The transcript, the tools, and the loop stay the same.

To recap, the app translates its own transcript into a specific API standard, and that is what lets it talk to any server that speaks the same standard (e.g., vLLM, SGLang, llama.cpp).

(Curious how a tool gets registered in the first place, or what the adapter looks like in code? See [Inside pi](#inside-pi-tools-and-the-adapter) in the Supplemental section.)

Sweet. So the request leaves pi with every piece labeled (roles, tool schemas, thinking level) according to the API standard, but the model itself doesn't read JSON. Somebody has to turn that incoming JSON into a long string that the model understands. That is the responsibility of the server.

### 3. `llama-server` speaks the template
The serving engine (`llama-server` in my case) receives the incoming JSON and renders it into formatted text with the model's **chat template**: a small Jinja program that ships inside the GGUF. Every model family has its own template, and it is the model maker's way of standardizing the format of roles, tool registration, thinking effort, etc.

Below is the real Qwen4-family template rendering of our request, after one round of tool use (pulled from `llama-server`'s `/apply-template` endpoint, trimmed):

```
<|im_start|>system
Reasoning effort is set to xhigh.               ◀ reasoning_effort

# Tools                                         ◀ tools[]

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "read", "description": "Read the contents of a file. …", "parameters": {…}}}
{"type": "function", "function": {"name": "bash", …}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>system                              ◀ pi's system prompt
You are a coding assistant running inside pi, a coding agent harness. …
<tools>
- read: Read file contents
- bash: Execute bash commands (ls, grep, find, etc.)
</tools>
…<|im_end|>
<|im_start|>user                                ◀ my original prompt
what port and context size does qwen4 run with? check models/llamacpp/models.conf<|im_end|>
<|im_start|>assistant                           ◀ the model's previous turn
<think>The user wants to know what port and context size qwen4 runs with, and points to a specific file: models/llamacpp/models.conf. Let me read it.</think><tool_call>
<function=read>
<parameter=path>
models/llamacpp/models.conf
</parameter>
</function>
</tool_call><|im_end|>                          ◀ tool call ends
<|im_start|>tool                                ◀ pi's tool result
# llama.cpp models served natively on the Mac Studio (Metal GPU).
…
# NAME          PORT  CTX     SOURCE                          FLAGS
qwen4-35b-a3b   8083  131072  hf:unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL  --spec-type draft-mtp …
…<|im_end|>
<|im_start|>assistant
<think>                                         ◀ left open for the model
```

In the above, we see that:

* **`reasoning_effort` is just a sentence.** "Reasoning effort is set to xhigh." is literally all the model gets to know about how hard to think. That's also why the template, not the API, decides which levels exist (more on that in the [supplemental section](#shared-standard-different-capabilities)).
* **Tools are not a role.** Their schemas get pasted into a system turn along with instructions on how to call them. That is all "registering" a tool means: the model reads its schema.
* **It's all turns, and the last one is left open.** My prompt, the model's own `<think>` and `<tool_call>`, and pi's tool result are all written back in, so the model sees what it already decided. The open `<|im_start|>assistant` and `<think>` at the end are its cue to start thinking. (With `off`, the template writes a closed `<think></think>` instead.)

The important concept to internalize is that no matter which app or server sits in front of a specific model, every request ends up with the same rendered template:

<div class="diagram-scroll">
  <img src="/assets/images/server-api-app-one-template.png" width="2400" height="520" alt="Diagram: many apps, many servers, one template. pi, Open WebUI, and your loop all go through the OpenAI API to llama.cpp, vLLM, or SGLang. Every server leads to the same chat template, which ships with the model, and it produces the string Qwen4 was trained on." />
</div>

Many apps, many servers, one template, published by the people who trained the model. That's what makes the model *invariant* to every abstraction above it. 

### 4. The model expresses its intent
In step 3, we saw the template rendered after a full round of tool use: the model had already asked for `read`, and pi had already sent the result back. Let's dissect the model's response:

```
…
<|im_start|>user                                ◀ my original prompt
what port and context size does qwen4 run with? check models/llamacpp/models.conf<|im_end|>
<|im_start|>assistant                           ◀ the model's previous turn
<think>The user wants to know what port and context size qwen4 runs with, and points to a specific file: models/llamacpp/models.conf. Let me read it.</think><tool_call>
<function=read>
<parameter=path>
models/llamacpp/models.conf
</parameter>
</function>
</tool_call><|im_end|>                          ◀ tool call ends
…
```

This is how a model expresses intent to act on its digital world: it writes it! I'm hoping that by now you're starting to see that a model, much like a Linux command line, **only understands text**. To the model, calling a tool is no different than answering my question: both are just the next tokens. As such, a model is trained to wrap its intent in a specific text format (here, the one the `# Tools` block taught it, with the `read` and `path` names from the schema) and end its turn. From there, the server will parse that text and the app will execute it on the model's behalf.

### 5. The server parses it back into JSON
Great! But just like a Linux command does nothing until a shell interprets it, `<tool_call><function=read>…` does nothing until something interprets it. That is the job of the server's **parser**. Before anything goes back over the wire, it uses the same template rules in reverse: it recognizes when each phase starts and ends, and puts each one in its own JSON field:

<div class="diagram-scroll">
  <img src="/assets/images/server-api-app-parser.png" width="2400" height="600" alt="Diagram: how the server parsers turn model tokens into the JSON sent to pi. Text inside think tags goes through the reasoning parser into reasoning_content. Plain text is the leftover and becomes content. Text inside tool_call tags goes through the tool parser into tool_calls. An im_end token after a call sets finish_reason to tool_calls." />
</div>

Here is what that looks like for our request without streaming (`"stream": false`), a real response trimmed of IDs:

```json
{
  "choices": [{
    "finish_reason": "tool_calls",
    "message": {
      "role": "assistant",
      "content": "",
      "reasoning_content": "The user wants to know what port and context size qwen4 runs with, checking models/llamacpp/models.conf. Let me read that file.",
      "tool_calls": [{
        "type": "function",
        "function": {
          "name": "read",
          "arguments": "{\"path\":\"models/llamacpp/models.conf\"}"
        }
      }]
    }
  }],
  "usage": { "prompt_tokens": 473, "completion_tokens": 62 }
}
```

Notice what's missing: no `<|im_start|>`, no `<think>`. And look closely at the arguments: the model wrote its call in Qwen's XML format (`<function=read><parameter=path>…`), but pi receives OpenAI JSON. The parser translated it. The client never sees the model's native dialect, only the standard. And `finish_reason: "tool_calls"` together with a non-empty `tool_calls` array is *the signal*: "my turn stopped because I want something done, not because I'm done."

Pi actually streams, though, so the same thing arrives in pieces as server-sent events (SSE). Here are the real chunks (trimmed of IDs and timestamps):

```
data: {"delta":{"role":"assistant","content":null}}
data: {"delta":{"reasoning_content":"The"}}                ← thinking pane
data: {"delta":{"reasoning_content":" user"}}
data: {"delta":{"reasoning_content":" wants"}}
…
data: {"delta":{"tool_calls":[{"index":0,"id":"b2BUNL…",
        "function":{"name":"read","arguments":"{"}}]}}     ← call #0 begins
data: {"delta":{"tool_calls":[{"index":0,
        "function":{"arguments":"\"path\":\""}}]}}         ← argument fragments
data: {"delta":{"tool_calls":[{"index":0,
        "function":{"arguments":"models"}}]}}
…
data: {"delta":{},"finish_reason":"tool_calls"}            ← the signal
data: [DONE]
```

This is how pi knows which section it's in at any moment: `reasoning_content` deltas go to the thinking pane, `content` deltas to the answer, and `tool_calls` deltas to a tool call being assembled. The `index` is how it builds the list: the first fragment for an index carries the `id` and the tool `name`, and later fragments just append to the `arguments` string. Pi keeps one buffer per index and only parses the JSON once the call is complete, so its loop never sees half a tool call.

Great! Pi now has a complete tool call in hand. Next, it has to decide what to do with it.

### 6. The app acts and loops
Now pi takes over. The model has asked; pi decides:

<img src="/assets/images/server-api-app-tool-loop.png" width="960" height="1456" alt="Diagram: one tool call, step by step. 1. The model writes a tool_call for the read function. 2. The server parses it into tool_calls[0] = read with the path models/llamacpp/models.conf. 3. pi checks that read is one of its active tools, that the arguments match its schema, and that no hook blocks it. 4. pi executes the read. 5. The result becomes a tool turn. 6. The model is called again with the entire conversation plus the new turn, and the loop repeats." style="width: 420px; height: auto" />

If you come from an OS background, this should feel familiar: a process executes its own instructions, but when it needs a resource like a file, the kernel accesses it on the process's behalf. The model is the unprivileged process; the app is the kernel. The model asks, the app does (or refuses), and the result flows back into the conversation.

Those checks are where the model's "rights" live. In pi's plan mode, for example, `edit` and `write` are removed from the active tools, so they never even make it into the `tools` field: the model can't ask for what it doesn't know exists. And `bash` commands that aren't on a read-only allowlist get blocked. When Qwen4 tried `ls ~/.pi/agent/` in one of my plan-mode sessions, this is what came back as its tool result:

```
Plan mode: command blocked (not allowlisted). Use /plan to disable plan mode first.
```

The refusal is just another turn in the conversation, and the model plans its next move around it.

Here is the whole loop for our question, from the session log of a real pi run (thinking level `xhigh`):

<div class="diagram-scroll">
  <img src="/assets/images/server-api-app-real-run.png" width="2400" height="570" alt="Diagram: the two requests of a real pi run. Request 1 sends 2,450 tokens (0 cached); the model thinks for 5 tokens and makes 1 tool call, with stop reason toolUse. pi runs the read of models.conf in about 6 ms. Request 2 sends 3,228 tokens (2,492 cached); the model thinks for 43 tokens and gives the answer, with stop reason stop." />
</div>

The answer: port `8083`, a 131,072-token context. Two things jump out. First, the prompt *grows* every round. The server keeps no memory between requests, so pi re-sends the entire conversation each time. Second, most of it is cached: `llama-server` keeps the computed prefix around, so each round only pays for the new turns.

That's the entire loop. There is no magic runtime and no special model that understands anything beyond text. It's just a template, a parser, and a loop, with a standard API in between.

## Closing
Agents are incredible, and I encourage everyone to use them. However, treating the whole process as a black box keeps you from taking part in this exciting journey.

My hope with this blog is to shed light on the underlying mechanics that enable us to interact with agents. As a system, the entire process is magical. But once we decompose the abstractions, we find that we too can contribute to the magic, whether that's in the app, the API, or the server. 

## Supplemental
A few details that didn't fit the main flow, but that made things click for me.

### Inside pi: tools and the adapter
Step 2 glossed over where pi's tools come from and how the adapter translates its records. Here is the longer version.

#### What a tool actually is
Where do the tools in `toolsAdded` come from? Pi's built-in tools are plain code. Each one declares its arguments with a schema, plus the short lines that end up in the system prompt. Here is `read`, from pi's source:

```js
// pi-coding-agent/dist/core/tools/read.js (trimmed)
const readSchema = Type.Object({
    path: Type.String({ description: "Path to the file to read (relative or absolute)" }),
    offset: Type.Optional(Type.Number({ description: "Line number to start reading from (1-indexed)" })),
    limit: Type.Optional(Type.Number({ description: "Maximum number of lines to read" })),
});
export const readToolSystemPromptContribution = {
    snippet: "Read file contents",                                   // → <tools> summary line
    guidelines: ["Use read to examine files instead of cat or sed."], // → <rules> line
};
```

`Type.Object(...)` is TypeBox, which produces JSON Schema. So one source file feeds both halves of the system record: the `snippet` and `guidelines` become text in `sections`, and the schema becomes the `parameters` in `toolsAdded`.

Custom tools work the same way. A pi extension (a TypeScript file) calls `pi.registerTool` with a name, a description, a schema, and an `execute` function:

```ts
pi.registerTool({
  name: "greet",
  description: "Greet someone by name",
  parameters: Type.Object({ name: Type.String({ description: "Name to greet" }) }),
  async execute(toolCallId, params) {
    return { content: [{ type: "text", text: `Hello, ${params.name}!` }] };
  },
});
```

So to pi, a tool is just an object: a name, a description, a schema, and a function. Built-in or extension, they all land in the same list of active tools, and that list is what gets stamped into the system record. The schema goes to the model; the `execute` function stays with pi. The model only ever sees the *description* of the action, never the code behind it.

#### The adapter in code
Here is the code behind the table in step 2:

```js
// convertMessages + convertTools, in pi-ai's openai-completions adapter (simplified)
for (const msg of transcript) {
  if (msg.role === "system")     out.push({ role: "system", content: joinSections(msg) });
  if (msg.role === "user")       out.push({ role: "user", content: msg.content });
  if (msg.role === "assistant")  out.push({
    role: "assistant",
    content: text(msg),
    reasoning_content: thinking(msg),
    tool_calls: toolCalls(msg).map(tc => ({
      id: tc.id, type: "function",
      function: { name: tc.name, arguments: JSON.stringify(tc.arguments) },
    })),
  });
  if (msg.role === "toolResult") out.push({ role: "tool", tool_call_id: msg.toolCallId, content: text(msg) });
}
params.tools = currentTools(transcript).map(tool => ({
  type: "function",
  function: { name: tool.name, description: tool.description, parameters: tool.parameters },
}));
```

### Skills are not tools
Pi also loads Markdown files: **skills**, each a directory with a `SKILL.md`. They look like they register something, but they don't touch the `tools` field at all. Pi only adds each skill's name, description, and path to the system prompt. When a task matches, the model uses the `read` *tool* to load the `SKILL.md` and follows its instructions. In other words, skills are knowledge that rides on top of tools.

### Who gets to call what
The plan mode from step 6 is itself an extension. It calls `pi.setActiveTools(...)` to drop `edit` and `write` (so `convertTools` never sends them), and it listens to the `tool_call` event to block bash commands that aren't on its allowlist. Both checks live entirely in the app. The model never has any rights of its own.

### Shared standard, different capabilities
The API standardizes the shape of a request, not what every model can do. I learned that the hard way, from this line in my `llama-server` log:

```
got exception: {"error":{"code":400,"message":"reasoning_effort \"medium\" is not
supported by the chat template, supported levels: low, high, xhigh"}}
```

The request was a perfectly valid OpenAI request. The *model* just doesn't have a "medium" level. The standard is shared; the capabilities are not. And notice where the error comes from: the chat template. As we saw in step 3, `reasoning_effort` only turns into a sentence inside the template, so the template is what decides which levels exist.

The fix is a pi feature. Each model in pi's config can carry a `thinkingLevelMap` that says which thinking levels to offer and which value to send for each:

```json
{
  "id": "qwen4-35b-a3b",
  "api": "openai-completions",
  "contextWindow": 131072,
  "thinkingLevelMap": { "minimal": null, "medium": null, "low": "low", "high": "high", "xhigh": "xhigh" }
}
```

`null` hides a level, so pi never sends `"medium"` to a template that doesn't have one. Pi provides the knob; the values are specific to Qwen4.
