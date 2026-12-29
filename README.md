# Qwen4-8G-JitRL

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

Portable, open-source launcher for a local inference stack:

```text
DSH / OpenAI-compatible harness
        │
        ▼
JitRL API  :8090
        │
        ▼
Strata     :8080  (Qwen4-35B-A3B UD-IQ4_XS, 1M context,
                   DFlash2, 8 GiB expert RAM, SSD tier, CPU vision)
```

Repository: <https://github.com/LaBravel/Qwen-JitRL>

## Features

- **Portable deployment folder** — copy the whole `Qwen4-8G-JitRL\` folder to
  another Windows PC and run `app\start.ps1`; no installer, no config file
- **JitRL API** — standalone OpenAI-compatible `/v1/chat/completions` with
  candidate generation, cross-request memory, reweighting, streaming, and
  `POST /jitrl/feedback`
- **Strata backend** — Qwen4-35B-A3B UD-IQ4_XS, 1M context, DFlash2 drafting,
  8 GiB expert RAM budget, SSD-tier experts, CPU vision
- **Loop guard** — repeated actions are penalized in the reweighting step instead
  of being dropped, so the evolver still sees them
- **Floating text overlay** — transparent, resizable, 2 Hz CPU / GPU / RAM /
  VRAM readout of the stack's own processes

The runtime binaries and the ~52 GB of model data are **not** part of this
repository; they live in `runtime\` and `strata-data\` next to it.

## Repository layout

`app\` is the source repository (the directory a git client tracks). It sits
inside the deployment folder next to the runtime binaries and model data, which
are never versioned:

```text
Qwen4-8G-JitRL\                deployment folder (copy this whole folder)
├─ app\                        this repository — code only
│  ├─ start.ps1                start Strata + JitRL API + floating overlay
│  ├─ stop.ps1                 stop overlay + JitRL API + Strata
│  ├─ src\server.mjs           OpenAI-compatible JitRL API
│  ├─ src\memory.js            cross-request memory + reweighting
│  ├─ src\package.json
│  ├─ README.md  LICENSE  .gitignore
├─ runtime\                    Strata CLI/engine + Node runtime   (not versioned)
├─ strata-data\                models, packs, DFlash2, JitRL state (not versioned)
├─ localappdata\               portable Strata launch state        (not versioned)
├─ logs\                       launcher / overlay logs             (not versioned)
└─ api-key.txt                 local API key                       (not versioned)
```

Only two user-facing scripts are needed, and there is no config file, no
installer and no packaged `.exe`. All editable parameters are at the top of
`start.ps1`.

## Git

```powershell
cd app
git init
git add .
git commit -m "Qwen4-8G-JitRL: JitRL API + portable launcher"
```

`.gitignore` keeps secrets, logs, `node_modules` and `*.bak*` out of the
repository. `runtime\`, `strata-data\`, `localappdata\` and `api-key.txt` live
one level above the repository and are not reachable from `git add .`.

## Portable folder

Copy the **whole `Qwen4-8G-JitRL` folder** (app + runtime + strata-data +
localappdata + api-key.txt) to another Windows PC and run `app\start.ps1`. The
folder carries:

```text
runtime\strata\control      Strata CLI + bundled Python
runtime\strata\components   Strata engine + strata-vision
runtime\node\node.exe       Node runtime for JitRL API
strata-data\Models\...      Qwen4 GGUF shards + mmproj
strata-data\models\...      prepared trunk / expert profile
strata-data\packs\...       Strata pack + tokenizer
strata-data\dflash2\...     DFlash2 pack + draft vocabulary
strata-data\jitrl\...       JitRL memory / trajectories / policy logs
localappdata\Strata\...     portable launch/runtime state
app\src\...                 JitRL API source (this repository)
api-key.txt                 local API key used by Strata and JitRL
```

Requirements on the target PC:

- Windows
- an NVIDIA GPU/driver capable of the 8 GB profile (or edit the profile for
  another machine)
- the folder can be copied to any path; `start.ps1` uses `$PSScriptRoot` for the
  code and `$StackRoot` (its parent directory) for runtime/model data, and
  re-creates its own launch state inside that folder

The model files are hard-linked into this folder on the source machine to avoid
duplicating the ~60 GB. A normal folder copy (Explorer/robocopy/zip) copies the
actual file contents to the target PC.

## Start / stop

From the repository (or use `.\app\start.ps1` from the deployment root):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\stop.ps1
```

`start.ps1` starts the model directly, without needing the Strata UI or a saved
preset:

- Strata is started from `runtime\strata\control\bin\strata.cmd`
- model comes from `strata-data\Models\Qwen4-35B-A3B-UD-IQ4_XS`
- `--data-dir` is `strata-data`
- model cache/engine state is kept inside `localappdata`
- JitRL API is started from `src\server.mjs`
- the overlay is started as a hidden child process of `start.ps1`

## Parameters to edit

Top of `start.ps1`:

```powershell
$StackRoot        = Split-Path -Parent $PSScriptRoot   # deployment root
$ModelPath        = Join-Path $StackRoot 'strata-data\Models\Qwen4-35B-A3B-UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
$CustomLabel      = 'Qwen4-35B-A3B UD-IQ4_XS'
$DataDir          = Join-Path $StackRoot 'strata-data'
$StrataCli        = Join-Path $StackRoot 'runtime\strata\control\bin\strata.cmd'
$QwenModel        = 'qwen4-35b-a3b-custom-qwen4-35b-a3b-ud-iq4-xs'
$QwenPort         = 8080
$KeyFile          = Join-Path $StackRoot 'api-key.txt'
$JitRlPort        = 8090
$JitRlModel       = 'qwen4-jitrl'
$NodeExe          = Join-Path $StackRoot 'runtime\node\node.exe'
$StateDir         = Join-Path $StackRoot 'strata-data\jitrl'
$OverlayRefreshHz = 2
```

Changing the port only requires editing `start.ps1`. `-StackRoot` can also be
passed explicitly if the deployment folder is arranged differently. For
DSH/harness, update the base URL to match `$JitRlPort`:

```yaml
baseURL: http://127.0.0.1:8090/v1
model: qwen4-jitrl
```

## Performance profile (12 GB stack budget)

`start.ps1` is tuned for the RTX 5060 Laptop 8 GB / 32 GB RAM box while keeping
the whole stack (strata, strata-vision, both Python helpers, the JitRL API node
and the overlay) under 12 GiB working set:

```text
resident-budget-gib=6    pinned experts in RAM (~5.6 GiB actual), leaves room for caches
prompt-cache=6           checkpoints every ~16k tokens; a 100k prompt is reused in ~0.5 s
conversation-cache-mib=512
prefill=4096             engine clamps to 2304 to fit the expert cache
draft-conf=0.80          DFlash2 window confidence, ~82-86% draft acceptance
draft-cap=6
kv-resident=20480
expert-cache=3000
host-core=last
pool-affinity=p-cores
adapt-async=1
```

Measured with this profile (reasoning off decode benchmark):

- decode: ~24-25 tok/s on ~320-token answers, draft acceptance 82-86%
- cold prefill: ~1000 tok/s (34k tokens in ~34 s, 97k tokens in ~97 s)
- 97k-token conversation: extension and small rewrite reuse 97,281 tokens in
  ~0.5 s
- stack working set after a long conversation: ~11.4 GiB total

Trade-offs: `resident-budget-gib` above 6, a larger `prompt-cache`, or a larger
`conversation-cache-mib` can push the stack over 12 GiB. Higher `draft-conf`
(0.9) reduces draft count and measured slower; lower values (0.4-0.7) give
lower acceptance. `prefill=auto` was slower (700-930 tok/s).

## JitRL API source

- `src\server.mjs` — standalone HTTP service (no DSH plugin): `/v1/chat/completions`,
  candidate generation, JitRL reweighting, `/jitrl/feedback`
- `src\memory.js` — memory store, task/action keys, `reweight()`
- `src\package.json` — `"type": "module"`, `npm start` runs `node server.mjs`

Run it manually with the same environment variables `start.ps1` sets
(`QWEN4_BASE_URL`, `QWEN4_MODEL`, `STRATA_QWEN4_API_KEY`, `JITRL_MEMORY_PATH`,
`JITRL_TRAJECTORY_PATH`, `JITRL_POLICY_LOG_DIR`, …).

## Floating overlay

Text only:

```text
Qwen4-8G-JitRL
CPU   12.3%
GPU   34.0%
RAM   18.4 GB
VRAM  6.8 GB
```

- Values are **used by this stack**, not the whole PC:
  - `strata.exe`, `strata-vision.exe`
  - Strata `serve.server` / `strata_control.runtime` Python processes
  - JitRL API Node process from `strata-data\jitrl\api.pid`
- Windows GPU Engine / GPU Process Memory counters are filtered by those PIDs
- **2 Hz** refresh by default (`$OverlayRefreshHz = 2`)
- **Transparent, borderless background** (WinForms transparency key; no chart
  or image rendering)
- Drag the text to move; drag any window edge or the bottom-right `◢` to resize
- `×` closes the overlay process
- `stop.ps1` also stops the overlay

## JitRL loop guard

The API no longer lets JitRL memory replay old answers/tool calls, but it does
**not** discard candidates. Repetition is a negative reward term in the
JitRL reweighting step, so the candidate remains available to the evolver:

- tracks the recent assistant actions in the current conversation
- applies a repetition penalty to **memory text candidates**, memory tool
  candidates, and freshly generated candidates that repeat a recent action
- counts repeated actions over a long history window (default 400 actions),
  not just the last 12, so slow alternation loops are penalized too
- a repeated action cannot cash in a positive memory advantage: its learned
  reward from an earlier state is clamped to ≤ 0 for the current step
- repeated memory candidates get an extra `JITRL_MEMORY_REPEAT_PENALTY`
  (default 0.5); while any non-repeated candidate exists, a repeated one is
  capped strictly below the best non-repeated candidate, so an old answer can
  never be replayed as this turn's answer
- keeps all candidates in the reweighting/evolution path; none are filtered
  out for repetition
- adds a short “do not repeat these exact actions” block to the policy prompt
- prefers fresh policy candidates when memory and policy scores tie
- repairs common Qwen JSON defects (unescaped quotes/newlines inside strings)
  before falling back to the direct model

The policy head receives the harness request in **native form**: the DSH
system prompt (skills, AGENTS rules, workspace instructions), the conversation
messages with their original roles and tool results, and the full tool
definitions. Nothing is summarized away to a small custom prompt.

The conversation prefix is kept **stable** as the turn grows: every prompt
extends the previous one, which is what allows Strata's conversation cache to
reuse the KV of earlier tokens. A sliding window would change the prefix every
step and force a full cold prefill (minutes on this 8GB/SSD box). Only when the
absolute budget (`JITRL_POLICY_CONTEXT_TOKENS`, default 800000 estimated
tokens) is exceeded does the API keep the newest messages plus the first user
request and drop the oldest middle messages.

## Thinking / reasoning

Qwen4 can return `reasoning_content`. The API forwards the client's
`reasoning_effort` to the policy / final-answer call and returns the resulting
`reasoning_content` in both the JSON response and as a stream delta before the
tool call or content. Reasoning tokens count toward `max_tokens`, so the
policy call raises its budget to `JITRL_POLICY_REASONING_MAX_TOKENS`
(default 8192) when thinking is on.

The DSH provider must declare the ability; otherwise DSH treats the model as
non-reasoning and never displays a thinking block. In the provider profile:

```yaml
strata-qwen4-jitrl:
  reasoning: high            # default level
  models:
    - id: qwen4-jitrl
      reasoningEfforts:
        off: "off"
        low: "low"
        high: "high"
        xhigh: "xhigh"
```

A hard loop breaker forces a final answer when:

- 40 consecutive tool calls were made without any assistant text
  (`JITRL_MAX_TOOL_STEPS`), or
- the same action repeated 6 times inside that tool streak
  (`JITRL_LOOP_REPEAT_LIMIT`).

The breaker calls the model with a dedicated final-answer prompt and returns
that text as the response, so the harness terminates the turn instead of
looping forever. The policy log records it under `repetition.loopBreaker` and
`loopBreaker`:

```json
"repetition": {
  "penalizedMemoryRepeats": 0,
  "memoryTextCandidates": 0,
  "chosenPenalty": 0,
  "warningCount": 0,
  "toolStreak": 0,
  "maxRepeat": 0,
  "loopDetected": false,
  "loopBreaker": null
}
```

Other knobs: `JITRL_POLICY_CONTEXT_TOKENS` (default 800000),
`JITRL_REPETITION_HISTORY_WINDOW` (default 400),
`JITRL_MEMORY_REPEAT_PENALTY` (default 0.5),
`JITRL_FINALIZE_MAX_TOKENS` (default 4096),
`JITRL_POLICY_REASONING_MAX_TOKENS` (default 8192).

## State, concurrency and reliability

- `memory.json` and `trajectories.json` are written atomically (temp file +
  rename) under one in-process writer lock, so concurrent DSH sessions and the
  background evaluator cannot lose each other's updates or leave half-written
  JSON.
- Memory is cached per process and re-read only when its mtime changes; only
  the entries for the current taskKey are handed to reweighting.
- Trajectories are capped at `JITRL_MAX_TRAJECTORY_STEPS` (default 500) steps
  per session; memory is capped at `JITRL_MEMORY_MAX_ENTRIES` (default 5000).
- Client disconnects propagate as an AbortSignal to the upstream Strata
  request, so stopping a DSH turn does not keep the model busy.
- Upstream calls use `node:http(s)` with configurable timeouts
  (`JITRL_TIMEOUT_MS`, `JITRL_POLICY_TIMEOUT_MS`, default 30 min) and cancel on
  abort. No undici 300 s headers timeout.
- Workspace digests are computed only for tasks that have workspace-scoped
  memory entries, and cached for `JITRL_WORKSPACE_DIGEST_TTL_MS` (default
  5000 ms).
- The evaluator conversation view is built only when a final text answer is
  actually produced.
- Policy logs are pruned to the newest `JITRL_POLICY_LOG_RETENTION` (default
  1000) files off the request path.
- Loop breaker: when the policy already chose a text answer, that answer is
  used as-is; the dedicated final-answer call only runs when the policy wanted
  another tool call.
- `GET /health` (no auth) reports uptime, active requests and counters.
  `GET /jitrl/status`, `GET/DELETE /jitrl/memory`, `POST /jitrl/feedback`
  require the API key.

## Harness interface

`start.ps1` prints:

```text
baseURL : http://127.0.0.1:8090/v1
model   : qwen4-jitrl
apiKey  : from api-key.txt
context : 1048576
input   : text, image
```

DSH provider: `strata-qwen4-jitrl`, display name `Qwen4-8G-JitRL`.

## Image / video

- Image understanding is enabled (`--vision cpu`, `mmproj-BF16.gguf`).
- Video understanding is not a native Strata input. It needs a separate
  decode/frame-sampling stage that turns video into multiple images. That stage
  is not included in these two scripts.

## Contributing

Issues and pull requests are welcome. By contributing you agree that your
contributions are licensed under the Apache License 2.0.

## License

Apache License 2.0 — the same license as the open-source
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) model. See
[LICENSE](LICENSE) for the full text.
