#!/usr/bin/env node
/**
 * JitRL-enabled OpenAI-compatible API over a local Qwen4 / Strata server.
 *
 * It is a standalone HTTP service (no DSH plugin): clients call /v1/chat/completions,
 * it generates candidate actions with the local Qwen4, reweights them with JitRL
 * cross-request memory, and returns the chosen tool-call/text as a normal
 * OpenAI response (or SSE stream). Reward is supplied explicitly through
 * POST /jitrl/feedback, which is the API-level equivalent of the DSH plugin's
 * evaluator.
 */
import { createServer, request as httpRequest } from 'node:http'
import { request as httpsRequest } from 'node:https'
import { readFile, writeFile, mkdir, rename, stat, readdir, unlink } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { homedir } from 'node:os'
import { randomUUID } from 'node:crypto'
import { actionKey, taskKey, stateText, reweight, workspaceDigest, cwdFromMessages } from './memory.js'

const HOME = homedir()
const env = process.env

function readSecretFile(path) {
  try {
    if (path && existsSync(path)) return readFile(path, 'utf8').then((s) => s.trim()).catch(() => '')
  } catch {
    // fall through
  }
  return Promise.resolve('')
}

const CONFIG = {
  host: env.JITRL_HOST || '127.0.0.1',
  port: Number(env.JITRL_PORT || 8090),
  mode: String(env.JITRL_MODE || 'policy').toLowerCase(), // policy | off
  upstreamBase: (env.QWEN4_BASE_URL || 'http://127.0.0.1:8080/v1').replace(/\/$/, ''),
  upstreamModel: env.QWEN4_MODEL || 'qwen4-35b-a3b-custom-qwen4-35b-a3b-compact',
  proxyModel: env.JITRL_MODEL || 'qwen4-jitrl',
  upstreamKey: env.QWEN4_API_KEY || env.STRATA_QWEN4_API_KEY || '',
  upstreamKeyFile: env.QWEN4_API_KEY_FILE || join(HOME, '.dsh', 'strata-qwen4-key.txt'),
  clientKey: env.JITRL_API_KEY || env.STRATA_QWEN4_API_KEY || '',
  memoryPath: env.JITRL_MEMORY_PATH || join(HOME, '.qwen4-jitrl', 'memory.json'),
  trajectoryPath: env.JITRL_TRAJECTORY_PATH || join(HOME, '.qwen4-jitrl', 'trajectories.json'),
  policyLogDir: env.JITRL_POLICY_LOG_DIR || join(HOME, '.qwen4-jitrl', 'policy-logs'),
  memoryTopK: Number(env.JITRL_MEMORY_TOPK || 16),
  memoryThreshold: Number(env.JITRL_MEMORY_THRESHOLD || 0),
  memoryBeta: Number(env.JITRL_MEMORY_BETA || 1),
  memoryGamma: Number(env.JITRL_MEMORY_GAMMA || 0.9),
  memoryLambda: Number(env.JITRL_MEMORY_LAMBDA || 0.65),
  memoryAlpha: Number(env.JITRL_MEMORY_ALPHA || 5),
  memoryMaxExtra: Number(env.JITRL_MEMORY_MAX_EXTRA || 3),
  memoryPriorPenalty: Number(env.JITRL_MEMORY_PRIOR_PENALTY || 0.2),
  memoryRepeatPenalty: Number(env.JITRL_MEMORY_REPEAT_PENALTY || 0.5),
  repetitionWindow: Math.max(1, Number(env.JITRL_REPETITION_WINDOW || 12)),
  // Penalty counts look at a much longer history than the "do not repeat"
  // warning block: a loop that alternates between a few actions is still a loop.
  repetitionHistoryWindow: Math.max(1, Number(env.JITRL_REPETITION_HISTORY_WINDOW || 400)),
  repetitionPenalty: Number(env.JITRL_REPETITION_PENALTY || 0.8),
  repetitionMaxPenalty: Number(env.JITRL_REPETITION_MAX_PENALTY || 4),
  // Policy head context: pass the harness conversation through in full (native
  // messages, system prompt and tools) up to the model's 1M window. DSH itself
  // compacts at 80% of contextWindow, so this budget is only a safety fallback.
  policyContextTokens: Math.max(8000, Number(env.JITRL_POLICY_CONTEXT_TOKENS || 800000)),
  // Total policy prompt budget. On this 8GB/SSD box a 100k-token prefill takes
  // minutes when the conversation cache cannot hold it (the cache held ~69k
  // tokens in practice), so the conversation window is sized so the whole
  // prompt stays cacheable. System prompt and tool definitions are always kept.
  policyPromptTokens: Math.max(16000, Number(env.JITRL_POLICY_PROMPT_TOKENS || 64000)),
  // Loop breaker: stop investigating and write the final answer after this many
  // tool calls without an assistant text, or after one action repeats this often.
  maxToolSteps: Math.max(1, Number(env.JITRL_MAX_TOOL_STEPS || 40)),
  loopRepeatLimit: Math.max(1, Number(env.JITRL_LOOP_REPEAT_LIMIT || 6)),
  policyCandidates: Math.max(2, Math.min(5, Number(env.JITRL_POLICY_CANDIDATES || 3))),
  policyAnalysis: env.JITRL_POLICY_ANALYSIS !== '0',
  maxTokens: Number(env.JITRL_POLICY_MAX_TOKENS || 1600),
  temperature: Number(env.JITRL_POLICY_TEMPERATURE || 0.7),
  timeoutMs: Number(env.JITRL_TIMEOUT_MS || 1800000),
  policyTimeoutMs: Number(env.JITRL_POLICY_TIMEOUT_MS || 1800000),
  autoEvaluate: String(env.JITRL_AUTO_EVALUATE || 'off').toLowerCase(), // off (default) | llm
  evaluatorMaxTokens: Number(env.JITRL_EVALUATOR_MAX_TOKENS || 400),
  evaluatorTimeoutMs: Number(env.JITRL_EVALUATOR_TIMEOUT_MS || 300000),
  evaluatorTemperature: Number(env.JITRL_EVALUATOR_TEMPERATURE || 0),
  evaluatorReasoningEffort: env.JITRL_EVALUATOR_REASONING_EFFORT || 'none',
  maxBodyBytes: Number(env.JITRL_MAX_BODY_BYTES || 64 * 1024 * 1024),
  autoWorkspaceDigest: env.JITRL_AUTO_WORKSPACE_DIGEST !== '0',
  workspaceDigestTtlMs: Math.max(0, Number(env.JITRL_WORKSPACE_DIGEST_TTL_MS || 5000)),
  maxTrajectorySteps: Math.max(20, Number(env.JITRL_MAX_TRAJECTORY_STEPS || 500)),
  memoryMaxEntries: Math.max(100, Number(env.JITRL_MEMORY_MAX_ENTRIES || 5000)),
  policyLogRetention: Math.max(20, Number(env.JITRL_POLICY_LOG_RETENTION || 1000)),
  debug: env.JITRL_DEBUG !== '0',
}

CONFIG.upstreamKey = CONFIG.upstreamKey || (await readSecretFile(CONFIG.upstreamKeyFile))
CONFIG.clientKey = CONFIG.clientKey || CONFIG.upstreamKey

const REWEIGHT_CONFIG = {
  memoryTopK: CONFIG.memoryTopK,
  memoryThreshold: CONFIG.memoryThreshold,
  memoryEmbeddingThreshold: 0.55,
  memoryBeta: CONFIG.memoryBeta,
  memoryGamma: CONFIG.memoryGamma,
  memoryLambda: CONFIG.memoryLambda,
  memoryAlpha: CONFIG.memoryAlpha,
  memoryMaxExtra: CONFIG.memoryMaxExtra,
  memoryRepeatPenalty: CONFIG.memoryRepeatPenalty,
}

// ---------- logging ----------
function log(...args) {
  if (CONFIG.debug) console.log(new Date().toISOString(), ...args)
}

// Atomic replace: write to a unique temp file, then rename over the target.
// A crash mid-write can never leave a half-written memory/trajectory file.
async function writeJson(path, value) {
  await mkdir(dirname(path), { recursive: true })
  const data = JSON.stringify(value, null, 2)
  const tmp = `${path}.${process.pid}.${randomUUID()}.tmp`
  await writeFile(tmp, data, 'utf8')
  try {
    await rename(tmp, path)
  } catch {
    // Windows can refuse a replace while another handle reads the file.
    try {
      await writeFile(path, data, 'utf8')
    } finally {
      await unlink(tmp).catch(() => {})
    }
  }
}

async function readJson(path, fallback) {
  try {
    return JSON.parse(await readFile(path, 'utf8'))
  } catch {
    return fallback
  }
}

// One in-process writer queue for memory.json / trajectories.json. Concurrent
// requests from different DSH sessions otherwise race on read-modify-write.
let stateQueue = Promise.resolve()
function withStateLock(fn) {
  const run = stateQueue.then(fn, fn)
  stateQueue = run.then(() => {}, () => {})
  return run
}

// ---------- upstream ----------
// node:http/https instead of fetch: undici's fetch aborts with a 300 s
// headers timeout, and a 1M-context prefill or a queued Strata request can
// legitimately take longer than that.
function upstream(body, timeoutMs, signal) {
  if (!CONFIG.upstreamKey) return Promise.reject(new Error('QWEN4_API_KEY / STRATA_QWEN4_API_KEY is empty'))
  return new Promise((resolve, reject) => {
    const url = new URL(`${CONFIG.upstreamBase}/chat/completions`)
    const payload = Buffer.from(JSON.stringify(body))
    const requestFn = url.protocol === 'https:' ? httpsRequest : httpRequest
    const req = requestFn(url, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'content-length': payload.length,
        authorization: `Bearer ${CONFIG.upstreamKey}`,
      },
    }, (res) => {
      const chunks = []
      res.on('data', (chunk) => chunks.push(chunk))
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf8')
        if (res.statusCode < 200 || res.statusCode >= 300) {
          reject(new Error(`upstream ${res.statusCode}: ${text.slice(0, 600)}`))
          return
        }
        try {
          resolve(JSON.parse(text))
        } catch (error) {
          reject(error)
        }
      })
      res.on('error', reject)
    })
    const timer = setTimeout(() => req.destroy(new Error('upstream timeout')), timeoutMs || CONFIG.timeoutMs)
    const onAbort = () => req.destroy(new Error('request aborted'))
    if (signal) {
      if (signal.aborted) onAbort()
      else signal.addEventListener('abort', onAbort, { once: true })
    }
    const cleanup = () => {
      clearTimeout(timer)
      if (signal) signal.removeEventListener('abort', onAbort)
    }
    req.on('close', cleanup)
    req.on('error', (error) => {
      cleanup()
      reject(error)
    })
    req.end(payload)
  })
}

// ---------- OpenAI <-> internal helpers ----------
function textOfContent(content) {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    const parts = []
    for (const part of content) {
      if (part?.type === 'text') parts.push(String(part.text ?? ''))
      else if (part?.type === 'image_url') parts.push('[image]')
      else if (part?.type === 'input_text') parts.push(String(part.text ?? ''))
      else parts.push(JSON.stringify(part))
    }
    return parts.join('\n')
  }
  return content == null ? '' : String(content)
}

function collectImageParts(messages) {
  const images = []
  for (const message of messages ?? []) {
    if (!Array.isArray(message?.content)) continue
    for (const part of message.content) {
      if (part?.type === 'image_url' || part?.type === 'input_image') images.push(part)
      else if (part?.type === 'image' && part?.source) images.push(part)
    }
  }
  return images
}

function normalizeTools(tools) {
  return (Array.isArray(tools) ? tools : []).map((tool) => {
    if (tool?.type === 'function' && tool.function) {
      return {
        name: String(tool.function.name ?? ''),
        description: String(tool.function.description ?? ''),
        parameters: tool.function.parameters ?? {},
      }
    }
    return {
      name: String(tool?.name ?? ''),
      description: String(tool?.description ?? ''),
      parameters: tool?.parameters ?? tool?.input_schema ?? {},
    }
  }).filter((t) => t.name)
}

function toInternalMessages(messages) {
  return (Array.isArray(messages) ? messages : []).map((message) => {
    const role = String(message?.role ?? 'user')
    if (role === 'tool') {
      return {
        role: 'tool',
        content: [{ type: 'tool-result', content: textOfContent(message.content) }],
      }
    }
    const blocks = []
    const content = textOfContent(message.content)
    if (content) blocks.push({ type: 'text', text: content })
    if (message.reasoning_content) blocks.push({ type: 'reasoning', text: String(message.reasoning_content) })
    for (const call of Array.isArray(message.tool_calls) ? message.tool_calls : []) {
      blocks.push({
        type: 'tool-call',
        name: String(call.function?.name ?? call.name ?? ''),
        arguments: String(call.function?.arguments ?? call.arguments ?? '{}'),
      })
    }
    return {
      role,
      ...(role === 'user' ? { source: { kind: 'user' } } : {}),
      content: blocks,
    }
  })
}

function messageChunk(message) {
  const role = message?.role ?? 'user'
  let text = textOfContent(message?.content)
  const calls = Array.isArray(message?.tool_calls) ? message.tool_calls : []
  for (const call of calls) {
    text += `\n[tool-call name=${call.function?.name ?? call.name} args=${call.function?.arguments ?? call.arguments ?? '{}'}]`
  }
  if (!text && role === 'assistant' && message?.reasoning_content) text = String(message.reasoning_content)
  if (!text || !text.trim()) return ''
  return `[${role}]\n${truncate(text, role === 'user' ? 6000 : 5000)}`
}

// Compact text view used by the evaluator and logs only. The policy call itself
// gets the native conversation messages (see selectConversationMessages).
function serializeConversationChunks(messages, limit = 30000) {
  const all = (messages ?? []).filter((m) => m && m.role !== 'system')
  const picked = []
  const pickedIdx = new Set()
  let used = 0
  for (let i = all.length - 1; i >= 0; i--) {
    const chunk = messageChunk(all[i])
    if (!chunk) continue
    if (used + chunk.length > limit) break
    picked.unshift({ i, chunk })
    pickedIdx.add(i)
    used += chunk.length + 2
  }
  const firstUser = all.findIndex((m) => m.role === 'user')
  if (firstUser >= 0 && !pickedIdx.has(firstUser)) {
    const chunk = messageChunk(all[firstUser])
    if (chunk) {
      picked.unshift({ i: firstUser, chunk })
      pickedIdx.add(firstUser)
      used += chunk.length + 2
    }
  }
  const omitted = all.length - picked.length
  const chunks = picked.map((x) => x.chunk)
  if (omitted > 0) chunks.unshift(`[earlier conversation omitted: ${omitted} message(s) — showing the original user request and the most recent state]`)
  return chunks
}

// Rough token estimate: CJK characters count as ~1 token, everything else as
// ~4 characters per token. Good enough to stay under the 1M window.
const CJK_RE = /[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef\u3000-\u303f]/g
function estimateTokens(text) {
  const s = String(text ?? '')
  const cjk = (s.match(CJK_RE) || []).length
  return cjk + Math.ceil((s.length - cjk) / 4)
}

function estimateMessageTokens(message) {
  let text = textOfContent(message?.content)
  for (const call of Array.isArray(message?.tool_calls) ? message.tool_calls : []) {
    text += ` ${call.function?.name ?? call.name ?? ''} ${call.function?.arguments ?? call.arguments ?? ''}`
  }
  return estimateTokens(text) + 8
}

// Native messages for the policy call. DSH already compacts its own surface at
// 80% of the 1M window, so normally everything fits. Only when the estimated
// total exceeds the budget do we keep the newest messages plus the first user
// request, and drop the oldest middle messages.
function selectConversationMessages(messages, budgetTokens = CONFIG.policyContextTokens) {
  const convo = (messages ?? []).filter((m) => m && m.role !== 'system')
  const sizes = convo.map(estimateMessageTokens)
  const total = sizes.reduce((a, b) => a + b, 0)
  if (total <= budgetTokens) return { messages: convo, omitted: 0, estimatedTokens: total }
  const picked = new Set()
  let used = 0
  const firstUser = convo.findIndex((m) => m.role === 'user')
  if (firstUser >= 0) {
    picked.add(firstUser)
    used += sizes[firstUser]
  }
  for (let i = convo.length - 1; i >= 0; i--) {
    if (picked.has(i)) continue
    if (used + sizes[i] > budgetTokens) break
    picked.add(i)
    used += sizes[i]
  }
  const chosen = convo.filter((_, i) => picked.has(i))
  return { messages: chosen, omitted: convo.length - chosen.length, estimatedTokens: used }
}

function serializeConversation(messages) {
  return serializeConversationChunks(messages).join('\n\n')
}

function serializeTools(tools) {
  return (tools ?? []).slice(0, 80).map((t) => {
    const params = JSON.stringify(t.parameters ?? {})
    return `- ${t.name}: ${truncate(t.description ?? '', 6000)}\n  parameters: ${truncate(params, 6000)}`
  }).join('\n')
}

function truncate(value, max) {
  const s = typeof value === 'string' ? value : String(value ?? '')
  return s.length <= max ? s : s.slice(0, max) + '...[truncated]'
}

const REASONING_FIELDS = ['reasoning_content', 'reasoning', 'reasoning_text']

function extractReasoning(message) {
  for (const field of REASONING_FIELDS) {
    const value = message?.[field]
    if (typeof value === 'string' && value.trim()) return value
  }
  return ''
}

// DSH sends reasoning_effort from the provider's reasoningEfforts map. Qwen4
// accepts off/low/high/xhigh; map the other DSH levels onto the nearest one.
function resolveReasoningEffort(body) {
  const raw = body?.reasoning_effort ?? body?.reasoning?.effort ?? env.JITRL_POLICY_REASONING_EFFORT ?? 'none'
  const v = String(raw ?? '').trim().toLowerCase()
  if (v === 'xhigh' || v === 'high' || v === 'low' || v === 'off' || v === 'none') return v
  if (v === 'minimal') return 'low'
  if (v === 'medium') return 'high'
  if (v === 'max') return 'xhigh'
  return 'none'
}

function repairInnerJsonQuotes(input) {
  let out = ''
  let inString = false
  let escaped = false
  for (let i = 0; i < input.length; i++) {
    const ch = input[i]
    if (!inString) {
      out += ch
      if (ch === '"') inString = true
      continue
    }
    if (escaped) {
      out += ch
      escaped = false
      continue
    }
    if (ch === '\n') { out += '\\n'; continue }
    if (ch === '\r') { out += '\\r'; continue }
    if (ch === '\t') { out += '\\t'; continue }
    if (ch === '\\') {
      out += ch
      escaped = true
      continue
    }
    if (ch === '"') {
      // A real closing quote is followed by a JSON delimiter. A quote that
      // Qwen forgot to escape inside a long Chinese answer is followed by text.
      let j = i + 1
      while (j < input.length && /\s/.test(input[j])) j++
      const next = input[j]
      if (next === ',' || next === '}' || next === ']' || next === ':') {
        inString = false
        out += ch
      } else {
        out += '\\"'
      }
      continue
    }
    out += ch
  }
  return out
}

function parseJson(text) {
  let s = String(text ?? '').trim()
  if (s.startsWith('```')) s = s.replace(/^```(?:json)?\s*\n?/, '').replace(/\n?```\s*$/, '')
  const start = s.indexOf('{')
  const end = s.lastIndexOf('}')
  const candidate = start >= 0 && end > start ? s.slice(start, end + 1) : s
  try {
    return JSON.parse(s)
  } catch { }
  try {
    return JSON.parse(candidate)
  } catch { }
  try {
    return JSON.parse(repairInnerJsonQuotes(candidate))
  } catch { }
  throw new Error('policy response was not JSON')
}

function validCandidates(parsed, tools) {
  const names = new Set(tools.map((t) => t.name))
  return (Array.isArray(parsed?.candidates) ? parsed.candidates : []).map((candidate, index) => {
    const kind = candidate?.kind
    const confidence = Math.max(0, Math.min(100, Number(candidate?.confidence ?? 0)))
    const base = { ...candidate, index: index + 1, kind, confidence }
    if (kind === 'tool') {
      let args = candidate?.args
      if (typeof args === 'string') {
        try { args = JSON.parse(args) } catch { args = {} }
      }
      if (!args || typeof args !== 'object' || Array.isArray(args)) args = {}
      const tool = typeof candidate?.tool === 'string' ? candidate.tool : ''
      return { ...base, tool, args, z: Math.log(Math.max(confidence, 1) / 100), valid: names.has(tool) }
    }
    if (kind === 'text') {
      const text = typeof candidate?.text === 'string' ? candidate.text : ''
      return { ...base, text, z: Math.log(Math.max(confidence, 1) / 100), valid: text.length > 0 }
    }
    return { ...base, valid: false, z: 0 }
  })
}

function chooseCandidate(candidates) {
  return candidates.slice().sort((a, b) => {
    if (a.z_updated !== b.z_updated) return b.z_updated - a.z_updated
    // On an exact tie, prefer a fresh policy candidate over a retrieved one.
    const am = a.source === 'memory' ? 1 : 0
    const bm = b.source === 'memory' ? 1 : 0
    if (am !== bm) return am - bm
    if ((b.confidence ?? 0) !== (a.confidence ?? 0)) return (b.confidence ?? 0) - (a.confidence ?? 0)
    return (a.index ?? 0) - (b.index ?? 0)
  })[0]
}

function parseToolArguments(value) {
  if (value && typeof value === 'object' && !Array.isArray(value)) return value
  try {
    const parsed = JSON.parse(String(value ?? '{}'))
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {}
  } catch {
    return {}
  }
}

function actionOfInternalBlock(block) {
  if (block?.type === 'tool-call') {
    const tool = String(block.name ?? '')
    if (!tool) return null
    return { kind: 'tool', tool, args: parseToolArguments(block.arguments) }
  }
  if (block?.type === 'text' && typeof block.text === 'string' && block.text.trim()) {
    return { kind: 'text', text: block.text.trim() }
  }
  return null
}

function recentAssistantActions(internal, windowSize) {
  const actions = []
  for (const message of internal ?? []) {
    if (message?.role !== 'assistant') continue
    for (const block of message?.content ?? []) {
      const action = actionOfInternalBlock(block)
      if (action) actions.push(action)
    }
  }
  const recent = actions.slice(-Math.max(1, windowSize))
  const counts = new Map()
  const byKey = new Map()
  for (const action of recent) {
    const key = actionKey(action)
    counts.set(key, (counts.get(key) ?? 0) + 1)
    if (!byKey.has(key)) byKey.set(key, action)
  }
  return { counts, byKey, recent }
}

// Tool calls made after the most recent assistant text. A final answer (or
// any text block) resets the streak, so multi-turn conversations start fresh.
function trailingToolActions(internal) {
  const actions = []
  for (let i = (internal?.length ?? 0) - 1; i >= 0; i--) {
    const message = internal[i]
    if (message?.role !== 'assistant') continue
    const blocks = message.content ?? []
    for (let j = blocks.length - 1; j >= 0; j--) {
      const block = blocks[j]
      if (block?.type === 'tool-call') {
        const tool = String(block.name ?? '')
        if (tool) actions.push({ kind: 'tool', tool, args: parseToolArguments(block.arguments) })
      } else if (block?.type === 'text' && typeof block.text === 'string' && block.text.trim()) {
        return actions
      }
    }
  }
  return actions
}

function trailingToolCalls(internal) {
  return trailingToolActions(internal).length
}

function describeRepeatedAction(key, action, count) {
  const snippet = (value, max = 160) => String(value ?? '').replace(/\s+/g, ' ').trim().slice(0, max)
  if (action?.kind === 'tool') {
    return `- repeated ${count}x: tool ${action.tool} args=${snippet(JSON.stringify(action.args ?? {}), 260)}`
  }
  return `- repeated ${count}x: text "${snippet(action?.text, 220)}"`
}

// ---------- memory/trajectories ----------
let trajectories = await readJson(CONFIG.trajectoryPath, { version: 1, sessions: {} })
if (!trajectories.sessions || typeof trajectories.sessions !== 'object') trajectories = { version: 1, sessions: {} }

// Parsed memory is cached and keyed by taskKey on read. The file is re-read
// only when its mtime changes (external edit or our own append), so the hot
// path does not parse the whole memory.json on every request.
let memoryCache = { entries: null, mtimeMs: -1 }
async function loadMemoryEntries(key) {
  let mtimeMs = 0
  try {
    mtimeMs = (await stat(CONFIG.memoryPath)).mtimeMs
  } catch {
    mtimeMs = 0
  }
  if (!Array.isArray(memoryCache.entries) || mtimeMs !== memoryCache.mtimeMs) {
    const memory = await readJson(CONFIG.memoryPath, { entries: [] })
    memoryCache = { entries: Array.isArray(memory.entries) ? memory.entries : [], mtimeMs }
  }
  return memoryCache.entries.filter((e) => e?.taskKey === key && e?.action && typeof e?.G === 'number' && Number.isFinite(e.G))
}

async function persistTrajectories() {
  await withStateLock(() => writeJson(CONFIG.trajectoryPath, trajectories))
}

async function appendMemoryEntriesUnlocked(entries) {
  const memory = await readJson(CONFIG.memoryPath, { version: 1, entries: [] })
  memory.version = 1
  memory.entries = Array.isArray(memory.entries) ? memory.entries : []
  memory.entries.push(...entries)
  if (memory.entries.length > CONFIG.memoryMaxEntries) {
    memory.entries = memory.entries.slice(memory.entries.length - CONFIG.memoryMaxEntries)
  }
  await writeJson(CONFIG.memoryPath, memory)
  memoryCache.entries = null
  return memory.entries.length
}

async function appendMemory(entries) {
  return withStateLock(() => appendMemoryEntriesUnlocked(entries))
}

// Append the reward-labelled steps and, only when the session did not gain new
// steps while the judge was running, drop its pending trajectory. Memory and
// trajectory are committed together under the state lock.
async function commitTrajectoryReward(sessionId, entries, evaluatedStepCount) {
  return withStateLock(async () => {
    const count = await appendMemoryEntriesUnlocked(entries)
    const session = trajectories.sessions[sessionId]
    if (session && Array.isArray(session.steps) && session.steps.length === evaluatedStepCount) {
      delete trajectories.sessions[sessionId]
    }
    await writeJson(CONFIG.trajectoryPath, trajectories)
    return count
  })
}

function entryHasWorkspace(entry) {
  const m = /(?:^|; )ws=([^;]+)/.exec(entry?.stateText ?? '')
  return Boolean(m && m[1] && m[1] !== 'none')
}

const workspaceDigestCache = new Map()
async function cachedWorkspaceDigest(internal) {
  const root = cwdFromMessages(internal)
  const now = Date.now()
  const hit = workspaceDigestCache.get(root)
  if (hit && now - hit.at < CONFIG.workspaceDigestTtlMs) return hit.hash
  const hash = await workspaceDigest(internal)
  workspaceDigestCache.set(root, { hash, at: now })
  return hash
}

function latestTrajectory(taskKeyValue, sessionId) {
  if (sessionId && trajectories.sessions[sessionId]) return { sessionId, ...trajectories.sessions[sessionId] }
  if (taskKeyValue) {
    const matches = Object.entries(trajectories.sessions)
      .filter(([, s]) => s && s.taskKey === taskKeyValue && Array.isArray(s.steps) && s.steps.length)
      .sort((a, b) => (b[1].updatedAt ?? 0) - (a[1].updatedAt ?? 0))
    if (matches.length) return { sessionId: matches[0][0], ...matches[0][1] }
  }
  return null
}

// ---------- policy ----------
const POLICY_EXAMPLE = {
  candidates: [
    { kind: 'tool', tool: '...', args: {}, confidence: 90 },
    { kind: 'text', text: '...', confidence: 20 },
    ...(CONFIG.policyCandidates > 2 ? [{ kind: 'tool', tool: '...', args: {}, confidence: 30 }] : []),
  ],
  best_action: 1,
  ...(CONFIG.policyAnalysis ? { analysis: 'one short sentence' } : {}),
}
const POLICY_SYSTEM = `You are the decision policy head of an autonomous coding agent.
You do not talk to the user directly. You inspect the current conversation and available tools, then propose exactly ${CONFIG.policyCandidates} candidate next actions.
Each candidate is either a tool call (kind="tool", tool=<exact tool name>, args=<JSON object matching that tool's parameters>) or a final answer (kind="text", text=<answer>).
Use a tool when more action is needed. Use text when the task is complete or no tool is needed.
Confidence is an integer 0-100. Be truthful and discriminate between candidates.
Do not invent tool names. Return compact JSON only, with this shape:
${JSON.stringify(POLICY_EXAMPLE)}
${CONFIG.policyAnalysis ? 'Keep analysis to one short sentence; do not add per-candidate reasoning fields.' : 'Do not include analysis or reasoning fields.'}
Do not put markdown fences around the JSON.`

const FINALIZE_SYSTEM = `You are the final-answer writer for an autonomous coding agent. The agent has spent too many tool calls without answering the user. Using only facts already established in the conversation, write the final response to the user now. Do not call tools and do not propose more investigation. Be concise and truthful: list what was verified and what could not be verified.`

// Policy logs are diagnostic artifacts; cap the directory so a long-running
// session cannot fill the disk. Pruning runs off the request path.
let policyLogWrites = 0
let policyLogPruneScheduled = false
function schedulePolicyLogPrune() {
  if (policyLogPruneScheduled) return
  policyLogPruneScheduled = true
  const timer = setTimeout(async () => {
    policyLogPruneScheduled = false
    policyLogWrites += 1
    if (policyLogWrites % 20 !== 0) return
    try {
      const names = (await readdir(CONFIG.policyLogDir)).filter((n) => n.endsWith('.json'))
      if (names.length <= CONFIG.policyLogRetention) return
      const stats = []
      for (const name of names) {
        try {
          stats.push({ name, mtime: (await stat(join(CONFIG.policyLogDir, name))).mtimeMs })
        } catch { /* file vanished */ }
      }
      stats.sort((a, b) => a.mtime - b.mtime)
      const remove = stats.length - CONFIG.policyLogRetention
      for (let i = 0; i < remove; i++) {
        await unlink(join(CONFIG.policyLogDir, stats[i].name)).catch(() => {})
      }
    } catch (error) {
      log('policy log prune failed:', String(error))
    }
  }, 500)
  timer.unref?.()
}

// Loop breaker: stop the tool loop and force a real final answer instead of
// another tool call (or another "I will search ..." narration).
async function synthesizeFinalAnswer(harnessSystem, conversationMessages, info, signal) {
  const reasoningEffort = info.effort && info.effort !== 'none'
    ? info.effort
    : (env.JITRL_FINALIZE_REASONING_EFFORT || 'none')
  const finalSystem = `${harnessSystem ? `${harnessSystem}\n\n---\n\n` : ''}${FINALIZE_SYSTEM}`
  const request = {
    model: CONFIG.upstreamModel,
    messages: [
      { role: 'system', content: finalSystem },
      ...conversationMessages,
      {
        role: 'user',
        content: `PROGRESS: ${info.toolStreak} consecutive tool calls without an assistant text (limit ${info.limit}); most repeated single action ${info.maxRepeat}x.\n\nWrite the final answer to the user now.`,
      },
    ],
    temperature: 0.2,
    max_tokens: Number(env.JITRL_FINALIZE_MAX_TOKENS || 4096),
    reasoning_effort: reasoningEffort,
    stream: false,
  }
  const data = await upstream(request, CONFIG.policyTimeoutMs, signal)
  const message = data?.choices?.[0]?.message ?? {}
  const text = String(message.content ?? '').trim()
  if (!text) throw new Error('loop breaker produced an empty final answer')
  return { text, reasoning: extractReasoning(message) }
}

async function preparePolicy(body, signal) {
  const tools = normalizeTools(body.tools)
  const messages = Array.isArray(body.messages) ? body.messages : []
  const requestedEffort = resolveReasoningEffort(body)
  const internal = toInternalMessages(messages)
  const recent = recentAssistantActions(internal, CONFIG.repetitionWindow)
  const history = recentAssistantActions(internal, CONFIG.repetitionHistoryWindow)
  const trailing = trailingToolActions(internal)
  const toolStreak = trailing.length
  let maxRepeat = 0
  const trailingCounts = new Map()
  for (const action of trailing) {
    const k = actionKey(action)
    const count = (trailingCounts.get(k) ?? 0) + 1
    trailingCounts.set(k, count)
    if (count > maxRepeat) maxRepeat = count
  }
  const loopDetected = toolStreak >= CONFIG.maxToolSteps || maxRepeat >= CONFIG.loopRepeatLimit
  const repeated = [...recent.counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8)
    .map(([key, count]) => describeRepeatedAction(key, recent.byKey.get(key), count))
  const guardText = repeated.length
    ? `RECENT ACTIONS (do not emit any of these exact actions again; change approach, inspect the current state, or answer the user):\n${repeated.join('\n')}`
    : ''
  const progressText = `PROGRESS: ${toolStreak} consecutive tool call(s) since the last assistant text (limit ${CONFIG.maxToolSteps}); most repeated single action ${maxRepeat}x (limit ${CONFIG.loopRepeatLimit}).${loopDetected ? '\nLOOP BREAKER: stop investigating. Write the final answer from what has already been gathered; state clearly what could not be verified.' : ''}`
  const harnessSystem = messages
    .filter((m) => m?.role === 'system')
    .map((m) => textOfContent(m?.content))
    .filter((t) => t.trim())
    .join('\n\n')
  const toolText = serializeTools(tools)
  const imageParts = collectImageParts(messages)
  const policySystem = `${harnessSystem ? `${harnessSystem}\n\n---\n\n` : ''}${POLICY_SYSTEM}`
  const instructionHead = [
    `AVAILABLE TOOLS\n${toolText}`,
    guardText,
    progressText,
  ].filter(Boolean).join('\n\n')
  const fixedTokens = estimateTokens(policySystem) + estimateTokens(instructionHead) + 512
  const conversationBudget = Math.max(4000, Math.min(
    CONFIG.policyContextTokens,
    CONFIG.policyPromptTokens - fixedTokens,
  ))
  const selection = selectConversationMessages(messages, conversationBudget)
  const instruction = [
    instructionHead,
    `CONTEXT: ${selection.messages.length} conversation message(s) attached, ${selection.omitted} older message(s) omitted (policy window ${conversationBudget} estimated tokens, prompt budget ${CONFIG.policyPromptTokens}).`,
    `Decide the next action for the conversation above. Existing tool results and the user's request are authoritative. If the task is complete, include a text candidate. Return exactly ${CONFIG.policyCandidates} candidates and best_action as compact JSON only.`,
  ].filter(Boolean).join('\n\n')
  // Log a small summary instead of the (potentially ~1M token) full prompt.
  const prompt = `[system ${policySystem.length} chars; conversation ${selection.messages.length} messages, ${selection.omitted} omitted, ~${selection.estimatedTokens} estimated tokens]\n\n${truncate(instruction, 6000)}`
  const policyMessages = [
    { role: 'system', content: policySystem },
    ...selection.messages,
    { role: 'user', content: instruction },
  ]
  const request = {
    model: CONFIG.upstreamModel,
    messages: policyMessages,
    temperature: CONFIG.temperature,
    // Reasoning tokens count toward max_tokens; leave room for the JSON answer.
    max_tokens: requestedEffort !== 'none' && requestedEffort !== 'off'
      ? Math.max(CONFIG.maxTokens, Number(env.JITRL_POLICY_REASONING_MAX_TOKENS || 8192))
      : CONFIG.maxTokens,
    reasoning_effort: requestedEffort,
    stream: false,
  }
  const data = await upstream(request, CONFIG.policyTimeoutMs, signal)
  const policyReasoning = extractReasoning(data?.choices?.[0]?.message)
  const raw = String(data?.choices?.[0]?.message?.content ?? '')
  let parsed
  try {
    parsed = parseJson(raw)
  } catch (error) {
    await writeJson(join(CONFIG.policyLogDir, `failed-${Date.now()}-${randomUUID()}.json`), {
      at: new Date().toISOString(), taskKey: taskKey(toInternalMessages(messages)), prompt, raw,
      usage: data?.usage ?? null, error: String(error),
    })
    throw error
  }
  const candidates = validCandidates(parsed, tools)
  const valid = candidates.filter((c) => c.valid)
  if (valid.length === 0) {
    await writeJson(join(CONFIG.policyLogDir, `invalid-${Date.now()}-${randomUUID()}.json`), {
      at: new Date().toISOString(), prompt, raw, parsed, usage: data?.usage ?? null,
    })
    throw new Error('policy head produced no valid candidate')
  }

  const key = String(body.task_key || body.taskKey || taskKey(internal))
  const step = messages.filter((m) => m?.role === 'assistant').length + 1
  const entries = await loadMemoryEntries(key)
  let ws = String(body.workspace_digest || env.JITRL_WORKSPACE_DIGEST || 'none')
  // The digest only matters when this task already has workspace-scoped memory
  // entries; computing it otherwise is pure file-hashing overhead on every call.
  if (ws === 'none' && CONFIG.autoWorkspaceDigest && entries.some(entryHasWorkspace)) {
    const hasCwd = messages.some((m) => /Current working directory:\s*"/.test(textOfContent(m?.content)))
    if (hasCwd) {
      try {
        ws = await cachedWorkspaceDigest(internal)
      } catch {
        ws = 'none'
      }
    }
  }
  const state = stateText(key, step, internal, ws)
  const weighted = await reweight(valid, entries, {
    ...REWEIGHT_CONFIG,
    memoryGamma: CONFIG.memoryGamma,
    memoryPriorPenalty: CONFIG.memoryPriorPenalty,
    repetitionPenalty: CONFIG.repetitionPenalty,
    repetitionMaxPenalty: CONFIG.repetitionMaxPenalty,
    repetitionCounts: history.counts,
  }, state, key, null)
  const chosen = chooseCandidate(weighted.candidates)
  let finalChosen = chosen
  let answerReasoning = policyReasoning
  let loopInfo = null
  if (loopDetected) {
    loopInfo = {
      reason: toolStreak >= CONFIG.maxToolSteps ? 'tool-budget' : 'repeat-limit',
      toolStreak, maxRepeat, limit: CONFIG.maxToolSteps, repeatLimit: CONFIG.loopRepeatLimit, forced: false,
    }
    // Always write a real final answer once the breaker trips: when the tool
    // candidates are repeats, the only non-repeated candidate left may be an
    // intermediate narration, which must not end the turn as the answer.
    try {
      const final = await synthesizeFinalAnswer(harnessSystem, selection.messages, {
        toolStreak, maxRepeat, limit: CONFIG.maxToolSteps, effort: requestedEffort,
      }, signal)
      if (final?.text) {
        finalChosen = {
          kind: 'text', text: final.text, source: 'loop-breaker', index: 0, confidence: 100,
          z: 0, z_updated: 0, repetitionPenalty: 0, repeatedInConversation: 0,
        }
        if (final.reasoning) answerReasoning = final.reasoning
        loopInfo.forced = true
      }
    } catch (error) {
      loopInfo.error = String(error)
      log('loop breaker finalize failed:', String(error))
    }
  }
  const repetition = {
    window: CONFIG.repetitionWindow,
    historyWindow: CONFIG.repetitionHistoryWindow,
    recentKeys: [...recent.counts.entries()].map(([keyValue, count]) => ({ key: keyValue, count })),
    // A repeated candidate is kept and reweighted; this records how many
    // memory candidates carried a repetition penalty, not how many were dropped.
    penalizedMemoryRepeats: weighted.candidates.filter((c) => c.source === 'memory' && (c.repeatedInConversation ?? 0) > 0).length,
    memoryTextCandidates: weighted.candidates.filter((c) => c.source === 'memory' && c.kind === 'text').length,
    chosenPenalty: chosen.repetitionPenalty ?? 0,
    warningCount: repeated.length,
    toolStreak,
    maxRepeat,
    loopDetected,
    loopBreaker: loopInfo,
  }
  const sessionId = String(body.session_id || body.user || key)
  const action = finalChosen.kind === 'tool'
    ? { kind: 'tool', tool: finalChosen.tool, args: finalChosen.args ?? {} }
    : { kind: 'text', text: finalChosen.text ?? '' }

  const session = trajectories.sessions[sessionId] ?? { taskKey: key, steps: [] }
  session.taskKey = key
  session.steps.push({ step, stateText: state, action, createdAt: Date.now() })
  if (session.steps.length > CONFIG.maxTrajectorySteps) {
    session.steps.splice(0, session.steps.length - CONFIG.maxTrajectorySteps)
  }
  session.updatedAt = Date.now()
  trajectories.sessions[sessionId] = session
  try {
    await persistTrajectories()
  } catch (error) {
    log('trajectory persist failed:', String(error))
  }

  try {
    await writeJson(join(CONFIG.policyLogDir, `policy-${Date.now()}-${randomUUID()}.json`), {
      at: new Date().toISOString(), prompt, raw, parsed, candidates: weighted.candidates,
      chosen: finalChosen, policyChosen: chosen, loopBreaker: loopInfo,
      memory: weighted.summary, repetition, step, taskKey: key, stateText: state,
      usage: data?.usage ?? null, sessionId, tools: tools.map((t) => t.name),
      reasoningChars: answerReasoning.length,
      context: {
        harnessSystemChars: harnessSystem.length,
        messages: selection.messages.length,
        omitted: selection.omitted,
        estimatedTokens: selection.estimatedTokens,
        conversationBudgetTokens: conversationBudget,
        promptBudgetTokens: CONFIG.policyPromptTokens,
        estimatedPromptTokens: fixedTokens + selection.estimatedTokens,
        toolTextChars: toolText.length,
      },
    })
    schedulePolicyLogPrune()
  } catch (error) {
    log('policy log write failed:', String(error))
  }

  // The evaluator view is only needed for a final text answer; building it on
  // every tool step is wasted work on large conversations.
  const conversation = (CONFIG.autoEvaluate === 'llm' && finalChosen.kind === 'text')
    ? serializeConversationChunks(messages, 30000).join('\n\n')
    : ''

  return {
    data,
    chosen: finalChosen,
    usage: data?.usage ?? null,
    conversation,
    images: imageParts,
    reasoning: answerReasoning,
    meta: { taskKey: key, step, stateText: state, sessionId, memory: weighted.summary, repetition, loopBreaker: loopInfo },
  }
}

const EVALUATOR_SYSTEM = `You are an impartial evaluator of an autonomous agent. Decide whether the agent solved the user task described in the conversation. Tool calls succeeding is not enough: the final state and final answer must satisfy the user request. Return JSON only, with this shape:
{"success":true,"score":1,"reason":"short explanation"}
score is a number in [0,1]. Do not put markdown fences around the JSON.`

async function autoEvaluateMemory(prepared) {
  if (CONFIG.autoEvaluate !== 'llm') return null
  if (prepared.chosen.kind !== 'text') return null
  const sessionId = prepared.meta.sessionId
  const session = trajectories.sessions[sessionId]
  if (!session || !Array.isArray(session.steps) || session.steps.length === 0) return null
  // Snapshot: the session may gain steps while the judge is running, and we
  // only reward the steps that produced this final answer.
  const sessionTaskKey = session.taskKey
  const evaluatedSteps = session.steps.slice()
  const finalText = String(prepared.chosen.text ?? '')
  const evaluatorPrompt = `CONVERSATION\n${prepared.conversation}\n\nFINAL ANSWER\n${truncate(finalText, 4000)}\n\nDid the agent solve the task? Return JSON only with success, score in [0,1], and a short reason.`
  const evaluatorImages = Array.isArray(prepared.images) ? prepared.images : []
  const request = {
    model: CONFIG.upstreamModel,
    messages: [
      { role: 'system', content: EVALUATOR_SYSTEM },
      { role: 'user', content: evaluatorPrompt },
      ...(evaluatorImages.length ? [{
        role: 'user',
        content: [
          { type: 'text', text: `Images attached to the conversation (${evaluatorImages.length}):` },
          ...evaluatorImages,
        ],
      }] : []),
    ],
    temperature: CONFIG.evaluatorTemperature,
    max_tokens: CONFIG.evaluatorMaxTokens,
    reasoning_effort: CONFIG.evaluatorReasoningEffort,
    stream: false,
  }

  let data
  let parsed
  try {
    data = await upstream(request, CONFIG.evaluatorTimeoutMs)
    parsed = parseJson(String(data?.choices?.[0]?.message?.content ?? ''))
  } catch (error) {
    log('auto evaluator failed:', String(error))
    await writeJson(join(CONFIG.policyLogDir, `evaluator-failed-${Date.now()}-${randomUUID()}.json`), {
      at: new Date().toISOString(), taskKey: prepared.meta.taskKey, sessionId,
      finalText, prompt: evaluatorPrompt, error: String(error),
    })
    return null
  }

  let success = parsed?.success
  if (typeof success === 'string') success = success.trim().toLowerCase() === 'true'
  const rawScore = Number(parsed?.score)
  if (typeof success !== 'boolean') success = Number.isFinite(rawScore) && rawScore >= 0.5
  const score = Number.isFinite(rawScore) ? Math.max(0, Math.min(1, rawScore)) : (success ? 1 : 0)
  const reason = String(parsed?.reason ?? '').slice(0, 2000)
  const reward = success ? 1 : -1
  const steps = evaluatedSteps
  const n = steps.length
  const entries = steps.map((s, i) => ({
    taskKey: sessionTaskKey,
    stateText: s.stateText,
    action: s.action,
    G: reward * (CONFIG.memoryGamma ** (n - 1 - i)),
    sessionId,
    step: s.step,
    evaluator: { type: 'llm-judge', model: CONFIG.upstreamModel, success, score, reason },
  }))
  const count = await commitTrajectoryReward(sessionId, entries, steps.length)
  await writeJson(join(CONFIG.policyLogDir, `evaluator-${Date.now()}-${randomUUID()}.json`), {
    at: new Date().toISOString(), taskKey: sessionTaskKey, sessionId, finalText,
    prompt: evaluatorPrompt, raw: data?.choices?.[0]?.message?.content ?? null, parsed,
    success, score, reason, entries: entries.length, totalMemoryEntries: count,
    usage: data?.usage ?? null,
  })
  log(`auto evaluator: session=${sessionId} success=${success} score=${score} entries=${entries.length}`)
  return { success, score, reason, entries: entries.length }
}

// ---------- response builders ----------
function buildMessage(chosen) {
  if (chosen.kind === 'tool') {
    return {
      role: 'assistant',
      content: null,
      tool_calls: [{
        id: `call_jitrl_${randomUUID()}`,
        type: 'function',
        function: { name: chosen.tool, arguments: JSON.stringify(chosen.args ?? {}) },
      }],
    }
  }
  return { role: 'assistant', content: chosen.text ?? '' }
}

function openAiUsage(usage) {
  if (!usage) return undefined
  return {
    prompt_tokens: Number(usage.prompt_tokens ?? 0),
    completion_tokens: Number(usage.completion_tokens ?? 0),
    total_tokens: Number(usage.total_tokens ?? 0),
  }
}

function writeJsonResponse(res, status, value) {
  const data = JSON.stringify(value)
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(data),
    'connection': 'close',
  })
  res.end(data)
}

function startSse(res) {
  if (res.headersSent) return
  res.writeHead(200, {
    'content-type': 'text/event-stream; charset=utf-8',
    'cache-control': 'no-cache, no-transform',
    'connection': 'keep-alive',
    'x-accel-buffering': 'no',
  })
  res.flushHeaders?.()
}

function writeSseResponse(res, response, requestedModel) {
  startSse(res)
  const base = {
    id: response.id,
    object: 'chat.completion.chunk',
    created: response.created,
    model: requestedModel,
  }
  const send = (payload) => {
    if (res.writableEnded || res.destroyed) return
    res.write(`data: ${JSON.stringify(payload)}\n\n`)
  }
  const choice = response.choices?.[0] ?? {}
  const message = choice.message ?? {}
  send({ ...base, choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }] })
  if (typeof message.reasoning_content === 'string' && message.reasoning_content.length) {
    send({ ...base, choices: [{ index: 0, delta: { reasoning_content: message.reasoning_content }, finish_reason: null }] })
  }
  if (Array.isArray(message.tool_calls) && message.tool_calls.length) {
    for (let i = 0; i < message.tool_calls.length; i++) {
      const call = message.tool_calls[i]
      send({
        ...base,
        choices: [{
          index: 0,
          delta: {
            tool_calls: [{
              index: i,
              id: call.id,
              type: 'function',
              function: { name: call.function?.name ?? '', arguments: call.function?.arguments ?? '{}' },
            }],
          },
          finish_reason: null,
        }],
      })
    }
    send({ ...base, choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] })
  } else {
    const content = message.content ?? ''
    if (content) send({ ...base, choices: [{ index: 0, delta: { content }, finish_reason: null }] })
    send({ ...base, choices: [{ index: 0, delta: {}, finish_reason: choice.finish_reason ?? 'stop' }] })
  }
  if (response.usage) send({ ...base, choices: [], usage: response.usage })
  if (!res.writableEnded && !res.destroyed) {
    res.write('data: [DONE]\n\n')
    res.end()
  }
}

async function forwardUpstreamSse(res, body, signal) {
  if (!CONFIG.upstreamKey) throw new Error('QWEN4_API_KEY / STRATA_QWEN4_API_KEY is empty')
  startSse(res)
  const keepalive = setInterval(() => {
    if (!res.writableEnded && !res.destroyed) res.write(': keepalive\n\n')
  }, 3000)
  keepalive.unref?.()
  try {
    const upstreamBody = { ...body, model: CONFIG.upstreamModel, stream: true }
    delete upstreamBody.stream_options
    await new Promise((resolve, reject) => {
      const url = new URL(`${CONFIG.upstreamBase}/chat/completions`)
      const payload = Buffer.from(JSON.stringify(upstreamBody))
      const requestFn = url.protocol === 'https:' ? httpsRequest : httpRequest
      const req = requestFn(url, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          'content-length': payload.length,
          authorization: `Bearer ${CONFIG.upstreamKey}`,
        },
      }, (upstreamRes) => {
        if (upstreamRes.statusCode < 200 || upstreamRes.statusCode >= 300) {
          const chunks = []
          upstreamRes.on('data', (chunk) => chunks.push(chunk))
          upstreamRes.on('end', () => reject(new Error(`upstream ${upstreamRes.statusCode}: ${Buffer.concat(chunks).toString('utf8').slice(0, 600)}`)))
          upstreamRes.on('error', reject)
          return
        }
        let first = true
        upstreamRes.on('data', (chunk) => {
          if (first) {
            first = false
            clearInterval(keepalive)
          }
          if (!res.writableEnded && !res.destroyed) res.write(chunk)
        })
        upstreamRes.on('end', () => {
          if (!res.writableEnded && !res.destroyed) res.end()
          resolve()
        })
        upstreamRes.on('error', reject)
      })
      const timer = setTimeout(() => req.destroy(new Error('upstream timeout')), CONFIG.timeoutMs)
      const onAbort = () => req.destroy(new Error('request aborted'))
      if (signal) {
        if (signal.aborted) onAbort()
        else signal.addEventListener('abort', onAbort, { once: true })
      }
      const cleanup = () => {
        clearTimeout(timer)
        if (signal) signal.removeEventListener('abort', onAbort)
      }
      req.on('close', cleanup)
      req.on('error', (error) => {
        cleanup()
        reject(error)
      })
      req.end(payload)
    })
  } finally {
    clearInterval(keepalive)
  }
}

function responseFromMessage(message, model, usage, finishReason = null) {
  return {
    id: `chatcmpl-${randomUUID()}`,
    object: 'chat.completion',
    created: Math.floor(Date.now() / 1000),
    model,
    choices: [{
      index: 0,
      message,
      finish_reason: finishReason ?? (Array.isArray(message.tool_calls) ? 'tool_calls' : 'stop'),
    }],
    ...(usage ? { usage: openAiUsage(usage) } : {}),
  }
}

// ---------- HTTP ----------
function authorized(req) {
  if (!CONFIG.clientKey) return true
  const value = String(req.headers.authorization || '')
  return value === `Bearer ${CONFIG.clientKey}` || value === CONFIG.clientKey
}

async function readBody(req) {
  const chunks = []
  let size = 0
  for await (const chunk of req) {
    size += chunk.length
    if (size > CONFIG.maxBodyBytes) throw new Error('request body too large')
    chunks.push(chunk)
  }
  const text = Buffer.concat(chunks).toString('utf8')
  return text ? JSON.parse(text) : {}
}

function error(res, status, message, type = 'invalid_request_error') {
  writeJsonResponse(res, status, { error: { message, type, code: null } })
}

function isLargeArtifactRequest(messages) {
  if (!Array.isArray(messages)) return false
  const lastUser = [...messages].reverse().find((m) => m && m.role === 'user')
  if (!lastUser) return false
  let text = ''
  if (typeof lastUser.content === 'string') text = lastUser.content
  else if (Array.isArray(lastUser.content)) {
    text = lastUser.content.map((part) => typeof part === 'string' ? part : (part?.text ?? '')).join(' ')
  }
  return /\b(?:svg|html|css|canvas|webgl|three\.js|3d)\b|动画|图片|图像|海报|网页|页面|视频|游戏/i.test(text)
}

async function handleChat(req, res) {
  if (!authorized(req)) return error(res, 401, 'invalid API key', 'authentication_error')
  let body
  try {
    body = await readBody(req)
  } catch (readError) {
    const message = String(readError?.message || readError)
    return error(res, /too large/i.test(message) ? 413 : 400, message)
  }
  if (!body.session_id && req.headers['x-jitrl-session']) body.session_id = String(req.headers['x-jitrl-session'])
  if (!body.workspace_digest && req.headers['x-jitrl-workspace-digest']) body.workspace_digest = String(req.headers['x-jitrl-workspace-digest'])
  if (!body.task_key && req.headers['x-jitrl-task-key']) body.task_key = String(req.headers['x-jitrl-task-key'])
  if (!Array.isArray(body.messages) || body.messages.length === 0) return error(res, 400, 'messages must be a non-empty array')
  const requestedModel = String(body.model || CONFIG.proxyModel)
  const stream = body.stream === true
  const tools = normalizeTools(body.tools)
  const directAlias = requestedModel === 'qwen4-direct'
  const directArtifact = isLargeArtifactRequest(body.messages)
  const usePolicy = CONFIG.mode === 'policy' && tools.length > 0 && body.tool_choice !== 'none' && !directArtifact && !directAlias
  if ((directArtifact || directAlias) && CONFIG.mode === 'policy') log('policy bypass:', directAlias ? 'direct model' : 'large artifact request')

  // A client that disconnects (DSH stop button, closed window, timeout) must
  // also cancel the long upstream generation instead of leaving Strata busy.
  const controller = new AbortController()
  res.on('close', () => {
    if (!res.writableEnded) controller.abort()
  })
  const signal = controller.signal

  if (!usePolicy) {
    if (stream) return await forwardUpstreamSse(res, body, signal)
    const upstreamBody = {
      ...body,
      model: CONFIG.upstreamModel,
      stream: false,
    }
    delete upstreamBody.stream_options
    const data = await upstream(upstreamBody, CONFIG.timeoutMs, signal)
    const model = requestedModel
    data.model = model
    return writeJsonResponse(res, 200, data)
  }

  let prepared
  let keepalive = null
  if (stream) {
    startSse(res)
    keepalive = setInterval(() => {
      if (!res.writableEnded && !res.destroyed) res.write(': keepalive\n\n')
    }, 3000)
    keepalive.unref?.()
  }
  try {
    prepared = await preparePolicy(body, signal)
  } catch (policyError) {
    if (keepalive) clearInterval(keepalive)
    if (signal.aborted) {
      if (!res.writableEnded) res.end()
      return
    }
    log('policy fallback:', String(policyError))
    if (stream) {
      try {
        return await forwardUpstreamSse(res, body, signal)
      } catch (errorUpstream) {
        const message = `policy and direct calls failed: ${String(policyError)} / ${String(errorUpstream)}`
        if (!res.headersSent) return error(res, 502, message, 'upstream_error')
        if (!res.writableEnded) {
          res.write(`data: ${JSON.stringify({ error: { message, type: 'upstream_error' } })}\n\n`)
          res.write('data: [DONE]\n\n')
          res.end()
        }
        return
      }
    }
    const upstreamBody = { ...body, model: CONFIG.upstreamModel, stream: false }
    delete upstreamBody.stream_options
    let data
    try {
      data = await upstream(upstreamBody, CONFIG.timeoutMs, signal)
    } catch (errorUpstream) {
      if (signal.aborted) return
      return error(res, 502, `policy and direct calls failed: ${String(policyError)} / ${String(errorUpstream)}`, 'upstream_error')
    }
    data.model = requestedModel
    return writeJsonResponse(res, 200, data)
  }
  if (signal.aborted) {
    if (keepalive) clearInterval(keepalive)
    if (!res.writableEnded) res.end()
    return
  }

  if (keepalive) clearInterval(keepalive)
  if (prepared.chosen.kind === 'text' && CONFIG.autoEvaluate === 'llm') {
    // Do not block the user's final text on the judge call. The judge still
    // updates memory, but it runs after the response has been sent.
    void autoEvaluateMemory(prepared).catch((error) => {
      log('auto evaluator error:', String(error))
    })
  }

  const message = buildMessage(prepared.chosen)
  if (prepared.reasoning) {
    // Reasoning from the policy / loop-breaker model call; DSH renders this as
    // the thinking block of the assistant's action.
    message.reasoning_content = prepared.reasoning
  }
  const response = responseFromMessage(message, requestedModel, prepared.usage)
  if (stream) return writeSseResponse(res, response, requestedModel)
  return writeJsonResponse(res, 200, response)
}

async function handleFeedback(req, res) {
  if (!authorized(req)) return error(res, 401, 'invalid API key', 'authentication_error')
  let body
  try {
    body = await readBody(req)
  } catch (readError) {
    const message = String(readError?.message || readError)
    return error(res, /too large/i.test(message) ? 413 : 400, message)
  }
  const success = body.success === true
  const score = body.score == null ? (success ? 1 : 0) : Number(body.score)
  const reason = String(body.reason ?? '')
  const sessionId = String(body.sessionId || body.session_id || '')
  const key = String(body.taskKey || body.task_key || '')
  const found = latestTrajectory(key, sessionId)
  if (!found) return error(res, 404, 'no pending trajectory for this session/task')
  const steps = Array.isArray(found.steps) ? found.steps.slice() : []
  if (!steps.length) return error(res, 404, 'trajectory has no steps')
  const n = steps.length
  const reward = success ? 1 : -1
  const entries = steps.map((s, i) => ({
    taskKey: found.taskKey,
    stateText: s.stateText,
    action: s.action,
    G: reward * (CONFIG.memoryGamma ** (n - 1 - i)),
    sessionId: found.sessionId,
    step: s.step,
    evaluator: { type: 'api-feedback', success, score, reason },
  }))
  const count = await commitTrajectoryReward(found.sessionId, entries, steps.length)
  return writeJsonResponse(res, 200, {
    ok: true,
    sessionId: found.sessionId,
    taskKey: found.taskKey,
    entries: entries.length,
    totalMemoryEntries: count,
  })
}

async function handleStatus(req, res) {
  const memory = await readJson(CONFIG.memoryPath, { entries: [] })
  writeJsonResponse(res, 200, {
    ok: true,
    mode: CONFIG.mode,
    autoEvaluate: CONFIG.autoEvaluate,
    policyCandidates: CONFIG.policyCandidates,
    policyAnalysis: CONFIG.policyAnalysis,
    proxyModel: CONFIG.proxyModel,
    upstreamModel: CONFIG.upstreamModel,
    upstreamBase: CONFIG.upstreamBase,
    memoryPath: CONFIG.memoryPath,
    memoryEntries: Array.isArray(memory.entries) ? memory.entries.length : 0,
    pendingSessions: Object.keys(trajectories.sessions).length,
    policyLogDir: CONFIG.policyLogDir,
    uptimeSec: Math.round((Date.now() - metrics.startedAt) / 1000),
    requests: metrics.requests,
    errors: metrics.errors,
    activeRequests: metrics.active,
  })
}

async function handleMemory(req, res) {
  if (req.method === 'DELETE') {
    await withStateLock(async () => {
      await writeJson(CONFIG.memoryPath, { version: 1, entries: [] })
      await writeJson(CONFIG.trajectoryPath, { version: 1, sessions: {} })
      trajectories = { version: 1, sessions: {} }
      memoryCache = { entries: [], mtimeMs: -1 }
    })
    return writeJsonResponse(res, 200, { ok: true, cleared: true })
  }
  const memory = await readJson(CONFIG.memoryPath, { version: 1, entries: [] })
  return writeJsonResponse(res, 200, memory)
}

const metrics = { startedAt: Date.now(), requests: 0, errors: 0, active: 0 }

const server = createServer(async (req, res) => {
  metrics.requests += 1
  metrics.active += 1
  res.on('close', () => { metrics.active = Math.max(0, metrics.active - 1) })
  try {
    const url = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`)
    if (req.method === 'GET' && url.pathname === '/health') {
      return writeJsonResponse(res, 200, {
        ok: true,
        mode: CONFIG.mode,
        model: CONFIG.proxyModel,
        uptimeSec: Math.round((Date.now() - metrics.startedAt) / 1000),
        activeRequests: metrics.active,
        requests: metrics.requests,
        errors: metrics.errors,
      })
    }
    if (req.method === 'GET' && url.pathname === '/jitrl/status') {
      if (!authorized(req)) return error(res, 401, 'invalid API key', 'authentication_error')
      return handleStatus(req, res)
    }
    if (url.pathname === '/jitrl/memory' && (req.method === 'GET' || req.method === 'DELETE')) {
      if (!authorized(req)) return error(res, 401, 'invalid API key', 'authentication_error')
      return handleMemory(req, res)
    }
    if (req.method === 'POST' && url.pathname === '/jitrl/feedback') return handleFeedback(req, res)
    if (req.method === 'GET' && (url.pathname === '/v1/models' || url.pathname === '/models')) {
      if (!authorized(req)) return error(res, 401, 'invalid API key', 'authentication_error')
      return writeJsonResponse(res, 200, {
        object: 'list',
        data: [{
          id: CONFIG.proxyModel,
          object: 'model',
          created: 0,
          owned_by: 'local',
          max_model_len: 1048576,
        }],
      })
    }
    if (req.method === 'POST' && (url.pathname === '/v1/chat/completions' || url.pathname === '/chat/completions')) {
      return await handleChat(req, res)
    }
    return error(res, 404, 'not found')
  } catch (err) {
    metrics.errors += 1
    log('request error:', err?.stack || String(err))
    if (!res.headersSent) return error(res, 500, String(err?.message || err), 'server_error')
    try { res.end() } catch { /* ignore */ }
  }
})

process.on('unhandledRejection', (reason) => {
  metrics.errors += 1
  log('unhandled rejection:', reason?.stack || String(reason))
})

server.listen(CONFIG.port, CONFIG.host, () => {
  log(`JitRL API listening on http://${CONFIG.host}:${CONFIG.port}/v1`)
  log(`mode=${CONFIG.mode} upstream=${CONFIG.upstreamBase} model=${CONFIG.upstreamModel}`)
  log(`memory=${CONFIG.memoryPath}`)
  if (!CONFIG.upstreamKey) log('WARNING: upstream API key is missing')
})
