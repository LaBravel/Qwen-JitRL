import { readFile, readdir, stat } from 'node:fs/promises'
import { join } from 'node:path'
import { createHash } from 'node:crypto'

export function actionKey(action) {
  if (action?.kind === 'tool') {
    return 'tool:' + action.tool + ':' + JSON.stringify(action.args ?? {})
  }
  if (action?.kind === 'text') return 'text:' + String(action.text ?? '').trim()
  return 'invalid:' + JSON.stringify(action)
}

function messageText(message) {
  const parts = []
  for (const block of message?.content ?? []) {
    if (block.type === 'text') parts.push(block.text ?? '')
    else if (block.type === 'tool-call') parts.push(`[tool-call ${block.name} ${block.arguments ?? ''}]`)
    else if (block.type === 'tool-result') parts.push('[tool-result] ' + JSON.stringify(block.content ?? block))
  }
  return parts.join('\n')
}

export function taskText(messages) {
  for (const message of messages ?? []) {
    if (message?.role === 'user' && message?.source?.kind === 'user') {
      const text = messageText(message).trim()
      if (text) return text
    }
  }
  for (const message of messages ?? []) {
    if (message?.role === 'user') {
      const text = messageText(message).trim()
      if (text && !message?.source?.kind) return text
    }
  }
  return ''
}

export function taskKey(messages) {
  return createHash('sha256').update(taskText(messages)).digest('hex').slice(0, 20)
}

export function stateText(taskKeyValue, step, messages, ws = '') {
  let lastTool = 'none'
  let lastResult = 'none'
  for (let i = (messages?.length ?? 0) - 1; i >= 0; i--) {
    const message = messages[i]
    if (message?.role === 'tool') {
      lastResult = messageText(message)
      break
    }
  }
  for (let i = (messages?.length ?? 0) - 1; i >= 0; i--) {
    const message = messages[i]
    if (message?.role === 'assistant') {
      const call = (message.content ?? []).find((b) => b.type === 'tool-call')
      if (call) {
        lastTool = call.name
        break
      }
    }
  }
  const norm = String(lastResult).replace(/\s+/g, ' ').trim().slice(0, 160)
  return `task=${taskKeyValue}; step=${step}; ws=${ws || 'none'}; last_tool=${lastTool}; last_result=${norm || 'none'}`
}

export function cwdFromMessages(messages) {
  for (const message of messages ?? []) {
    for (const block of message?.content ?? []) {
      if (block.type !== 'text') continue
      const m = /Current working directory:\s*"([^"]+)"/.exec(block.text ?? '')
      if (m) return m[1]
    }
  }
  return process.cwd()
}

async function walkFiles(root, rel, out) {
  let entries
  try {
    entries = await readdir(join(root, rel), { withFileTypes: true })
  } catch {
    return
  }
  for (const entry of entries) {
    if (out.length >= 200) return
    if (entry.name === '.git' || entry.name === 'node_modules' || entry.name === '.dsh' || entry.name === '__pycache__') continue
    const childRel = rel ? join(rel, entry.name) : entry.name
    if (entry.isDirectory()) await walkFiles(root, childRel, out)
    else if (entry.isFile()) out.push(childRel)
  }
}

export async function workspaceDigest(messages) {
  const root = cwdFromMessages(messages)
  const files = []
  await walkFiles(root, '', files)
  files.sort()
  const hash = createHash('sha256')
  for (const rel of files) {
    const full = join(root, rel)
    try {
      const info = await stat(full)
      if (!info.isFile() || info.size > 1_000_000) continue
      const data = await readFile(full)
      hash.update(rel)
      hash.update('\0')
      hash.update(data)
      hash.update('\0')
    } catch {
      // Unreadable files are simply not part of the state fingerprint.
    }
  }
  return hash.digest('hex').slice(0, 16)
}

function tokens(text) {
  return new Set(String(text).toLowerCase().split(/[^a-z0-9_=:.-]+/).filter(Boolean))
}

function jaccard(a, b) {
  let inter = 0
  for (const token of a) if (b.has(token)) inter++
  const union = a.size + b.size - inter
  return union === 0 ? 0 : inter / union
}

export async function loadMemory(path, key) {
  if (!path) return []
  try {
    const raw = JSON.parse(await readFile(path, 'utf8'))
    const entries = Array.isArray(raw?.entries) ? raw.entries : []
    return entries.filter((e) => e?.taskKey === key && e?.action && typeof e?.G === 'number' && Number.isFinite(e.G))
  } catch {
    return []
  }
}

export async function reweight(candidates, entries, config, state, key, embedder = null) {
  if (!Array.isArray(candidates) || candidates.length === 0) {
    return { candidates: [], summary: { neighbors: 0, added: [], V: 0, maxAbs: 0, similaritySource: 'none', embeddingModel: embedder?.model ?? null } }
  }
  const topK = Number(config.memoryTopK ?? 8)
  const threshold = Number(config.memoryThreshold ?? 0.1)
  const embeddingThreshold = Number(config.memoryEmbeddingThreshold ?? 0.55)
  const beta = Number(config.memoryBeta ?? 1.0)
  const gamma = Number(config.memoryGamma ?? 0.9)
  const lambda = Number(config.memoryLambda ?? 0.65)
  const alpha = Number(config.memoryAlpha ?? 5.0)
  const maxExtra = Number(config.memoryMaxExtra ?? 3)
  const memoryPriorPenalty = Number(config.memoryPriorPenalty ?? 0)
  const repetitionPenalty = Number(config.repetitionPenalty ?? 0.8)
  const repetitionMaxPenalty = Number(config.repetitionMaxPenalty ?? 4)
  const memoryRepeatPenalty = Number(config.memoryRepeatPenalty ?? 0.5)
  const repetitionCounts = config.repetitionCounts instanceof Map ? config.repetitionCounts : new Map()

  // Final guarantee: while any non-repeated candidate exists, a repeated one
  // must rank strictly below the best of them. It stays in the pool (and in
  // the evolver's view), just never wins until the conversation moves on.
  const ensureRepeatedLose = () => {
    const fresh = out.filter((c) => !(c.repeatedInConversation > 0))
    if (!fresh.length) return
    const best = Math.max(...fresh.map((c) => (Number.isFinite(c.z_updated) ? c.z_updated : -Infinity)))
    if (!Number.isFinite(best)) return
    for (const c of out) {
      if (c.repeatedInConversation > 0) c.z_updated = Math.min(c.z_updated ?? 0, best - 1e-6)
    }
  }

  const applyRepetitionPenalty = (candidate) => {
    const k = candidate.actionKey ?? actionKey(candidate)
    const count = Number(repetitionCounts.get(k) ?? 0)
    let penalty = candidate.source === 'memory' ? memoryPriorPenalty : 0
    if (count > 0) {
      penalty += Math.min(repetitionMaxPenalty, repetitionPenalty * Math.min(count, 5))
      // A replayed memory action is worse than a freshly proposed repeat: it
      // was already executed in this conversation and is being pushed again by
      // its old reward. Keep it in the pool, but with an extra penalty.
      if (candidate.source === 'memory') penalty += memoryRepeatPenalty
    }
    candidate.repetitionPenalty = penalty
    candidate.repeatedInConversation = count
    if (penalty) candidate.z_updated = (candidate.z_updated ?? 0) - penalty
    return candidate
  }

  const query = tokens(state)
  const wsMatch = /(?:^|; )ws=([^;]+)/.exec(state)
  const ws = wsMatch?.[1]
  const scoped = []
  for (const entry of entries) {
    const entryWs = /(?:^|; )ws=([^;]+)/.exec(entry.stateText ?? '')?.[1]
    if (ws && entryWs && ws !== entryWs && ws !== 'none' && entryWs !== 'none') continue
    scoped.push(entry)
  }

  let scored = []
  let similaritySource = 'jaccard'
  if (embedder && scoped.length > 0) {
    try {
      const vectors = await embedder.embed([state, ...scoped.map((entry) => entry.stateText ?? '')])
      const q = vectors[0]
      for (let i = 0; i < scoped.length; i++) {
        const v = vectors[i + 1]
        let dot = 0
        for (let j = 0; j < q.length; j++) dot += q[j] * v[j]
        if (dot >= embeddingThreshold) scored.push({ sim: dot, entry: scoped[i] })
      }
      similaritySource = 'embedding'
    } catch {
      similaritySource = 'jaccard-fallback'
      scored = []
    }
  }
  if (similaritySource !== 'embedding') {
    for (const entry of scoped) {
      const sim = jaccard(query, tokens(entry.stateText ?? ''))
      if (sim >= threshold) scored.push({ sim, entry })
    }
  }
  scored.sort((a, b) => b.sim - a.sim)
  const neighbors = scored.slice(0, topK).map((x) => x.entry)

  const zmax = Math.max(...candidates.map((c) => c.z))
  const out = candidates.map((c) => ({ ...c, z: c.z - zmax }))
  const seen = new Set(out.map((c) => actionKey(c)))
  const added = []

  if (neighbors.length > 0) {
    const unique = new Map()
    for (const entry of neighbors) {
      const k = actionKey(entry.action)
      if (seen.has(k)) continue
      if (!unique.has(k)) unique.set(k, entry)
    }
    const ranked = [...unique.entries()].sort((a, b) => b[1].G - a[1].G).slice(0, maxExtra)
    for (const [k, entry] of ranked) {
      out.push({
        kind: entry.action.kind,
        tool: entry.action.tool,
        args: entry.action.args,
        text: entry.action.text,
        confidence: null,
        source: 'memory',
        valid: true,
        z: 0,
        actionKey: k,
      })
      seen.add(k)
      added.push(k)
    }
  }

  if (neighbors.length === 0) {
    for (const c of out) {
      c.advantage = 0
      c.normalized_advantage = 0
      c.z_updated = c.z
      applyRepetitionPenalty(c)
    }
    ensureRepeatedLose()
    return {
      candidates: out,
      summary: { neighbors: 0, added, V: 0, maxAbs: 0, similaritySource, embeddingModel: embedder?.model ?? null },
    }
  }

  const actionG = new Map()
  for (const entry of neighbors) {
    const k = actionKey(entry.action)
    if (!actionG.has(k)) actionG.set(k, [])
    actionG.get(k).push(entry.G)
  }
  const allG = neighbors.map((e) => e.G)
  const V = allG.reduce((a, b) => a + b, 0) / allG.length
  const N = allG.length
  const adv = new Map()
  for (const c of out) {
    const k = c.actionKey ?? actionKey(c)
    let Q
    if (actionG.has(k)) {
      const vals = actionG.get(k)
      Q = vals.reduce((a, b) => a + b, 0) / vals.length
    } else if (Math.random() < lambda) {
      Q = V + alpha / Math.max(N, 1)
    } else {
      Q = 0
    }
    adv.set(k, Q - V)
  }
  const maxAbs = Math.max(...[...adv.values()].map(Math.abs), 0)
  for (const c of out) {
    const k = c.actionKey ?? actionKey(c)
    const a = adv.get(k) ?? 0
    const count = Number(repetitionCounts.get(k) ?? 0)
    c.advantage = a
    c.normalized_advantage = maxAbs > 0 ? a / maxAbs : 0
    c.repeatedInConversation = count
    // A repeated action must not cash in a positive memory advantage: that
    // advantage was earned in an earlier state, not in the current one. Without
    // this clamp, advantage (+beta) can cancel the repetition penalty and a
    // replayed old answer wins the selection again.
    const advantageTerm = count > 0 ? Math.min(0, beta * c.normalized_advantage) : beta * c.normalized_advantage
    c.z_updated = c.z + advantageTerm
    applyRepetitionPenalty(c)
  }
  ensureRepeatedLose()
  return {
    candidates: out,
    summary: {
      neighbors: neighbors.length,
      added,
      V,
      maxAbs,
      similaritySource,
      embeddingModel: embedder?.model ?? null,
    },
  }
}
