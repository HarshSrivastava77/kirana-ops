const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8010').replace(/\/+$/, '')
const STORAGE_KEY = 'kirana.session'
const listeners = new Set()
let waking = false
let serverReady = false
let serverPromise = null
let session = null
let sessionPromise = null

export const getServerStatus = () => waking
export function subscribeServerStatus(listener) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

function setWaking(value) {
  waking = value
  listeners.forEach((listener) => listener())
}

const sleep = (milliseconds) => new Promise((resolve) => setTimeout(resolve, milliseconds))

export async function waitForServer() {
  if (serverReady) return
  if (!serverPromise) {
    setWaking(true)
    serverPromise = (async () => {
      const deadline = Date.now() + 60000
      while (Date.now() < deadline) {
        const controller = new AbortController()
        const timer = setTimeout(() => controller.abort(), Math.min(3000, deadline - Date.now()))
        const started = Date.now()
        try {
          const response = await fetch(`${API_URL}/health`, { signal: controller.signal })
          if (response.ok) {
            serverReady = true
            return
          }
        } catch {
          // Sleeping servers may refuse a connection until their process starts.
        } finally {
          clearTimeout(timer)
        }
        const delay = Math.min(Math.max(0, 3000 - (Date.now() - started)), deadline - Date.now())
        if (delay > 0) await sleep(delay)
      }
      throw new Error("Can't reach the server")
    })().finally(() => {
      serverPromise = null
      setWaking(false)
    })
  }
  return serverPromise
}

function readSession() {
  if (session) return session
  try {
    const stored = JSON.parse(sessionStorage.getItem(STORAGE_KEY))
    if (stored && typeof stored.token === 'string' && Number.isFinite(stored.expiresAt)) {
      session = stored
    }
  } catch {
    // Storage can be unavailable in private browsing and embedded demos.
  }
  return session
}

async function readJson(response) {
  try {
    return await response.json()
  } catch {
    return {}
  }
}

function responseError(status, data) {
  if (status === 429) return new Error('The AI service is busy, try again in a minute')
  if (status === 504) return new Error('That took too long, please try again')
  if (status >= 500) {
    const ref = typeof data.request_id === 'string' && /^[\w-]{1,64}$/.test(data.request_id)
      ? ` (ref ${data.request_id})` : ''
    return new Error(`Something went wrong${ref}`)
  }
  if (status === 401) return new Error('Your session has expired. Start a new conversation.')
  if (status === 404) return new Error('This conversation is unavailable. Start a new conversation.')
  if (status === 409) return new Error('This conversation changed. Resume it to refresh its state.')
  if (status === 413) return new Error('That file is too large. Choose PDFs up to 5 MB each.')
  return new Error('The request could not be completed. Check your input and try again.')
}

async function fetchResponse(path, options) {
  try {
    return await fetch(`${API_URL}${path}`, options)
  } catch {
    throw new Error("Can't reach the server")
  }
}

export async function getSession(force = false, previousToken = null) {
  await waitForServer()
  const current = readSession()
  const valid = current && current.expiresAt > Date.now() + 5000
  if (valid && (!force || (previousToken && current.token !== previousToken))) return current
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const response = await fetchResponse('/session', { method: 'POST' })
      const data = await readJson(response)
      if (!response.ok) throw responseError(response.status, data)
      if (typeof data.token !== 'string' || !(data.expires_in > 0)) {
        throw new Error('Could not start a session. Please try again.')
      }
      session = { token: data.token, expiresAt: Date.now() + data.expires_in * 1000 }
      try {
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify(session))
      } catch {
        // Keep the session in memory when browser storage is blocked.
      }
      return session
    })().finally(() => { sessionPromise = null })
  }
  return sessionPromise
}

export async function request(path, options = {}) {
  let current = await getSession()
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const headers = new Headers(options.headers)
    headers.set('Authorization', `Bearer ${current.token}`)
    const response = await fetchResponse(path, { ...options, headers })
    if (response.status === 401 && attempt === 0) {
      current = await getSession(true, current.token)
      continue
    }
    const data = await readJson(response)
    if (!response.ok) throw responseError(response.status, data)
    return data
  }
}

const threadPath = (threadId) => `/threads/${encodeURIComponent(threadId)}`
const json = (body) => ({
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
})

export const createThread = () => request('/threads', { method: 'POST' })
export const getState = (threadId) => request(`${threadPath(threadId)}/state`)
export const sendMessage = (threadId, text) => request(`${threadPath(threadId)}/messages`, json({ text }))
export const resume = (threadId, decision) => request(`${threadPath(threadId)}/resume`, json(decision))
export function uploadFiles(threadId, files) {
  const body = new FormData()
  files.forEach((file) => body.append('files', file))
  return request(`${threadPath(threadId)}/files`, { method: 'POST', body })
}
