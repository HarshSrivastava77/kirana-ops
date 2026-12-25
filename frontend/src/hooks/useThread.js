import { useCallback, useEffect, useRef, useState } from 'react'
import * as client from '../api/client.js'

const urlThread = () => new URL(window.location.href).searchParams.get('thread') || ''
const empty = (threadId = '') => ({
  threadId, messages: [], events: [], invoices: [], issues: [], pendingAction: null,
  loading: false, error: '', fileCount: 0,
})

function writeUrl(threadId) {
  const url = new URL(window.location.href)
  url.searchParams.set('thread', threadId)
  if (url.href !== window.location.href) window.history.pushState({}, '', url)
}

function hydrated(previous, snapshot, restoreEvents = false) {
  return {
    ...previous,
    threadId: snapshot.thread_id,
    messages: snapshot.messages || [],
    invoices: snapshot.invoices || [],
    issues: snapshot.recon_report?.issues || [],
    pendingAction: snapshot.pending_action || null,
    fileCount: snapshot.file_count || 0,
    events: restoreEvents ? (snapshot.route_history || []).map((route) => ({
      type: 'route', node: route.next, summary: `Route to ${route.next}`, reason: route.reason,
    })) : previous.events,
  }
}

export default function useThread() {
  const [state, setState] = useState(() => empty(urlThread()))
  const threadRef = useRef(state.threadId)
  const busy = useRef(false)
  const generation = useRef(0)

  useEffect(() => {
    let active = true
    async function loadFromUrl() {
      const id = urlThread()
      const version = ++generation.current
      threadRef.current = id
      busy.current = Boolean(id)
      if (!id) {
        setState(empty())
        return
      }
      setState({ ...empty(id), loading: true })
      try {
        const snapshot = await client.getState(id)
        if (active && version === generation.current) {
          setState(hydrated(empty(id), snapshot, true))
        }
      } catch (error) {
        if (active && version === generation.current) {
          setState({ ...empty(id), error: error.message })
        }
      } finally {
        if (active && version === generation.current) busy.current = false
      }
    }
    if (urlThread()) void loadFromUrl()
    window.addEventListener('popstate', loadFromUrl)
    return () => {
      active = false
      generation.current += 1
      window.removeEventListener('popstate', loadFromUrl)
    }
  }, [])

  const run = useCallback(async (operation) => {
    if (busy.current) return false
    busy.current = true
    const version = generation.current
    setState((previous) => ({ ...previous, loading: true, error: '' }))
    try {
      await operation(version)
      return true
    } catch (error) {
      if (version === generation.current) {
        setState((previous) => ({ ...previous, error: error.message }))
      }
      return false
    } finally {
      if (version === generation.current) {
        busy.current = false
        setState((previous) => ({ ...previous, loading: false }))
      }
    }
  }, [])

  const ensureThread = useCallback(async () => {
    if (!threadRef.current) {
      const { thread_id: id } = await client.createThread()
      threadRef.current = id
      writeUrl(id)
      setState((previous) => ({ ...previous, threadId: id }))
    }
    return threadRef.current
  }, [])

  const refresh = useCallback(async (id, version) => {
    const snapshot = await client.getState(id)
    if (version === generation.current) {
      setState((previous) => hydrated(previous, snapshot))
    }
  }, [])

  const applyResult = useCallback((result, version) => {
    if (version !== generation.current) return
    setState((previous) => ({
      ...previous,
      events: [...previous.events, ...(result.events || [])],
      pendingAction: result.pending_action || null,
      messages: result.final_text
        ? [...previous.messages, { role: 'ai', content: result.final_text }]
        : previous.messages,
    }))
  }, [])

  const send = useCallback((text) => run(async (version) => {
    const id = await ensureThread()
    setState((previous) => ({
      ...previous, messages: [...previous.messages, { role: 'human', content: text }],
    }))
    const result = await client.sendMessage(id, text)
    applyResult(result, version)
    await refresh(id, version)
  }), [run, ensureThread, refresh, applyResult])

  const upload = useCallback((files) => run(async (version) => {
    const id = await ensureThread()
    await client.uploadFiles(id, files)
    await refresh(id, version)
  }), [run, ensureThread, refresh])

  const newConversation = useCallback(() => run(async (version) => {
    const { thread_id: id } = await client.createThread()
    if (version !== generation.current) return
    threadRef.current = id
    writeUrl(id)
    setState({ ...empty(id), loading: true })
  }), [run])

  const resumeThread = useCallback((id) => run(async (version) => {
    const snapshot = await client.getState(id.trim())
    if (version !== generation.current) return
    threadRef.current = snapshot.thread_id
    writeUrl(snapshot.thread_id)
    setState({ ...hydrated(empty(snapshot.thread_id), snapshot, true), loading: true })
  }), [run])

  const onResolved = useCallback((result) => run(async (version) => {
    applyResult(result, version)
    await refresh(threadRef.current, version)
  }), [run, applyResult, refresh])

  const clearError = useCallback(() => {
    setState((previous) => ({ ...previous, error: '' }))
  }, [])

  return { ...state, send, upload, newConversation, resumeThread, onResolved, clearError }
}
