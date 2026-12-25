import { beforeEach, describe, expect, it, vi } from 'vitest'

let client
const response = (status, data = {}) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => data,
})

beforeEach(async () => {
  vi.resetModules()
  client = await import('../api/client.js')
})

function authenticated() {
  fetch.mockResolvedValueOnce(response(200))
    .mockResolvedValueOnce(response(200, { token: 'session-one', expires_in: 3600 }))
}

describe('session client', () => {
  it('adds Bearer headers, caches the session, and checks health once', async () => {
    authenticated()
    fetch.mockResolvedValue(response(200, { thread_id: 'thread-one' }))
    await client.createThread()
    await client.getState('thread-one')
    expect(fetch.mock.calls.map(([url]) => new URL(url).pathname))
      .toEqual(['/health', '/session', '/threads', '/threads/thread-one/state'])
    const options = fetch.mock.calls[2][1]
    expect(new Headers(options.headers).get('Authorization')).toBe('Bearer session-one')
    expect(new Headers(options.headers).has('X-API-Key')).toBe(false)
    expect(JSON.parse(sessionStorage.getItem('kirana.session')).token).toBe('session-one')
  })

  it('restores a valid session from sessionStorage', async () => {
    sessionStorage.setItem('kirana.session', JSON.stringify({
      token: 'stored-session', expiresAt: Date.now() + 60000,
    }))
    fetch.mockResolvedValue(response(200, { thread_id: 'restored' }))
    await client.createThread()
    expect(fetch).toHaveBeenCalledTimes(2)
    expect(new Headers(fetch.mock.calls[1][1].headers).get('Authorization'))
      .toBe('Bearer stored-session')
  })

  it('refreshes an expired stored session', async () => {
    sessionStorage.setItem('kirana.session', JSON.stringify({ token: 'old', expiresAt: 0 }))
    authenticated()
    fetch.mockResolvedValueOnce(response(200))
    await client.createThread()
    expect(fetch.mock.calls[1][0]).toContain('/session')
  })

  it('refreshes on 401 exactly once', async () => {
    authenticated()
    fetch.mockResolvedValueOnce(response(401))
      .mockResolvedValueOnce(response(200, { token: 'session-two', expires_in: 3600 }))
      .mockResolvedValueOnce(response(401))
    await expect(client.createThread()).rejects.toThrow(/session has expired/i)
    expect(fetch).toHaveBeenCalledTimes(5)
    expect(new Headers(fetch.mock.calls[4][1].headers).get('Authorization'))
      .toBe('Bearer session-two')
  })

  it.each([
    [429, {}, 'The AI service is busy, try again in a minute'],
    [504, {}, 'That took too long, please try again'],
    [500, { request_id: 'request-123' }, 'Something went wrong (ref request-123)'],
    [404, {}, 'This conversation is unavailable. Start a new conversation.'],
  ])('maps HTTP %s without exposing raw errors', async (status, data, message) => {
    authenticated()
    fetch.mockResolvedValueOnce(response(status, { ...data, detail: 'private server error' }))
    await expect(client.createThread()).rejects.toThrow(message)
  })

  it('maps network errors', async () => {
    authenticated()
    fetch.mockRejectedValueOnce(new TypeError('private network detail'))
    await expect(client.createThread()).rejects.toThrow("Can't reach the server")
  })

  it('works when storage is blocked', async () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => { throw new Error('blocked') })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('blocked') })
    authenticated()
    fetch.mockResolvedValue(response(200))
    await client.createThread()
    await client.createThread()
    expect(fetch).toHaveBeenCalledTimes(4)
  })

  it('does not set a JSON content type for multipart uploads', async () => {
    authenticated()
    fetch.mockResolvedValueOnce(response(200, { files: 1 }))
    await client.uploadFiles('thread-one', [new File(['%PDF-'], 'sample.pdf')])
    const options = fetch.mock.calls[2][1]
    expect(options.body).toBeInstanceOf(FormData)
    expect(new Headers(options.headers).has('Content-Type')).toBe(false)
    expect(options.body.getAll('files')).toHaveLength(1)
  })

  it('deduplicates concurrent health and session requests', async () => {
    authenticated()
    fetch.mockResolvedValue(response(200))
    await Promise.all([client.createThread(), client.createThread()])
    expect(fetch.mock.calls.filter(([url]) => url.endsWith('/health'))).toHaveLength(1)
    expect(fetch.mock.calls.filter(([url]) => url.endsWith('/session'))).toHaveLength(1)
  })
})

describe('waitForServer', () => {
  it('polls every three seconds and publishes waking status', async () => {
    vi.useFakeTimers()
    const listener = vi.fn()
    const unsubscribe = client.subscribeServerStatus(listener)
    fetch.mockRejectedValueOnce(new TypeError('sleeping'))
      .mockResolvedValueOnce(response(200))
    const waiting = client.waitForServer()
    expect(client.getServerStatus()).toBe(true)
    await vi.advanceTimersByTimeAsync(2999)
    expect(fetch).toHaveBeenCalledTimes(1)
    await vi.advanceTimersByTimeAsync(1)
    await waiting
    expect(fetch).toHaveBeenCalledTimes(2)
    expect(client.getServerStatus()).toBe(false)
    expect(listener).toHaveBeenCalledTimes(2)
    unsubscribe()
  })

  it('stops after sixty seconds and permits a later retry', async () => {
    vi.useFakeTimers()
    fetch.mockResolvedValue(response(503))
    const waiting = expect(client.waitForServer()).rejects.toThrow("Can't reach the server")
    await vi.advanceTimersByTimeAsync(60000)
    await waiting
    expect(fetch).toHaveBeenCalledTimes(20)
    expect(client.getServerStatus()).toBe(false)
    fetch.mockResolvedValue(response(200))
    await expect(client.waitForServer()).resolves.toBeUndefined()
  })
})
