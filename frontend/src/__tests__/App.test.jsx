import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'

let App
beforeEach(async () => {
  vi.resetModules()
  App = (await import('../App.jsx')).default
})

const threadId = 'a'.repeat(32)
const snapshot = {
  thread_id: threadId, lang: 'en', messages: [{ role: 'human', content: 'Check my invoices' }],
  invoices: [], recon_report: null, pending_action: null, route_history: [
    { next: 'reconciler', reason: 'Check the ledger' },
  ], interrupted: false, file_count: 0,
}

function mockApi(state = snapshot) {
  fetch.mockImplementation(async (url, options = {}) => {
    const path = new URL(url).pathname
    let data
    if (path === '/health') data = { status: 'ok' }
    else if (path === '/session') data = { token: 'app-session', expires_in: 3600 }
    else if (path.endsWith('/state')) data = state
    else if (path === '/threads') data = { thread_id: threadId }
    else if (path.endsWith('/messages')) {
      expect(JSON.parse(options.body).text).toBe('Check the GST rate for tea')
      data = { events: [], interrupted: false, final_text: 'Tea rate explained' }
      state = { ...state, messages: [
        { role: 'human', content: 'Check the GST rate for tea' },
        { role: 'ai', content: 'Tea rate explained' },
      ] }
    } else throw new Error(`Unexpected test path ${path}`)
    return { ok: true, status: 200, json: async () => data }
  })
}

it('shows the demo notice and repository link above the header', () => {
  render(<App />)
  const notice = screen.getByRole('region', { name: 'Demo notice' })
  expect(notice).toBeVisible()
  expect(notice).toHaveTextContent(
    'Demo with synthetic invoices. Approved messages go to an outbox, nothing is sent.',
  )
  expect(within(notice).getByRole('link', { name: /view repository/i }))
    .toHaveAttribute('href', 'https://github.com/HarshSrivastava77/kirana-ops')
  expect(notice.compareDocumentPosition(screen.getByRole('banner'))
    & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(fetch).not.toHaveBeenCalled()
})

it('restores the URL thread, messages, and route reasons after refresh', async () => {
  window.history.replaceState({}, '', `/?thread=${threadId}&other=kept`)
  mockApi()
  render(<App />)
  expect(await screen.findByText('Check my invoices')).toBeInTheDocument()
  expect(screen.getByText('Check the ledger')).toBeInTheDocument()
  expect(window.location.search).toContain(`thread=${threadId}`)
})

it('creates a thread on first send and keeps its id in the URL', async () => {
  mockApi({ ...snapshot, messages: [] })
  render(<App />)
  fireEvent.change(screen.getByRole('textbox', { name: /^message$/i }), {
    target: { value: 'Check the GST rate for tea' },
  })
  fireEvent.keyDown(screen.getByRole('textbox', { name: /^message$/i }), { key: 'Enter' })
  expect(await screen.findByText('Tea rate explained')).toBeInTheDocument()
  expect(window.location.search).toBe(`?thread=${threadId}`)
  const userBubbles = screen.getAllByText('Check the GST rate for tea')
  expect(userBubbles).toHaveLength(1)
})

it('example prompts fill the composer and Shift+Enter does not send', () => {
  render(<App />)
  fireEvent.click(screen.getByRole('button', { name: 'In invoices ka GST check karo.' }))
  const input = screen.getByRole('textbox', { name: /^message$/i })
  expect(input).toHaveValue('In invoices ka GST check karo.')
  fireEvent.keyDown(input, { key: 'Enter', shiftKey: true })
  expect(fetch).not.toHaveBeenCalled()
})

it('shows a spinner while the server wakes up', async () => {
  let release
  fetch.mockImplementationOnce(() => new Promise((resolve) => { release = resolve }))
  render(<App />)
  fireEvent.click(screen.getByRole('button', { name: /new conversation/i }))
  expect(await screen.findByText('Waking up the demo server...')).toBeInTheDocument()
  mockApi({ ...snapshot, messages: [] })
  release({ ok: true, status: 200 })
  await waitFor(() => expect(screen.queryByText('Waking up the demo server...')).not.toBeInTheDocument())
})
