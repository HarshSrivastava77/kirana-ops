import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import ApprovalCard from '../components/ApprovalCard.jsx'
import * as client from '../api/client.js'

vi.mock('../api/client.js', () => ({ resume: vi.fn() }))
const pendingAction = {
  body: 'Please check invoice INV-1001.',
  to_gstin: '27ABCDE1234F1Z5', invoice_no: 'INV-1001',
}

beforeEach(() => client.resume.mockResolvedValue({ final_text: 'Saved to outbox' }))

it.each(['approve', 'reject'])('%s sends the right decision and refreshes state', async (decision) => {
  const onResolved = vi.fn()
  render(<ApprovalCard threadId="thread-one" pendingAction={pendingAction} onResolved={onResolved} />)
  fireEvent.click(screen.getByRole('button', { name: new RegExp(`^${decision}$`, 'i') }))
  await waitFor(() => expect(client.resume).toHaveBeenCalledWith('thread-one', { decision }))
  expect(onResolved).toHaveBeenCalledWith({ final_text: 'Saved to outbox' })
})

it('edits the draft, counts characters, and sends the edited body', async () => {
  render(<ApprovalCard threadId="thread-one" pendingAction={pendingAction} onResolved={vi.fn()} />)
  fireEvent.click(screen.getByRole('button', { name: /^edit$/i }))
  const draft = screen.getByRole('textbox', { name: /edit draft/i })
  expect(draft).toHaveAttribute('maxLength', '400')
  fireEvent.change(draft, { target: { value: 'Updated draft' } })
  expect(screen.getByText('13 / 400')).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: /^save$/i }))
  await waitFor(() => expect(client.resume).toHaveBeenCalledWith('thread-one', {
    decision: 'edit', body: 'Updated draft',
  }))
})

it('enforces the edit limit and rejects empty edits', () => {
  render(<ApprovalCard threadId="thread-one" pendingAction={pendingAction} onResolved={vi.fn()} />)
  fireEvent.click(screen.getByRole('button', { name: /^edit$/i }))
  const draft = screen.getByRole('textbox', { name: /edit draft/i })
  fireEvent.change(draft, { target: { value: 'x'.repeat(401) } })
  expect(draft.value).toHaveLength(400)
  fireEvent.change(draft, { target: { value: ' ' } })
  expect(screen.getByRole('button', { name: /^save$/i })).toBeDisabled()
  expect(client.resume).not.toHaveBeenCalled()
})

it('shows failures and allows retry', async () => {
  client.resume.mockRejectedValueOnce(new Error('Please try again'))
  render(<ApprovalCard threadId="thread-one" pendingAction={pendingAction} onResolved={vi.fn()} />)
  fireEvent.click(screen.getByRole('button', { name: /^approve$/i }))
  expect(await screen.findByRole('alert')).toHaveTextContent('Please try again')
  expect(screen.getByRole('button', { name: /^approve$/i })).toBeEnabled()
})
