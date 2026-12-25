import { render, screen, within } from '@testing-library/react'
import { expect, it } from 'vitest'
import AgentTrace from '../components/AgentTrace.jsx'

it('renders route reasons and event summaries in order', () => {
  render(<AgentTrace events={[
    { type: 'route', node: 'extractor', summary: 'Read PDFs', reason: 'Invoices were uploaded' },
    { type: 'agent', node: 'extractor', summary: 'Read three invoices' },
    { type: 'route', node: 'reconciler', summary: 'Check ledger', reason: 'Invoices are ready' },
    { type: 'interrupt', node: 'approval_gate', summary: 'Please review the draft' },
    { type: 'final', node: 'finalize', summary: 'Saved to outbox' },
  ]} />)
  const entries = within(screen.getByRole('list', { name: /agent events/i })).getAllByRole('listitem')
  expect(entries).toHaveLength(5)
  expect(entries[0]).toHaveTextContent('Invoice reader')
  expect(entries[0]).toHaveTextContent('Invoices were uploaded')
  expect(entries[1]).toHaveTextContent('Read three invoices')
  expect(entries[2]).toHaveTextContent('Invoices are ready')
  expect(entries[3]).toHaveTextContent('Please review the draft')
  expect(entries[4]).toHaveTextContent('Saved to outbox')
})
