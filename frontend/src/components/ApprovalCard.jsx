import { useState } from 'react'
import * as client from '../api/client.js'
import ErrorBanner from './ErrorBanner.jsx'

export default function ApprovalCard({ threadId, pendingAction, onResolved, disabled = false }) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(pendingAction.body)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function decide(decision) {
    if (busy || disabled || (decision === 'edit' && !draft.trim())) return
    setBusy(true)
    setError('')
    try {
      const payload = decision === 'edit' ? { decision, body: draft.trim() } : { decision }
      const result = await client.resume(threadId, payload)
      await onResolved(result)
    } catch (failure) {
      setError(failure.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section aria-labelledby="approval-title" className="panel border-amber-300 bg-amber-50/60">
      <p className="eyebrow text-amber-800">Your approval is needed</p>
      <h2 id="approval-title" className="section-title mt-2">Review the supplier message</h2>
      <dl className="my-4 grid gap-2 text-sm sm:grid-cols-2">
        <div><dt className="muted">Recipient GSTIN</dt><dd className="break-all font-mono">{pendingAction.to_gstin}</dd></div>
        <div><dt className="muted">Invoice</dt><dd className="font-medium">{pendingAction.invoice_no}</dd></div>
      </dl>
      {editing ? (
        <div>
          <label htmlFor="approval-draft" className="mb-2 block text-sm font-semibold">Edit draft</label>
          <textarea id="approval-draft" className="field min-h-32" maxLength={400} value={draft}
            onChange={(event) => setDraft(event.target.value.slice(0, 400))} disabled={busy || disabled} autoFocus />
          <p className="mt-1 text-right text-xs text-stone-600" aria-live="polite">{draft.length} / 400</p>
        </div>
      ) : <p className="whitespace-pre-wrap rounded-xl border border-amber-200 bg-white p-4 text-sm leading-7">{pendingAction.body}</p>}
      <div className="mt-4"><ErrorBanner message={error} /></div>
      <div className="mt-4 flex flex-wrap gap-2" aria-busy={busy}>
        {editing ? <>
          <button type="button" className="button" disabled={busy || disabled || !draft.trim()} onClick={() => decide('edit')}>Save</button>
          <button type="button" className="button-secondary" disabled={busy || disabled} onClick={() => setEditing(false)}>Cancel edit</button>
        </> : <>
          <button type="button" className="button" disabled={busy || disabled} onClick={() => decide('approve')}>Approve</button>
          <button type="button" className="button-secondary" disabled={busy || disabled} onClick={() => setEditing(true)}>Edit</button>
        </>}
        <button type="button" className="button-secondary text-red-800" disabled={busy || disabled} onClick={() => decide('reject')}>Reject</button>
      </div>
      <p className="mt-3 text-xs text-stone-600">Approval saves this draft to the demo outbox.</p>
    </section>
  )
}
