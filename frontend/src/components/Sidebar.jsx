import { useState } from 'react'

const samples = ['INV-1001.pdf', 'INV-1004.pdf', 'INV-1009.pdf']
const prompts = [
  'Check my invoices against the ledger.',
  'What GST rate applies to tea?',
  'In invoices ka GST check karo.',
  'Supplier ke liye message draft karo.',
]

export default function Sidebar({ onNew, onResume, onPrompt, disabled, threadId }) {
  const [resumeId, setResumeId] = useState('')
  return (
    <section className="panel" aria-label="Conversation tools">
      <button type="button" className="button w-full" disabled={disabled} onClick={onNew}>+ New conversation</button>
      {threadId && <p className="mt-3 break-all font-mono text-[11px] text-stone-500">Thread: {threadId}</p>}
      <form className="mt-5" onSubmit={(event) => {
        event.preventDefault()
        if (resumeId.trim()) void onResume(resumeId.trim())
      }}>
        <label htmlFor="resume-thread" className="mb-2 block text-sm font-semibold">Resume a conversation</label>
        <input id="resume-thread" className="field text-xs" placeholder="Paste a thread id" value={resumeId}
          onChange={(event) => setResumeId(event.target.value)} disabled={disabled} maxLength={100} />
        <button type="submit" className="button-secondary mt-2 w-full" disabled={disabled || !resumeId.trim()}>Resume</button>
      </form>
      <div className="mt-7 border-t border-stone-100 pt-5">
        <h2 className="eyebrow">Try the sample invoices</h2>
        <p className="muted mt-2 text-xs leading-5">Download these, then add them to your conversation.</p>
        <ul className="mt-3 space-y-2">
          {samples.map((name) => <li key={name}><a href={`${import.meta.env.BASE_URL}samples/${name}`} download className="inline-flex items-center gap-2 text-sm font-medium text-emerald-800 underline decoration-emerald-200 underline-offset-4"><span aria-hidden="true">↓</span>{name}</a></li>)}
        </ul>
      </div>
      <div className="mt-7 border-t border-stone-100 pt-5">
        <h2 className="eyebrow">A few things to ask</h2>
        <div className="mt-3 space-y-2">{prompts.map((prompt) => <button key={prompt} type="button" disabled={disabled} onClick={() => onPrompt(prompt)}
          className="block w-full rounded-lg border border-stone-200 px-3 py-2 text-left text-xs leading-5 text-stone-700 transition hover:border-emerald-600 hover:bg-emerald-50">{prompt}</button>)}</div>
      </div>
      <p className="mt-6 border-t border-stone-100 pt-4 text-xs leading-5 text-stone-500">Demo: approved messages are saved to an outbox, not sent</p>
    </section>
  )
}
