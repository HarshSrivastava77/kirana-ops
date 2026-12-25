export default function ChatPanel({ messages, draft, onDraftChange, onSend, loading, pending }) {
  async function send(event) {
    event?.preventDefault()
    if (loading || pending || !draft.trim()) return
    const sent = await onSend(draft.trim())
    if (sent) onDraftChange('')
  }

  return (
    <section className="panel" aria-labelledby="chat-title">
      <div className="flex items-center justify-between gap-3">
        <h2 id="chat-title" className="section-title">Your workspace</h2>
        <span className="rounded-full bg-stone-100 px-3 py-1 text-xs text-stone-600">English + Hinglish</span>
      </div>
      <div role="log" aria-label="Conversation" aria-live="polite" className="my-5 max-h-[32rem] min-h-40 space-y-4 overflow-y-auto pr-1">
        {!messages.length && <div className="rounded-xl border border-dashed border-stone-200 bg-stone-50/60 p-6">
          <p className="font-medium">A little less paperwork.</p>
          <p className="muted mt-2 text-sm leading-7">Add your sample invoices to check GST and ledger entries, or ask a GST question. Review every supplier message before it reaches the outbox.</p>
        </div>}
        {messages.map((message, index) => (
          <div key={index} className={`max-w-[95%] rounded-2xl px-4 py-3 sm:max-w-[88%] ${message.role === 'human' ? 'ml-auto bg-emerald-800 text-white' : 'bg-stone-100 text-stone-800'}`}>
            <p className={`mb-1 text-[11px] font-semibold uppercase tracking-wider ${message.role === 'human' ? 'text-emerald-100' : 'text-stone-500'}`}>{message.role === 'human' ? 'You' : 'KiranaOps'}</p>
            <p className="whitespace-pre-wrap break-words text-sm leading-7">{message.content}</p>
          </div>
        ))}
      </div>
      <form onSubmit={send}>
        <label htmlFor="message" className="mb-2 block text-sm font-semibold">Message</label>
        <textarea id="message" className="field min-h-24 resize-y" placeholder="Type in English or Hinglish..."
          value={draft} maxLength={1000} onChange={(event) => onDraftChange(event.target.value)} disabled={loading || pending}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault()
              if (!event.repeat) void send()
            }
          }} />
        <div className="mt-3 flex items-center justify-between gap-3">
          <p className="text-xs text-stone-500">{pending ? 'Review the pending draft to continue.' : 'Enter to send · Shift+Enter for a new line'} <span className="sr-only">{draft.length} of 1000 characters</span></p>
          <button className="button shrink-0" type="submit" disabled={loading || pending || !draft.trim()}>{loading ? 'Working...' : 'Send'}</button>
        </div>
      </form>
    </section>
  )
}
