import { useState, useSyncExternalStore } from 'react'
import { getServerStatus, subscribeServerStatus } from './api/client.js'
import useThread from './hooks/useThread.js'
import AgentTrace from './components/AgentTrace.jsx'
import ApprovalCard from './components/ApprovalCard.jsx'
import ChatPanel from './components/ChatPanel.jsx'
import ErrorBanner from './components/ErrorBanner.jsx'
import FileUpload from './components/FileUpload.jsx'
import InvoicesTable from './components/InvoicesTable.jsx'
import ReconIssues from './components/ReconIssues.jsx'
import Sidebar from './components/Sidebar.jsx'

export default function App() {
  const thread = useThread()
  const [draft, setDraft] = useState('')
  const waking = useSyncExternalStore(subscribeServerStatus, getServerStatus)
  const disabled = thread.loading || waking

  return (
    <>
      <a href="#workspace" className="skip-link">Skip to workspace</a>
      <div role="region" aria-label="Demo notice" className="sticky top-0 z-40 border-b border-amber-300 bg-amber-100 px-5 py-2 text-center text-xs leading-6 text-amber-950">
        <span className="mr-2 rounded bg-amber-200 px-1.5 py-0.5 font-bold uppercase tracking-wide">Demo</span>
        Demo with synthetic invoices. Approved messages go to an outbox, nothing is sent.{' '}
        <a href="https://github.com/HarshSrivastava77/kirana-ops" target="_blank" rel="noreferrer" className="ml-1 font-semibold underline underline-offset-2">View repository ↗</a>
      </div>
      <header className="border-b border-stone-200 bg-white/80 px-5 py-5 sm:px-8">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <span aria-hidden="true" className="flex h-11 w-11 items-center justify-center rounded-xl bg-emerald-900 text-lg font-bold text-amber-100">K.</span>
            <div><h1 className="text-xl font-bold tracking-tight">KiranaOps</h1><p className="text-xs text-stone-500">GST invoice operations, made clearer.</p></div>
          </div>
          <span className="rounded-full border border-stone-200 bg-white px-3 py-1 text-xs text-stone-600">Built for your kirana, in your language</span>
        </div>
      </header>
      <div className="mx-auto max-w-7xl px-4 py-7 sm:px-8 lg:py-9">
        <div className="mb-6"><p className="eyebrow">From invoice to action</p><h2 className="mt-2 text-2xl font-semibold tracking-tight sm:text-3xl">Keep the books. Lose the busywork.</h2></div>
        {waking && <div role="status" className="mb-5 flex items-center gap-3 rounded-xl border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-950"><span className="h-4 w-4 animate-spin rounded-full border-2 border-emerald-200 border-t-emerald-800 motion-reduce:animate-none" aria-hidden="true" />Waking up the demo server...</div>}
        {thread.error && <div className="mb-5"><ErrorBanner message={thread.error} onDismiss={thread.clearError} /></div>}
        <div className="grid items-start gap-5 lg:grid-cols-[280px_minmax(0,1fr)] lg:gap-7">
          <aside className="order-2 space-y-5 lg:order-1">
            <Sidebar threadId={thread.threadId} disabled={disabled} onNew={async () => {
              if (await thread.newConversation()) setDraft('')
            }} onResume={thread.resumeThread} onPrompt={setDraft} />
            <AgentTrace events={thread.events} />
          </aside>
          <main id="workspace" tabIndex={-1} className="order-1 min-w-0 space-y-5 lg:order-2">
            <FileUpload onUpload={thread.upload} fileCount={thread.fileCount} disabled={disabled || Boolean(thread.pendingAction)} />
            <ChatPanel messages={thread.messages} draft={draft} onDraftChange={setDraft} onSend={thread.send} loading={disabled} pending={Boolean(thread.pendingAction)} />
            {thread.pendingAction && <ApprovalCard key={`${thread.threadId}:${thread.pendingAction.body}`} threadId={thread.threadId} pendingAction={thread.pendingAction} onResolved={thread.onResolved} disabled={disabled} />}
            <InvoicesTable invoices={thread.invoices} />
            <ReconIssues issues={thread.issues} />
          </main>
        </div>
        <footer className="mt-8 text-center text-xs text-stone-500">KiranaOps · Synthetic invoices. Human approval.</footer>
      </div>
    </>
  )
}
