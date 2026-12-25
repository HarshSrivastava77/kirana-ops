const labels = {
  supervisor: 'Coordinator', extractor: 'Invoice reader', reconciler: 'Ledger check',
  gst_qa: 'GST guidance', comms: 'Message draft', approval_gate: 'Approval',
  execute_action: 'Outbox', finalize: 'Complete', FINISH: 'Complete',
}

export default function AgentTrace({ events }) {
  return (
    <section className="panel" aria-labelledby="trace-title">
      <p className="eyebrow">Behind each answer</p>
      <h2 id="trace-title" className="section-title mt-2">Agent activity</h2>
      {!events.length && <p className="muted mt-4 text-sm leading-6">Upload invoices or ask a question to see the steps here.</p>}
      <ol aria-label="Agent events" className="mt-5 space-y-0">
        {events.map((event, index) => (
          <li key={index} className="relative ml-1 border-l border-stone-200 pb-6 pl-5 last:border-transparent last:pb-0">
            <span aria-hidden="true" className={`absolute -left-[5px] top-1 h-2.5 w-2.5 rounded-full ${event.type === 'interrupt' ? 'bg-amber-500' : 'bg-emerald-700'}`} />
            <p className="text-sm font-semibold">{labels[event.node] || event.node}</p>
            <p className="mt-1 text-sm leading-6 text-stone-700">{labels[event.summary] || event.summary}</p>
            {event.reason && <p className="mt-1 text-xs leading-5 text-stone-500">{event.reason}</p>}
          </li>
        ))}
      </ol>
    </section>
  )
}
