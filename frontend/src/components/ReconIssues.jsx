const types = {
  missing_in_ledger: ['Missing in ledger', 'bg-amber-100 text-amber-900'],
  amount_mismatch: ['Amount mismatch', 'bg-rose-100 text-rose-900'],
  duplicate: ['Duplicate', 'bg-violet-100 text-violet-900'],
  wrong_tax_slab: ['Wrong tax slab', 'bg-orange-100 text-orange-900'],
  gstin_mismatch: ['GSTIN mismatch', 'bg-sky-100 text-sky-900'],
}

export default function ReconIssues({ issues }) {
  return (
    <section className="panel min-w-0" aria-labelledby="issues-title">
      <h2 id="issues-title" className="section-title">Ledger issues <span className="muted text-sm font-normal">({issues.length})</span></h2>
      {!issues.length ? <p className="muted mt-3 text-sm">Any discrepancies found during reconciliation appear here.</p> : (
        <div className="mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label="Reconciliation issue details">
          <table><thead><tr>{['Invoice', 'Issue', 'Expected', 'Found'].map((label) => <th key={label} scope="col">{label}</th>)}</tr></thead>
            <tbody>{issues.map((issue, index) => {
              const [label, colour] = types[issue.type] || [issue.type, 'bg-stone-100 text-stone-800']
              return <tr key={index}>
                <th scope="row" className="font-mono">{issue.invoice_no}</th>
                <td><span className={`inline-block whitespace-nowrap rounded-full px-2.5 py-1 text-xs font-semibold ${colour}`}>{label}</span><p className="mt-1 text-xs leading-5 text-stone-500">{issue.details}</p></td>
                <td className="break-words">{issue.expected}</td><td className="break-words">{issue.found}</td>
              </tr>
            })}</tbody>
          </table>
        </div>
      )}
    </section>
  )
}
