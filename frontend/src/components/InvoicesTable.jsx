const rupees = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR' })
const date = new Intl.DateTimeFormat('en-IN', { day: '2-digit', month: 'short', year: 'numeric', timeZone: 'UTC' })

export default function InvoicesTable({ invoices }) {
  return (
    <section className="panel min-w-0" aria-labelledby="invoices-title">
      <h2 id="invoices-title" className="section-title">Extracted invoices <span className="muted text-sm font-normal">({invoices.length})</span></h2>
      {!invoices.length ? <p className="muted mt-3 text-sm">Invoice details appear here after extraction.</p> : (
        <div className="mt-4 overflow-x-auto" tabIndex={0} role="region" aria-label="Extracted invoice details">
          <table><thead><tr>{['Invoice', 'Supplier', 'Date', 'Taxable', 'Tax', 'Total'].map((label) => <th key={label} scope="col">{label}</th>)}</tr></thead>
            <tbody>{invoices.map((invoice, index) => <tr key={`${invoice.invoice_no}-${index}`}>
              <th scope="row" className="font-mono">{invoice.invoice_no}</th>
              <td>{invoice.supplier_name}</td>
              <td className="whitespace-nowrap">{date.format(new Date(`${invoice.invoice_date}T00:00:00Z`))}</td>
              <td className="money">{rupees.format(invoice.taxable_total)}</td>
              <td className="money">{rupees.format(Number(invoice.cgst) + Number(invoice.sgst) + Number(invoice.igst))}</td>
              <td className="money font-semibold">{rupees.format(invoice.grand_total)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      )}
    </section>
  )
}
