import { useRef, useState } from 'react'
import ErrorBanner from './ErrorBanner.jsx'

export default function FileUpload({ onUpload, disabled = false, fileCount = 0 }) {
  const [files, setFiles] = useState([])
  const [error, setError] = useState('')
  const picker = useRef(null)

  function choose(event) {
    const selected = Array.from(event.target.files || [])
    setFiles([])
    setError('')
    if (selected.length + fileCount > 10) {
      setError('Choose up to 10 files per conversation.')
    } else if (selected.some((file) => !/\.pdf$/i.test(file.name) || (file.type && file.type !== 'application/pdf'))) {
      setError('Only PDF files are supported.')
    } else if (selected.some((file) => file.size > 5 * 1024 * 1024)) {
      setError('Choose PDF files up to 5 MB each.')
    } else {
      setFiles(selected)
    }
  }

  async function upload() {
    if (!files.length || disabled) return
    try {
      const done = await onUpload(files)
      if (done !== false) {
        setFiles([])
        if (picker.current) picker.current.value = ''
      }
    } catch (failure) {
      setError(failure.message)
    }
  }

  return (
    <section className="panel" aria-labelledby="upload-title">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 id="upload-title" className="section-title">Add invoices</h2>
          <p className="muted mt-1 text-sm">PDF only · 5 MB each · {fileCount} / 10 uploaded</p>
        </div>
        <span className="rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-800">Start with a sample</span>
      </div>
      <label htmlFor="invoice-files" className="mt-4 mb-2 block text-sm font-semibold">Choose PDF invoices</label>
      <input ref={picker} id="invoice-files" type="file" accept="application/pdf" multiple disabled={disabled}
        onChange={choose} className="field file:mr-4 file:cursor-pointer file:rounded-md file:border-0 file:bg-stone-100 file:px-3 file:py-1 file:text-sm file:font-medium" />
      {files.length > 0 && <ul className="mt-3 space-y-1 text-sm text-stone-600" aria-label="Selected files">
        {files.map((file, index) => <li key={index} className="flex flex-wrap justify-between gap-2"><span className="break-all">{file.name}</span><span>{(file.size / 1024).toFixed(1)} KB</span></li>)}
      </ul>}
      {error && <div className="mt-3"><ErrorBanner message={error} /></div>}
      <button type="button" className="button-secondary mt-4" disabled={disabled || !files.length} onClick={upload}>Upload PDFs</button>
    </section>
  )
}
