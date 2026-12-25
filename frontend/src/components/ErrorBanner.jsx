export default function ErrorBanner({ message, onDismiss }) {
  if (!message) return null
  return (
    <div role="alert" className="flex items-start justify-between gap-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-900">
      <p>{message}</p>
      {onDismiss && <button type="button" onClick={onDismiss} aria-label="Dismiss error" className="font-semibold underline">Dismiss</button>}
    </div>
  )
}
