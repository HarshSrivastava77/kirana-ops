import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import FileUpload from '../components/FileUpload.jsx'

it.each([
  [[new File(['text'], 'wrong.txt', { type: 'text/plain' })], /only PDF/i],
  [[new File(['x'.repeat(5 * 1024 * 1024 + 1)], 'big.pdf', { type: 'application/pdf' })], /5 MB/i],
  [Array.from({ length: 11 }, () => new File(['%PDF-'], 'invoice.pdf', {
    type: 'application/pdf',
  })), /10 files/i],
])('rejects invalid selections before upload', (files, message) => {
  const onUpload = vi.fn()
  render(<FileUpload onUpload={onUpload} />)
  fireEvent.change(screen.getByLabelText('Choose PDF invoices'), { target: { files } })
  expect(screen.getByRole('alert')).toHaveTextContent(message)
  expect(onUpload).not.toHaveBeenCalled()
})

it('lists files with sizes and uploads the selection', async () => {
  const onUpload = vi.fn().mockResolvedValue(true)
  render(<FileUpload onUpload={onUpload} />)
  const file = new File(['%PDF-'], 'tea.pdf', { type: 'application/pdf' })
  fireEvent.change(screen.getByLabelText('Choose PDF invoices'), { target: { files: [file] } })
  expect(screen.getByText(/tea.pdf/)).toBeInTheDocument()
  expect(screen.getByText(/0.0 KB/)).toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: /upload PDFs/i }))
  expect(onUpload).toHaveBeenCalledWith([file])
})
