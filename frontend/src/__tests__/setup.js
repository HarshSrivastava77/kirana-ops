import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, vi } from 'vitest'

beforeEach(() => {
  sessionStorage.clear()
  window.history.replaceState({}, '', '/')
  vi.stubGlobal('fetch', vi.fn(() => {
    throw new Error('Unexpected network request')
  }))
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})
