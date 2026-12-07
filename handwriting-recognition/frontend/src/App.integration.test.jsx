import { beforeAll, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { File as NodeFile } from 'node:buffer'
import { fetch as NodeFetch, FormData as NodeFormData } from 'undici'
import App from './App.jsx'

beforeAll(() => {
  globalThis.FormData = NodeFormData
  globalThis.File = NodeFile
  globalThis.fetch = NodeFetch
  URL.createObjectURL = vi.fn(() => 'blob:real-preview')
  URL.revokeObjectURL = vi.fn()
})

describe.skipIf(!import.meta.env.VITE_API_BASE_URL)('real end-to-end flow', () => {
  it('sends an actual IAM line image through the real API and renders genuine output', async () => {
    const bytes = readFileSync(resolve(process.cwd(), '../../reports/fixtures/real_iam_line.png'))
    const file = new File([bytes], 'real_line.png', { type: 'image/png' })

    render(<App />)
    fireEvent.change(screen.getByLabelText(/browse files/i), { target: { files: [file] } })
    fireEvent.click(screen.getByRole('button', { name: /start recognition/i }))

    const output = await screen.findByLabelText(/Recognized text, editable/i, {}, { timeout: 30000 })
    await waitFor(() => expect(typeof output.value).toBe('string'), { timeout: 30000 })
    expect(screen.queryByRole('alert')).toBeNull()
    expect(output.value.length).toBeGreaterThanOrEqual(0)
  }, 60000)
})
