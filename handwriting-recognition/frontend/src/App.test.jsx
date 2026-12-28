import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { readFileSync } from 'node:fs'
import App from './App.jsx'

const pngFile = () => new File([new Uint8Array([1, 2, 3])], 'line.png', { type: 'image/png' })

const successPayload = {
  success: true,
  text: 'HELLO WORLD',
  request_id: 'request-1',
  model_id: 'model-1',
  metadata: {
    elapsed_ms: 1,
    preprocessing_ms: 0.5,
    inference_ms: 0.4,
    model_loading_ms: 0.1,
    request_id: 'request-1',
    warnings: [],
  },
}

beforeEach(() => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (url) => {
      if (url === '/config') {
        return {
          ok: true,
          json: async () => ({
            max_bytes: 10 * 1024 * 1024,
            allowed_mime_types: ['image/png', 'image/jpeg'],
            min_width_px: 64,
            max_width_px: 4096,
            min_height_px: 16,
            max_height_px: 1024,
          }),
        }
      }
      if (url === '/predict') return { ok: true, json: async () => successPayload }
      throw new Error(`unexpected URL ${url}`)
    }),
  )
  URL.createObjectURL = vi.fn(() => 'blob:preview')
  URL.revokeObjectURL = vi.fn()
  Object.defineProperty(navigator, 'clipboard', {
    value: { writeText: vi.fn() },
    configurable: true,
  })
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('Pen2Pixel frontend', () => {
  it('renders product messaging and an honest empty state', () => {
    render(<App />)
    expect(screen.getByText(/Transform handwritten text into editable digital text/i)).toBeTruthy()
    expect(screen.getByText('No recognized text yet.')).toBeTruthy()
  })

  it('accepts a valid image upload and shows preview and file info', async () => {
    render(<App />)
    fireEvent.change(screen.getByLabelText(/browse files/i), { target: { files: [pngFile()] } })
    expect(await screen.findByAltText('Preview of the uploaded handwriting')).toBeTruthy()
    expect(screen.getByText('line.png')).toBeTruthy()
    expect(screen.getByRole('button', { name: /start recognition/i }).disabled).toBe(false)
  })

  it('rejects an invalid file type', () => {
    render(<App />)
    const invalid = new File(['x'], 'notes.pdf', { type: 'application/pdf' })
    fireEvent.change(screen.getByLabelText(/browse files/i), { target: { files: [invalid] } })
    expect(screen.getByRole('alert').textContent).toMatch(/PNG and JPEG/)
  })

  it('handles drag and drop uploads', async () => {
    render(<App />)
    fireEvent.drop(screen.getByTestId('dropzone'), {
      dataTransfer: { files: [pngFile()] },
    })
    expect(await screen.findByText('line.png')).toBeTruthy()
  })

  it('shows genuine API output in an editable field', async () => {
    render(<App />)
    fireEvent.change(screen.getByLabelText(/browse files/i), { target: { files: [pngFile()] } })
    fireEvent.click(screen.getByRole('button', { name: /start recognition/i }))
    const output = await screen.findByLabelText(/Recognized text, editable/i)
    await waitFor(() => expect(output.value).toBe('HELLO WORLD'))
  })

  it('shows an error and no fabricated output when the API fails', async () => {
    fetch.mockImplementation(async (url) => {
      if (url === '/config') return { ok: true, json: async () => ({}) }
      return { ok: false, json: async () => ({ success: false, error: { message: 'Model unavailable' } }) }
    })
    render(<App />)
    fireEvent.change(screen.getByLabelText(/browse files/i), { target: { files: [pngFile()] } })
    fireEvent.click(screen.getByRole('button', { name: /start recognition/i }))
    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toMatch(/Model unavailable/)
    expect(screen.queryByLabelText(/Recognized text, editable/i)).toBeNull()
  })

  it('includes the HTTP status when the backend returns a non-JSON error', async () => {
    fetch.mockImplementation(async (url) => {
      if (url === '/config') return { ok: false }
      return { ok: false, status: 500, json: async () => { throw new Error('not json') } }
    })
    render(<App />)
    fireEvent.change(screen.getByLabelText(/browse files/i), { target: { files: [pngFile()] } })
    fireEvent.click(screen.getByRole('button', { name: /start recognition/i }))
    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toMatch(/HTTP 500/)
  })

  it('reports an unavailable backend clearly', async () => {
    fetch.mockImplementation(async (url) => {
      if (url === '/config') return { ok: true, json: async () => ({}) }
      throw new Error('network down')
    })
    render(<App />)
    fireEvent.change(screen.getByLabelText(/browse files/i), { target: { files: [pngFile()] } })
    fireEvent.click(screen.getByRole('button', { name: /start recognition/i }))
    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toMatch(/Backend is unavailable/)
  })

  it('allows editing, copying and downloading the recognized text', async () => {
    render(<App />)
    fireEvent.change(screen.getByLabelText(/browse files/i), { target: { files: [pngFile()] } })
    fireEvent.click(screen.getByRole('button', { name: /start recognition/i }))
    const output = await screen.findByLabelText(/Recognized text, editable/i)
    await waitFor(() => expect(output.value).toBe('HELLO WORLD'))
    fireEvent.change(output, { target: { value: 'EDITED TEXT' } })
    expect(output.value).toBe('EDITED TEXT')

    fireEvent.click(screen.getByRole('button', { name: /copy text/i }))
    await waitFor(() => expect(navigator.clipboard.writeText).toHaveBeenCalledWith('EDITED TEXT'))

    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    fireEvent.click(screen.getByRole('button', { name: /download txt/i }))
    expect(URL.createObjectURL).toHaveBeenCalled()
    expect(click).toHaveBeenCalled()
  })

  it('clears the workspace', async () => {
    render(<App />)
    fireEvent.change(screen.getByLabelText(/browse files/i), { target: { files: [pngFile()] } })
    fireEvent.click(screen.getByRole('button', { name: /start recognition/i }))
    await screen.findByLabelText(/Recognized text, editable/i)
    fireEvent.click(screen.getByRole('button', { name: /clear/i }))
    expect(screen.getByText('No recognized text yet.')).toBeTruthy()
  })

  it('includes a responsive layout rule', () => {
    const css = readFileSync('src/styles.css', 'utf8')
    expect(css).toMatch(/@media \(max-width:\s*760px\)/)
  })
})
