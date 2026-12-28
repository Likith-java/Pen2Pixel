const API_BASE = import.meta.env?.VITE_API_BASE_URL ?? ''

const endpoint = (path) => `${API_BASE}${path}`

export const DEFAULT_LIMITS = {
  max_bytes: 10 * 1024 * 1024,
  allowed_mime_types: ['image/png', 'image/jpeg'],
  min_width_px: 64,
  max_width_px: 4096,
  min_height_px: 16,
  max_height_px: 1024,
}

export async function fetchConfig() {
  try {
    const response = await fetch(endpoint('/config'))
    if (!response.ok) return DEFAULT_LIMITS
    const data = await response.json()
    return { ...DEFAULT_LIMITS, ...data }
  } catch {
    return DEFAULT_LIMITS
  }
}

export function validateFile(file, limits = DEFAULT_LIMITS) {
  if (!file) return 'Choose an image to continue.'
  if (!limits.allowed_mime_types.includes(file.type)) {
    return 'Only PNG and JPEG images are supported.'
  }
  if (file.size === 0) return 'That file is empty.'
  if (file.size > limits.max_bytes) return 'That image is too large.'
  return null
}

export async function recognizeImage(file) {
  const form = new FormData()
  form.append('file', file)
  let response
  try {
    response = await fetch(endpoint('/predict'), { method: 'POST', body: form })
  } catch {
    throw new Error('Backend is unavailable. Start the API and try again.')
  }
  let payload = null
  try {
    payload = await response.json()
  } catch {
    if (!response.ok) {
      throw new Error(`Backend returned HTTP ${response.status}. Start the API and try again.`)
    }
    throw new Error('The server did not return a valid response.')
  }
  if (!response.ok || payload.success === false) {
    throw new Error(payload?.error?.message || 'Recognition could not be completed.')
  }
  return payload
}
