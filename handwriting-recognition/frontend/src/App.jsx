import { useCallback, useEffect, useRef, useState } from 'react'
import Footer from './components/Footer.jsx'
import Header from './components/Header.jsx'
import Hero from './components/Hero.jsx'
import OutputPanel from './components/OutputPanel.jsx'
import Uploader from './components/Uploader.jsx'
import { DEFAULT_LIMITS, fetchConfig, recognizeImage, validateFile } from './lib/api.js'

export default function App() {
  const [limits, setLimits] = useState(DEFAULT_LIMITS)
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [text, setText] = useState('')
  const [copied, setCopied] = useState(false)
  const inputRef = useRef(null)
  const previewUrlRef = useRef(null)

  useEffect(() => {
    let active = true
    fetchConfig().then((config) => {
      if (active) setLimits(config)
    })
    return () => {
      active = false
    }
  }, [])

  useEffect(
    () => () => {
      if (previewUrlRef.current && typeof URL.revokeObjectURL === 'function') {
        URL.revokeObjectURL(previewUrlRef.current)
      }
    },
    [],
  )

  const clear = useCallback(() => {
    if (previewUrlRef.current && typeof URL.revokeObjectURL === 'function') {
      URL.revokeObjectURL(previewUrlRef.current)
    }
    previewUrlRef.current = null
    if (inputRef.current) inputRef.current.value = ''
    setFile(null)
    setPreview(null)
    setError('')
    setResult(null)
    setText('')
    setCopied(false)
  }, [])

  const acceptFile = useCallback(
    (candidate) => {
      const problem = validateFile(candidate, limits)
      if (problem) {
        setError(problem)
        return
      }
      if (previewUrlRef.current && typeof URL.revokeObjectURL === 'function') {
        URL.revokeObjectURL(previewUrlRef.current)
      }
      const url = typeof URL.createObjectURL === 'function' ? URL.createObjectURL(candidate) : null
      previewUrlRef.current = url
      setPreview(url)
      setFile(candidate)
      setError('')
      setResult(null)
      setText('')
      setCopied(false)
    },
    [limits],
  )

  const handleImageLoad = (event) => {
    const width = event.target.naturalWidth
    const height = event.target.naturalHeight
    if (
      width < limits.min_width_px ||
      width > limits.max_width_px ||
      height < limits.min_height_px ||
      height > limits.max_height_px
    ) {
      setError('Image dimensions are outside the supported range.')
      clear()
    }
  }

  const handleRecognize = async () => {
    if (!file || loading) return
    setLoading(true)
    setError('')
    try {
      const payload = await recognizeImage(file)
      setText(payload.text)
      setResult({ requestId: payload.request_id, modelId: payload.model_id })
      setCopied(false)
    } catch (cause) {
      setError(cause.message || 'Recognition could not be completed.')
    } finally {
      setLoading(false)
    }
  }

  const handleCopy = async () => {
    if (!text) return
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text)
      } else {
        const helper = document.createElement('textarea')
        helper.value = text
        document.body.appendChild(helper)
        helper.select()
        document.execCommand('copy')
        helper.remove()
      }
      setCopied(true)
    } catch {
      setError('Copy failed. Select the text and copy it manually.')
    }
  }

  const handleDownload = () => {
    if (!text || typeof URL.createObjectURL !== 'function') return
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'pen2pixel-text.txt'
    document.body.appendChild(link)
    link.click()
    link.remove()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="app-shell">
      <Header />
      <main>
        <Hero onUploadClick={() => document.getElementById('file-input')?.click()} />
        <Uploader
          file={file}
          preview={preview}
          error={error}
          loading={loading}
          limits={limits}
          onFile={acceptFile}
          onRecognize={handleRecognize}
          onImageLoad={handleImageLoad}
          inputRef={inputRef}
        />
        <OutputPanel
          text={text}
          result={result}
          copied={copied}
          onTextChange={setText}
          onCopy={handleCopy}
          onDownload={handleDownload}
          onClear={clear}
        />
      </main>
      <Footer />
    </div>
  )
}
