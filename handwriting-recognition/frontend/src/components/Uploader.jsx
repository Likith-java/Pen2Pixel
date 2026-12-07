import { formatBytes } from '../lib/format.js'

export default function Uploader({
  file,
  preview,
  error,
  loading,
  limits,
  onFile,
  onRecognize,
  onImageLoad,
  inputRef,
}) {
  const handleDrop = (event) => {
    event.preventDefault()
    const dropped = event.dataTransfer?.files?.[0]
    if (dropped) onFile(dropped)
  }

  return (
    <section className="workspace container" id="upload" aria-labelledby="upload-title">
      <div className="section-heading">
        <h2 id="upload-title">Recognition workspace</h2>
        <p>Drop a text-line image or choose a file. PNG and JPEG are supported.</p>
      </div>

      <div className="workspace-grid">
        <div
          className="dropzone"
          onDragOver={(event) => event.preventDefault()}
          onDrop={handleDrop}
          data-testid="dropzone"
        >
          <label className="dropzone-label" htmlFor="file-input">
            Drag an image here, or <span className="link">browse files</span>
          </label>
          <input
            ref={inputRef}
            id="file-input"
            className="visually-hidden"
            type="file"
            accept="image/png,image/jpeg"
            onChange={(event) => {
              const selected = event.target.files?.[0]
              if (selected) onFile(selected)
            }}
          />
          <p className="hint">Maximum {formatBytes(limits.max_bytes)} per image.</p>
        </div>

        <div className="preview-panel">
          {preview ? (
            <img
              className="preview-image"
              src={preview}
              alt="Preview of the uploaded handwriting"
              onLoad={onImageLoad}
            />
          ) : (
            <div className="empty-state">No image selected yet.</div>
          )}
          {file && (
            <dl className="file-info">
              <dt>File</dt><dd>{file.name}</dd>
              <dt>Size</dt><dd>{formatBytes(file.size)}</dd>
              <dt>Type</dt><dd>{file.type}</dd>
            </dl>
          )}
          <button
            type="button"
            className="button button-primary button-wide"
            onClick={onRecognize}
            disabled={!file || loading}
          >
            {loading ? 'Recognizing…' : 'Start recognition'}
          </button>
          {error && <p className="error-message" role="alert">{error}</p>}
        </div>
      </div>
    </section>
  )
}
