export default function OutputPanel({ text, result, copied, onTextChange, onCopy, onDownload, onClear }) {
  return (
    <section className="workspace container" id="output" aria-labelledby="output-title">
      <div className="section-heading">
        <h2 id="output-title">Recognized text</h2>
        <p>Review and edit the result before copying or downloading.</p>
      </div>

      <div className="output-panel">
        {result ? (
          <>
            <label className="field-label" htmlFor="result-text">Editable transcription</label>
            <textarea
              id="result-text"
              className="text-output"
              value={text}
              onChange={(event) => onTextChange(event.target.value)}
              rows={8}
              aria-label="Recognized text, editable"
            />
            <div className="output-actions">
              <button type="button" className="button button-primary" onClick={onCopy}>
                {copied ? 'Copied' : 'Copy text'}
              </button>
              <button type="button" className="button" onClick={onDownload}>Download TXT</button>
              <button type="button" className="button button-quiet" onClick={onClear}>Clear</button>
            </div>
            <p className="result-meta">
              Request <code>{result.requestId}</code> · Model <code>{result.modelId}</code>
            </p>
          </>
        ) : (
          <div className="empty-state empty-state-large">
            <p>No recognized text yet.</p>
            <p className="hint">Upload an image and start recognition to see results here.</p>
          </div>
        )}
      </div>
    </section>
  )
}
