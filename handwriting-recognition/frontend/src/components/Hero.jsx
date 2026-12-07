export default function Hero({ onUploadClick }) {
  return (
    <section className="hero container" id="top">
      <p className="eyebrow">Handwriting recognition</p>
      <h1>Transform handwritten text into editable digital text.</h1>
      <p className="hero-description">
        Upload a line of handwritten English. Pen2Pixel preprocesses the image and runs a
        CNN-BiLSTM-CTC model to produce text you can edit, copy and download.
      </p>
      <button type="button" className="button button-primary" onClick={onUploadClick}>
        Upload a handwriting image
      </button>
    </section>
  )
}
