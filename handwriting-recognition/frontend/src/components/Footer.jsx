export default function Footer() {
  return (
    <footer className="site-footer">
      <div className="container footer-inner">
        <p>Pen2Pixel — research prototype for handwritten text-line recognition.</p>
        <p className="footer-meta">
          Built with React, FastAPI, PyTorch and OpenCV. Model trained as a supporting MNIST experiment;
          line recognition uses IAM-derived data. See the repository documentation for licensing notes.
        </p>
        <nav className="footer-links" aria-label="Project links">
          <a href="/docs">API documentation</a>
          <a href="https://github.com/Likith-java/Pen2Pixel">Source</a>
          <a href="https://www.iapr-tc11.org/mediawiki/index.php/IAM_Handwriting_Database_-_Database_v3.0">IAM database</a>
        </nav>
      </div>
    </footer>
  )
}
