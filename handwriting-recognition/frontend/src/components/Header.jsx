export default function Header() {
  return (
    <header className="site-header">
      <div className="container header-inner">
        <a className="brand" href="#top" aria-label="Pen2Pixel home">
          <span className="brand-mark" aria-hidden="true">P2P</span>
          <span>Pen2Pixel</span>
        </a>
        <nav className="site-nav" aria-label="Primary navigation">
          <a href="#upload">Workspace</a>
          <a href="#output">Result</a>
          <a href="/docs">API</a>
        </nav>
      </div>
    </header>
  )
}
