# Pen2Pixel Frontend

## Stack and decision

React 19 + Vite 8 + Vitest. This supersedes decision D-12 (plain HTML/CSS/JS) because the project owner explicitly specified React.Js for the product frontend. See `docs/DECISIONS.md` D-22.

## Structure

```text
frontend/
├── index.html
├── vite.config.js          dev proxy + Vitest config
├── package.json            pinned dependencies
└── src/
    ├── main.jsx
    ├── App.jsx             state and workflow orchestration
    ├── styles.css          reusable classes + responsive rules
    ├── components/
    │   ├── Header.jsx
    │   ├── Hero.jsx
    │   ├── Uploader.jsx
    │   └── OutputPanel.jsx
    ├── lib/
    │   ├── api.js          /config + /predict integration
    │   └── format.js
    └── App.test.jsx
```

## Product flow

Header → Hero → Recognition workspace → Output workspace → Footer.

1. Upload via button or drag-and-drop.
2. Preview and file metadata are shown.
3. "Start recognition" posts the file to `POST /predict`.
4. Genuine backend text appears in an editable textarea.
5. Copy to clipboard or download as UTF-8 TXT.
6. Clear resets the entire workspace.

No sample or fabricated prediction is ever displayed. If the backend is unavailable, the UI shows a meaningful message.

## Validation and accessibility

- Client-side type/size checks use limits from `GET /config` (with safe defaults).
- Decoded image dimensions are checked when the preview loads.
- Server-side validation remains authoritative.
- Semantic sections, labelled controls, `role="alert"`, keyboard-operable buttons, visible focus styles and a responsive single-column mobile layout.

## Run and test

```powershell
cd handwriting-recognition\frontend
npm install
npm test
npm run build
```

For development with the API running on port 8000:

```powershell
npm run dev
```

Vite proxies `/predict`, `/config`, `/health` and `/model-info` to the backend.

For production, FastAPI serves `frontend/dist` at `/` when the bundle exists; API routes still take precedence.

## Verified results

- `npm test`: **10 passed**.
- `npm run build`: successful (228 kB JS / 4.5 kB CSS).
- Real uvicorn check: `/` returned HTTP 200 with title `Pen2Pixel - Handwriting to editable text`; `/health` returned `ok`; `/config` returned the configured upload limit.
- Python suite with backend/frontend integration tests: **52 passed**.

## Limitations

The selected model checkpoint is effectively untrained, so the UI correctly displays poor output when it occurs. Writer-independent evaluation remains unverifiable for the HF mirror. No authentication was added.
