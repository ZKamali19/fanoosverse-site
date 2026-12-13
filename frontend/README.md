# Frontend (`frontend/`)

Static chat page for Fanoos: `index.html`, `style.css`, `app.js`.
No build step and no dependencies, so it can be copied as-is to the Nginx
folder. It talks to the chat API under `/api` (see `core/api/README.md`).

- Right-to-left, responsive layout for phones and desktops, light and dark theme.
- Loading indicator, error message with a retry button, example questions.
- Every answer shows its sources (the ads it is based on) in an expandable list.
- The session id is kept in the browser (`localStorage`); "New chat" starts over.
- To call an API on another origin, define `window.FANOOS_API_BASE` before
  `app.js` and set `API_CORS_ORIGINS` on the API.

Quick local run: `uvicorn core.api.asgi:app --port 8000` (from the repository
root) and open `http://127.0.0.1:8000`.
