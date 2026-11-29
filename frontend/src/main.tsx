import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import './App.css';
import App from './App';
import { getSessionToken } from './api/_auth';
import { AppErrorBoundary } from './components/AppErrorBoundary/AppErrorBoundary';
import { loadLocale, useI18n } from './i18n';

const rootElement = document.getElementById('root');
if (!rootElement) throw new Error('Root element not found');

// Bootstrap the session token before any mutating request can fire. The
// auth_guard middleware on the backend rejects mutations without the token,
// so doing this first means user actions never race the bootstrap.
//
// We don't fail the whole app if bootstrap fails — the user still sees the
// UI, and individual mutation errors will surface naturally. This keeps the
// dev-mode experience reasonable when the backend is being restarted.
getSessionToken().catch((err) => {
  console.error('[CodefyUI] Auth bootstrap failed:', err);
});

// Outside everything App mounts, so a render error anywhere in the app leaves
// the recovery screen (Reload, Download backup) instead of a blank page.
function render() {
  createRoot(rootElement!).render(
    <StrictMode>
      <AppErrorBoundary>
        <App />
      </AppErrorBoundary>
    </StrictMode>
  );
}

// Only English ships in the entry chunk. A page that starts in another
// language waits for that one chunk before the first render, so it never
// paints English (or raw keys) and then flips. If the chunk cannot load, the
// app still renders, in English, and says so: the active locale (and with it
// `<html lang>`) becomes English, while the saved choice stays for the next
// load to try again.
loadLocale(useI18n.getState().locale).catch((err) => {
  console.error('[CodefyUI] Could not load the saved language, showing English:', err);
  useI18n.setState({ locale: 'en' });
}).finally(render);
