/// <reference types="vite/client" />

interface ImportMetaEnv {
  // The backend's address when the page is hosted apart from it, e.g.
  // https://<workspace>--detectivia-server-web.modal.run. Unset: /api (the dev proxy).
  readonly VITE_API_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
