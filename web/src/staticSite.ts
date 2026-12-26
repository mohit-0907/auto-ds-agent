// The GitHub Pages build (`VITE_STATIC=1 npm run build`): the same app with no server.
// scripts/export_static.py saved the real API's replies for the showcase runs as JSON
// files under data/, and this maps each API path to its file. Nothing is computed here:
// the browser still only displays what the server produced (invariant 9).

/** True in the static build. A function, so tests can switch it with vi.stubEnv. */
export function isStaticSite(): boolean {
  return import.meta.env.VITE_STATIC === '1'
}

/** The saved file for an API path, relative to the page; null for anything not saved. */
export function staticPath(apiPath: string): string | null {
  if (apiPath === '/api/info') return 'data/info.json'
  if (apiPath === '/api/samples') return 'data/samples.json'
  if (apiPath === '/api/runs') return 'data/runs.json'
  const file = apiPath.match(/^\/api\/runs\/([^/]+)\/files\/([^/]+)$/)
  if (file) return `data/files/${file[1]}/${file[2]}`
  const run = apiPath.match(/^\/api\/runs\/([^/]+)$/)
  if (run) return `data/runs/${run[1]}.json`
  return null // e.g. /events: a static site has no live stream
}
