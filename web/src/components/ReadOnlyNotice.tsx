// Shown instead of the upload form on the read-only demo (AUTODS_READ_ONLY on the server).
// The server refuses new runs there anyway (403); this just says so before anyone tries.

import { Eye } from 'lucide-react'

export const REPO_URL = 'https://github.com/mohit-0907/auto-ds-agent'

interface Props {
  message: string // the server's own wording, from GET /api/info
}

export function ReadOnlyNotice({ message }: Props) {
  return (
    <section aria-label="Read-only demo" className="flex items-start gap-5 rounded-[28px] bg-card p-7 shadow-card">
      <span className="flex h-12 w-12 flex-none items-center justify-center rounded-full bg-accent-bg text-accent-fg">
        <Eye size={22} strokeWidth={2.5} aria-hidden="true" />
      </span>
      <div className="flex min-w-0 flex-col gap-3">
        <span className="text-[11px] font-semibold tracking-[0.08em] text-accent-fg uppercase">Read-only demo</span>
        <p className="m-0 max-w-[60ch] text-pretty">{message}</p>
        <p className="m-0 max-w-[60ch] text-muted text-pretty">
          Open a run from the list (the menu button on small screens): each one has its
          recommendation, the report, every step the agent took and the feature code it wrote.
        </p>
        <pre className="m-0 overflow-x-auto rounded-2xl bg-code p-4 font-mono text-[13px]">
          {`git clone ${REPO_URL}\ncd auto-ds-agent && docker build -t autods .\ndocker run --rm -p 127.0.0.1:8000:8000 \\\n  --env-file .env autods`}
        </pre>
        <a className="w-fit font-medium text-accent-fg underline" href={REPO_URL} target="_blank" rel="noopener noreferrer">
          Source code and README on GitHub
        </a>
      </div>
    </section>
  )
}
