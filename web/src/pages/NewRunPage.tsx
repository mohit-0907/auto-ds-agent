// URL "/": the upload form beside "What the agent does". On success, open the new run.
// On the read-only demo the form is replaced by a notice: the server would refuse anyway.

import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'
import { getInfo } from '../api'
import { NewRunForm } from '../components/NewRunForm'
import { PipelineAside } from '../components/PipelineAside'
import { ReadOnlyNotice } from '../components/ReadOnlyNotice'
import type { AppInfo } from '../types'

export function NewRunPage() {
  const navigate = useNavigate() // a function that changes the URL, like clicking a link
  // undefined while asking; if asking fails, behave like a normal server (the form shows,
  // and a read-only server would still refuse the run with its own message).
  const [info, setInfo] = useState<AppInfo | undefined>(undefined)

  useEffect(() => {
    let current = true // ignore a reply that arrives after the page was left
    getInfo()
      .then((reply) => current && setInfo(reply))
      .catch(() => current && setInfo({ read_only: false, read_only_message: null }))
    return () => {
      current = false
    }
  }, [])

  const readOnly = info?.read_only === true
  return (
    // Two columns that wrap: the aside drops below the form on narrow screens.
    <div className="flex max-w-[1080px] flex-wrap items-start gap-10 px-4 pt-10 pb-16 min-[760px]:px-9">
      <div className="min-w-0 flex-[1_1_420px]">
        <h1 className="mt-0 mb-2 font-display text-4xl font-normal tracking-[-0.015em]">
          {readOnly ? 'See the agent at work' : 'Start a new run'}
        </h1>
        <p className="mt-0 mb-7 max-w-[54ch] text-[15px] text-pretty text-muted">
          {readOnly ? 'Give it a table' : 'Upload a table'} and say what you want to predict. The
          agent profiles it, writes and repairs feature code, benchmarks six models and explains
          its pick.
        </p>
        {info === undefined ? null : readOnly ? (
          <ReadOnlyNotice message={info.read_only_message ?? ''} />
        ) : (
          <NewRunForm onStarted={(runId) => navigate(`/runs/${runId}`)} />
        )}
      </div>
      <PipelineAside />
    </div>
  )
}
