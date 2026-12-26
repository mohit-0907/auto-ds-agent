// The GitHub Pages build: API paths map to saved JSON files, and nothing needs a server.

import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiError, fileUrl, getRun, listRuns, startRun } from './api'
import { useRunEvents } from './hooks/useRunEvents'
import { isStaticSite, staticPath } from './staticSite'
import { stageEvent } from './test/events'
import { FakeEventSource } from './test/fakeEventSource'
import { fakeFetch } from './test/fakeFetch'

describe('staticPath', () => {
  it.each([
    ['/api/info', 'data/info.json'],
    ['/api/samples', 'data/samples.json'],
    ['/api/runs', 'data/runs.json'],
    ['/api/runs/20261226_182942_penguins', 'data/runs/20261226_182942_penguins.json'],
    ['/api/runs/r1/files/report.md', 'data/files/r1/report.md'],
  ])('maps %s to %s', (api, file) => {
    expect(staticPath(api)).toBe(file)
  })

  it('has no file for the live stream or unknown paths', () => {
    expect(staticPath('/api/runs/r1/events')).toBeNull()
    expect(staticPath('/api/health')).toBeNull()
    expect(staticPath('/api/runs/r1/files/../../x')).toBeNull()
  })
})

describe('the normal build', () => {
  it('is not static and calls the API', async () => {
    const fetchMock = fakeFetch({ 'GET /api/runs': { status: 200, body: [] } })
    expect(isStaticSite()).toBe(false)
    await listRuns()
    expect(fetchMock).toHaveBeenCalledWith('/api/runs', undefined)
  })
})

describe('the static build', () => {
  beforeEach(() => {
    vi.stubEnv('VITE_STATIC', '1')
    FakeEventSource.instances = []
    vi.stubGlobal('EventSource', FakeEventSource)
  })
  afterEach(() => {
    vi.unstubAllEnvs()
    vi.unstubAllGlobals()
  })

  it('reads saved files instead of the API', async () => {
    fakeFetch({ 'GET data/runs.json': { status: 200, body: [{ run_id: 'r1' }] } })
    expect(await listRuns()).toEqual([{ run_id: 'r1' }])
    expect(fileUrl('r1', 'fe_code.py')).toBe('data/files/r1/fe_code.py')
  })

  it('refuses to start a run without asking anything', async () => {
    const fetchMock = fakeFetch({})
    await expect(startRun({ sample: 'iris.csv' }, 'd')).rejects.toBeInstanceOf(ApiError)
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('shows a finished run’s saved events without opening a stream', async () => {
    const events = [stageEvent({ index: 1, node: 'router' }), stageEvent({ index: 0, node: 'profiler' })]
    fakeFetch({ 'GET data/runs/r1.json': { status: 200, body: { run_id: 'r1', status: 'finished', events } } })

    const { result } = renderHook(() => useRunEvents('r1'))

    await waitFor(() => expect(result.current.stream).toBe('ended'))
    expect(result.current.events.map((e) => e.node)).toEqual(['profiler', 'router'])
    expect(result.current.endStatus).toBe('finished')
    expect(FakeEventSource.instances).toHaveLength(0)
    await expect(getRun('missing')).rejects.toThrow() // a run that was not exported
  })
})
