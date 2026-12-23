import { useLayoutEffect, useRef } from 'react'
import { FlaskConical, Pause, Play, RotateCcw, Square } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { StatusBadge } from '@/components/status-badge'
import { useDemo } from '@/lib/demo-context'
import { useReplay } from '@/lib/replay-context'

export function DemoControls({ compact = false }: { compact?: boolean }) {
  const demo = useDemo()
  const { state, session } = useReplay()
  const primaryAction = useRef<HTMLButtonElement>(null)
  const restoreFocus = useRef(false)
  useLayoutEffect(() => {
    if (restoreFocus.current) primaryAction.current?.focus({ preventScroll: true })
    restoreFocus.current = false
  }, [demo.mode])
  const start = () => { restoreFocus.current = true; void session.select(null); demo.start() }
  const stop = () => { restoreFocus.current = true; demo.stop() }
  const reset = () => { restoreFocus.current = true; demo.reset() }
  if (['inspecting', 'preparing', 'validating', 'analyzing'].includes(state.phase)) return null
  return <div className={`demo-controls${compact ? ' demo-compact' : ''}`}>
    <span role="status" className="sr-only">{demo.enabled ? `Demo ${demo.mode}` : ''}</span>
    {!demo.enabled ? <><span className="demo-intro"><FlaskConical size={14} aria-hidden="true" />Explore the interface with synthetic traffic.</span>
      <Button ref={primaryAction} variant="outline" size="sm" onClick={start}><Play size={12} />{state.result ? 'Switch to demo (clear result)' : state.file ? 'Start demo (clear selected file)' : 'Start demo'}</Button></>
      : <><StatusBadge tone="info" dot>DEMO · {demo.mode === 'running' ? 'SIMULATED' : demo.mode.toUpperCase()}</StatusBadge>
        <span className="demo-explanation">Synthetic UI values · Frontend demo</span>
        <div className="demo-actions">{demo.mode === 'running' ? <Button ref={primaryAction} variant="ghost" size="sm" onClick={demo.pause}><Pause />Pause</Button>
          : demo.mode === 'paused' ? <Button ref={primaryAction} variant="ghost" size="sm" onClick={demo.resume}><Play />Resume</Button>
          : <Button ref={primaryAction} variant="ghost" size="sm" onClick={start}><Play />Restart</Button>}
          <Button variant="ghost" size="sm" onClick={stop} disabled={demo.mode === 'stopped'}><Square />Stop</Button>
          <Button variant="ghost" size="sm" onClick={reset}><RotateCcw />Reset</Button></div></>}
  </div>
}
