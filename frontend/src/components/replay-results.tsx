import { useId, useLayoutEffect, useRef, useState } from 'react'
import type { AnalysisResponse, Prediction } from '@/lib/api/replay'
import { intrusionPredictions, predictionPage, PREDICTIONS_PER_PAGE } from '@/lib/replay-session'
import { useReplay, useReplayPresentation } from '@/lib/replay-context'
import { Panel } from '@/components/panel'
import { StatCard } from '@/components/stat-card'
import { StatusBadge } from '@/components/status-badge'
import { Button } from '@/components/ui/button'

export function PredictionTable({ predictions }: { predictions: Prediction[] }) {
  const [page, setPage] = useState(0)
  const previousButton = useRef<HTMLButtonElement>(null)
  const nextButton = useRef<HTMLButtonElement>(null)
  const focusAfterPage = useRef<'previous' | 'next' | null>(null)
  useLayoutEffect(() => {
    if (focusAfterPage.current === 'previous') previousButton.current?.focus({ preventScroll: true })
    if (focusAfterPage.current === 'next') nextButton.current?.focus({ preventScroll: true })
    focusAfterPage.current = null
  }, [page])
  const descriptionId = useId()
  const { session } = useReplay()
  if (predictions.length === 0) return <p className="replay-notice">No intrusion predictions in this analysis.</p>

  const pages = Math.ceil(predictions.length / PREDICTIONS_PER_PAGE)
  const current = Math.min(page, pages - 1)
  const visible = predictionPage(predictions, current)
  const firstVisible = current * PREDICTIONS_PER_PAGE + 1
  const lastVisible = firstVisible + visible.length - 1
  const visibleRange = firstVisible === lastVisible ? firstVisible : `${firstVisible}–${lastVisible}`
  const predictionLabel = predictions.length === 1 ? 'prediction' : 'predictions'
  return <div className="replay-predictions"><p id={descriptionId} className="replay-helper">Window and target flow indices are zero-based. Model score is an uncalibrated normalized score for the predicted class.</p>
    <div className="replay-table-scroll" tabIndex={0} role="region" aria-label="Prediction table"><table className="replay-table" aria-describedby={descriptionId}><caption className="sr-only">Replay window predictions</caption><thead><tr><th scope="col">Window</th><th scope="col">Target flow</th><th scope="col">Prediction</th><th scope="col">Model score</th><th scope="col">Status</th><th scope="col"><span className="sr-only">Inspect</span></th></tr></thead><tbody>{visible.map(p => <tr key={p.window_index}><td>{p.window_index}</td><td>{p.target_flow_index}</td><td>{p.prediction_label}</td><td>{p.model_score.toFixed(4)}</td><td><StatusBadge tone={p.is_attack ? 'bad' : 'good'}>{p.is_attack ? 'INTRUSION' : 'BENIGN'}</StatusBadge></td><td>{p.is_attack && <Button variant="ghost" size="sm" aria-haspopup="dialog" aria-label={`Inspect window ${p.window_index}`} onClick={() => session.inspect(p)}>Inspect</Button>}</td></tr>)}</tbody></table></div>
    <div className="replay-mobile-cards">{visible.map(p => <article className="replay-prediction-card" key={p.window_index} aria-label={`Prediction window ${p.window_index}`} aria-describedby={descriptionId}>
      <dl><div><dt>Prediction</dt><dd>{p.prediction_label}</dd></div><div><dt>Status</dt><dd><StatusBadge tone={p.is_attack ? 'bad' : 'good'}>{p.is_attack ? 'INTRUSION' : 'BENIGN'}</StatusBadge></dd></div><div><dt>Window</dt><dd>{p.window_index}</dd></div><div><dt>Target flow</dt><dd>{p.target_flow_index}</dd></div><div><dt>Model score</dt><dd>{p.model_score.toFixed(4)}</dd></div></dl>
      {p.is_attack && <Button variant="outline" size="sm" aria-haspopup="dialog" aria-label={`Inspect window ${p.window_index}`} onClick={() => session.inspect(p)}>Inspect</Button>}
    </article>)}</div>
    <div className="replay-pagination"><Button ref={previousButton} variant="outline" size="sm" disabled={current === 0} onClick={() => {
      if (current === 1) focusAfterPage.current = 'next'
      setPage(current - 1)
    }}>Previous</Button><span role="status">Page {current + 1} of {pages} · Showing {visibleRange} of {predictions.length} {predictionLabel}</span><Button ref={nextButton} variant="outline" size="sm" disabled={current + 1 >= pages} onClick={() => {
      if (current + 2 === pages) focusAfterPage.current = 'previous'
      setPage(current + 1)
    }}>Next</Button></div>
  </div>
}
export function ClassDistribution({ result }: { result: AnalysisResponse }) {
  return <Panel title="Class distribution" subtitle="Returned prediction counts · All model classes"><div className="replay-distribution">{Object.entries(result.prediction_class_counts).map(([label, count]) => <div key={label}><span>{label}</span><meter aria-label={`${label} predictions`} aria-valuetext={`${count} of ${result.complete_window_count}`} min={0} max={result.complete_window_count} value={count} /><strong>{count}</strong></div>)}</div></Panel>
}
export function ReplayResults({ result, dashboard = false }: { result: AnalysisResponse; dashboard?: boolean }) {
  const presentation = useReplayPresentation()
  return <section className="replay-results" aria-label={`${presentation.kind} analysis results`}><div className="replay-result-heading"><StatusBadge tone={presentation.mock ? 'warning' : 'good'}>{presentation.badge}</StatusBadge><StatusBadge>{presentation.qualifier}</StatusBadge><bdi>{result.source_filename}</bdi></div>
    <p className="replay-helper">Analysis complete · Current frontend session only; refreshing clears results. These are inference counts, not research performance measurements.</p>
    <div className="stat-grid"><StatCard title="Total predictions" value={result.complete_window_count} description={`${result.input_flow_count} input flow rows`} /><StatCard title="Benign" value={result.benign_prediction_count} description="Returned benign predictions" /><StatCard title="Intrusions" value={result.intrusion_prediction_count} description="Returned attack predictions" /><StatCard title="Trailing flows" value={result.trailing_flow_count} description={result.trailing_flow_count === 0 ? 'All flows formed complete windows' : 'Incomplete window · not inferred'} /></div>
    <div className="replay-model-facts">{result.model.task} {result.model.family} · seed {result.model.deployment_seed} · {result.model.inference_mode}<br />{result.graph.retained_feature_nodes}/{result.graph.input_feature_nodes} features retained · {result.graph.category_nodes} categories · {result.graph.total_nodes_per_graph} nodes · {result.graph.edges_per_graph} edges · {result.graph.parameter_count.toLocaleString()} parameters unchanged</div>
    <ClassDistribution result={result} />
    <Panel title={dashboard ? `Recent ${presentation.predictions.toLowerCase()}` : `${presentation.mock ? 'Mock ' : ''}Window predictions`} subtitle={dashboard ? 'Most recent 50 by CSV replay order' : 'One prediction per non-overlapping five-flow window'}><PredictionTable key={result.analysis_id} predictions={dashboard ? intrusionPredictions(result).slice(-50).reverse() : result.predictions} /></Panel>
  </section>
}
