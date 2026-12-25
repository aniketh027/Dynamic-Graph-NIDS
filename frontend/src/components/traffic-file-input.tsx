import { useId, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import { FileSpreadsheet, FileUp, FolderOpen, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useDemo } from '@/lib/demo-context'
import { useReplay } from '@/lib/replay-context'
import { useBackend } from '@/lib/api/context'
import { replayMessages } from '@/lib/api/replay'
import { ProcessingScanner } from '@/components/processing-scanner'
import { CSV_SCHEMA } from '@/lib/csv-schema.generated'

export function TrafficFileInput() {
  const requirementsId = useId()
  const filenameId = useId()
  const inputRef = useRef<HTMLInputElement>(null)
  const browseRef = useRef<HTMLButtonElement>(null)
  const [dragging, setDragging] = useState(false)
  const [multipleFilesRun, setMultipleFilesRun] = useState<number | null>(null)
  const demo = useDemo()
  const { state, session } = useReplay()
  const backend = useBackend()
  const { file, validation, phase, error, sourceProfile, preparedFile, preparation } = state
  const maxSizeMiB = CSV_SCHEMA.limits.source_bytes / (1024 * 1024)
  const needsPreparation = sourceProfile === 'standard_80' || sourceProfile === 'extended_84'
  const removed = needsPreparation ? CSV_SCHEMA.profiles[sourceProfile].removed_metadata_fields : []
  const uploadBusy = phase === 'validating' || phase === 'analyzing'
  const localBusy = phase === 'inspecting' || phase === 'preparing'
  const busy = uploadBusy || localBusy
  const fileSize = file && (file.size < 1024 ? `${file.size} ${file.size === 1 ? 'byte' : 'bytes'}` : `${(file.size / 1024).toFixed(1)} KiB`)
  const fileTone = busy ? 'validating' : error ? 'error' : validation ? 'validated' : 'selected'
  const rejectedLocally = phase === 'unsupported' || ['INVALID_FILE_TYPE', 'EMPTY_FILE', 'FILE_TOO_LARGE'].includes(error?.code ?? '')
  const fileStatus = phase === 'inspecting' ? 'Inspecting locally' : phase === 'preparing' ? 'Preparing locally'
    : phase === 'validating' ? 'Validation in progress' : phase === 'analyzing' ? 'Analysis in progress'
      : error?.code === 'LOCAL_CANCELLED' ? 'Local processing cancelled'
        : error?.code === 'CANCELLED' ? (validation ? 'Analysis cancelled' : 'Validation cancelled')
        : rejectedLocally ? 'File rejected locally'
        : error ? (validation ? 'Analysis not successful' : phase === 'preparation_error' ? 'Local processing not successful' : 'Validation not successful')
        : validation ? 'Backend validated'
          : preparedFile ? 'Prepared locally — backend validation required' : needsPreparation ? 'Source recognized; local preparation required'
            : 'Selected; schema not validated'
  const online = backend.state === 'connected'
  const replaySupported = online && backend.status.file_replay_supported
  const backendNotice = backend.state === 'checking' ? 'Checking backend connection.'
    : backend.state === 'offline' && backend.reason === 'configuration' ? 'Backend address is invalid.' : 'Backend offline.'
  const choose = (files: FileList | null) => {
    if (!files?.length) return
    setMultipleFilesRun(files.length > 1 ? demo.runId : null)
    if (files.length > 1) return
    demo.reset()
    void session.select(files[0])
  }
  const removeFile = () => {
    setMultipleFilesRun(null)
    void session.select(null)
    browseRef.current?.focus()
  }
  const cancel = () => {
    session.cancel()
    browseRef.current?.focus()
  }
  const onChange = (event: ChangeEvent<HTMLInputElement>) => { choose(event.target.files); event.target.value = '' }
  const onDragOver = (event: DragEvent<HTMLDivElement>) => {
    if (!event.dataTransfer.types.includes('Files')) return
    event.preventDefault()
    event.dataTransfer.dropEffect = 'copy'
    setDragging(true)
  }
  const onDragLeave = (event: DragEvent<HTMLDivElement>) => {
    if (event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget)) return
    setDragging(false)
  }
  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    setDragging(false)
    if (!event.dataTransfer.types.includes('Files')) return
    event.preventDefault()
    choose(event.dataTransfer.files)
  }
  return <div className="file-input-area">
    <input ref={inputRef} type="file" accept=".csv,text/csv" className="sr-only" tabIndex={-1} aria-label="Choose traffic CSV" aria-describedby={requirementsId} onChange={onChange} />
    <div className={`traffic-dropzone${dragging ? ' dropzone-dragging' : ''}`} onDragOver={onDragOver} onDragLeave={onDragLeave} onDrop={onDrop}>
      <span className="dropzone-icon"><FileUp size={27} strokeWidth={1.3} aria-hidden="true" /></span><h3>{dragging ? 'Release to select your CSV' : 'Drop a traffic CSV here'}</h3>
      <p id={requirementsId}>Canonical 78 features or exact documented 80/84 columns · Maximum {maxSizeMiB} MiB</p>
      <Button ref={browseRef} variant="outline" aria-describedby={requirementsId} onClick={() => inputRef.current?.click()}><FolderOpen size={14} />{file ? 'Replace file' : 'Browse files'}</Button>
      <span className="dropzone-note">80/84-column sources require explicit local preparation · No PCAP or arbitrary CICFlowMeter CSV</span>
    </div>
    {file && <div className={`selected-file-row file-${fileTone}`}><FileSpreadsheet size={20} aria-hidden="true" /><div><strong id={filenameId}><bdi>{file.name}</bdi></strong><span role="status">{fileSize} · {fileStatus}</span></div><Button variant="ghost" size="icon-sm" aria-label="Remove selected file" aria-describedby={filenameId} onClick={removeFile}><X /></Button></div>}
    {!online && <p role="status" className="replay-notice">{backendNotice} Backend connection is required to validate and analyze. Local selection, preparation and demo remain available.</p>}
    {online && !replaySupported && <p role="status" className="replay-notice">The connected backend does not support CSV replay. You can still select and prepare files locally.</p>}
    {needsPreparation && !preparedFile && <section className="replay-preparation" aria-label="Local CSV preparation"><h3>Source format recognized · {sourceProfile === 'standard_80' ? 'Standard 80 columns' : 'Extended 84 columns'}</h3>
      <p>Preparation occurs locally. Remove only: <strong>{removed.join(', ')}</strong>.</p><p>Only the resulting 78-feature CSV will be uploaded. Removed metadata stays in your browser. Retained model features remain in the upload; this is not complete anonymization.</p>
      <Button disabled={busy} onClick={() => { demo.reset(); void session.prepare() }}>Prepare locally</Button>
    </section>}
    {preparedFile && preparation && <section className="replay-preparation" aria-label="Preparation provenance"><h3>{validation ? 'Local preparation complete' : 'Prepared locally — backend validation required'}</h3>
      <dl className="input-contract-grid"><div><dt>Upload filename</dt><dd>{preparedFile.name}</dd></div><div><dt>Prepared size</dt><dd>{preparedFile.size.toLocaleString('en-US')} {preparedFile.size === 1 ? 'byte' : 'bytes'}</dd></div>
        <div><dt>Flow records / windows / trailing</dt><dd>{preparation.record_count} / {preparation.window_count} / {preparation.trailing_record_count}</dd></div>
        <div><dt>Removed field names</dt><dd>{preparation.removed_metadata_fields.join(', ')}</dd></div>
        <div><dt>Source SHA-256 · local only</dt><dd>{preparation.source_sha256}</dd></div><div><dt>Prepared SHA-256</dt><dd>{preparation.prepared_sha256}</dd></div></dl>
      <p>Record order and decoded feature text preserved. No rows removed, units changed, values imputed or transforms applied. Source linkage is calculated locally; the backend authenticates only the prepared upload.</p>
    </section>}
    {multipleFilesRun === demo.runId && <p role="alert" className="replay-error">{replayMessages.MULTIPLE_FILES}</p>}
    {error && <p role="alert" className="replay-error"><strong>{error.code}</strong> · {error.message}</p>}
    {validation && <section className="replay-validation" aria-label="Validation metadata"><h3>File validated</h3><dl className="input-contract-grid">
      <div><dt>Flow rows</dt><dd>{validation.flow_row_count}</dd></div><div><dt>Features</dt><dd>{validation.canonical_feature_count}</dd></div>
      <div><dt>Complete windows</dt><dd>{validation.complete_window_count}</dd></div><div><dt>Trailing flows</dt><dd>{validation.trailing_flow_count}{validation.trailing_flow_count > 0 && ' · not inferred'}</dd></div>
      <div><dt>Column order</dt><dd>{validation.columns_reordered ? 'Reordered by backend' : 'Canonical'}</dd></div><div><dt>File SHA-256</dt><dd title={validation.sha256}><span aria-hidden="true">{validation.sha256.slice(0, 16)}…</span><span className="sr-only">{validation.sha256}</span></dd></div>
    </dl><p>CSV row order preserved · Non-overlapping groups of five · Fifth/final flow target.</p>
      {phase === 'validated' && <strong>Model inference has not run yet.</strong>}
      {validation.complete_window_count === 0 && <p>At least five flow rows are needed to analyze. Replace this file with a complete window.</p>}
    </section>}
    <div className="replay-actions">
      {!validation && <Button disabled={!file || !replaySupported || busy || !(sourceProfile === 'canonical_78' || preparedFile) || error?.code === 'INVALID_FILE_TYPE' || error?.code === 'FILE_TOO_LARGE' || error?.code === 'UNSUPPORTED_FILENAME'} onClick={() => { demo.reset(); void session.validate() }}>{preparedFile ? 'Validate prepared file' : 'Validate file'}</Button>}
      {validation && phase !== 'complete' && <Button disabled={!replaySupported || busy || validation.complete_window_count === 0} onClick={() => { demo.reset(); void session.analyze() }}>Analyze traffic</Button>}
      {phase === 'preparation_error' && !sourceProfile && file && <Button variant="outline" onClick={() => { void session.select(file) }}>Retry local inspection</Button>}
      {busy && <Button variant="outline" onClick={cancel}>{localBusy ? 'Cancel local processing' : 'Cancel request'}</Button>}
      <span className="replay-helper">Selecting a file clears the previous session result. Validation uploads the canonical CSV to the configured backend. Leaving Analyze Traffic cancels pending work; settled results stay in this session.</span>
    </div>
    <div role="status" aria-live="polite">{busy && <ProcessingScanner active compact variant={phase === 'analyzing' ? 'radar' : 'crosshair'} label={localBusy ? phase === 'inspecting' ? 'INSPECTING CSV LOCALLY' : 'PREPARING CSV LOCALLY' : phase === 'validating' ? 'VALIDATING TRAFFIC FILE' : 'RUNNING FROZEN HTGNN INFERENCE'} description={localBusy ? 'Browser worker only. No source upload or model computation.' : phase === 'validating' ? 'Checking schema and replay contract. No model inference in validation.' : 'Analysis in progress. CPU processing may take several minutes. Server phase and percentage are not available.'} />}</div>
  </div>
}
