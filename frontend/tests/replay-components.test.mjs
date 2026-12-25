import './register-tsx.mjs'
import assert from 'node:assert/strict'
import test from 'node:test'
import {readFileSync} from 'node:fs'
import React from 'react'
import {renderToStaticMarkup} from 'react-dom/server'
const {MemoryRouter}=await import('react-router')
const {LazyMotion,domAnimation}=await import('motion/react')
const {ReplayContext}=await import('../src/lib/replay-context.ts')
const {DemoContext}=await import('../src/lib/demo-context.ts')
const {BackendContext}=await import('../src/lib/api/context.ts')
const {ReplayResults,PredictionTable}=await import('../src/components/replay-results.tsx')
const {DetectionActivityPanel}=await import('../src/components/activity-panels.tsx')
const {DemoControls}=await import('../src/components/demo-controls.tsx')
const {PipelinePanel}=await import('../src/components/pipeline-panel.tsx')
const {Dashboard}=await import('../src/pages/dashboard.tsx')
const {AnalyzeTraffic,IntrusionAlerts,NetworkMonitor,ModelPerformance,GraphOptimization}=await import('../src/pages/workspace-pages.tsx')
const {AlertCard}=await import('../src/components/alert-card.tsx')
const {Button}=await import('../src/components/ui/button.tsx')
const {AppShell}=await import('../src/components/app-shell.tsx')
const {eventTime}=await import('../src/lib/demo-data.ts')
const {hmsTimeFmt,timeAxisTicks}=await import('../src/components/ui/charts/chart-formatters.ts')
const {DateTicker}=await import('../src/components/ui/charts/tooltip/date-ticker.tsx')
const {EventsPanel}=await import('../src/components/events-panel.tsx')
const {TrafficFileInput}=await import('../src/components/traffic-file-input.tsx')
const {RealIntrusionDetails}=await import('../src/components/real-intrusion-drawer.tsx')
const wire=JSON.parse(readFileSync(new URL('./synthetic-wire-response.json',import.meta.url),'utf8').replace(/^\uFEFF/,''))
const result=structuredClone(wire.analysis)
result.predictions[0]={...result.predictions[0],prediction_label:'Bot',prediction_class_id:1,is_attack:true}
result.benign_prediction_count=1;result.intrusion_prediction_count=1;result.prediction_class_counts.Benign=1;result.prediction_class_counts.Bot=1
const noop=()=>{}
const { CSV_SCHEMA } = await import('../src/lib/csv-schema.generated.ts')
function render(component,state={phase:'complete',result,selected:null},demo=false,mock=false,events=[],backend={state:'offline',status:null,reason:'network'},demoState={}){
  return renderToStaticMarkup(React.createElement(MemoryRouter,null,React.createElement(LazyMotion,{features:domAnimation},
    React.createElement(BackendContext.Provider,{value:backend},
      React.createElement(DemoContext.Provider,{value:{runId:0,enabled:demo,events,mode:demo?'running':'idle',points:[],step:0,flowCount:0,reset:noop,...demoState}},
        React.createElement(ReplayContext.Provider,{value:{state,session:{inspect:noop,select:noop},presentation:mock?'mock':undefined}},component))))))
}
test('real result summary uses returned counts, all classes, score label and no demo or performance metric',()=>{
  const html=render(React.createElement(ReplayResults,{result}))
  assert.match(html,/aria-label="Bot predictions" aria-valuetext="1 of 2"/)
  for(const text of ['REAL ANALYSIS','FROZEN MODEL','Model score','Trailing flows','SQL Injection','INTRUSION'])assert.ok(html.includes(text),text)
  assert.doesNotMatch(html,/SIMULATED|DEMO EVENT|confidence|probability|Critical|HIGH|Timestamp|Macro F1/)
})
test('table renders at most fifty rows and enables next page for 5000 predictions',()=>{
  const predictions=Array.from({length:5000},(_,i)=>({...result.predictions[0],window_index:i}))
  const html=render(React.createElement(PredictionTable,{predictions}))
  assert.equal((html.match(/<tr>/g)||[]).length,51)
  assert.match(html,/Page 1 of 100 · Showing 1–50 of 5000 predictions/);assert.match(html,/aria-haspopup="dialog" aria-label="Inspect window 49"/);assert.doesNotMatch(html,/Inspect window 50/)
})
test('dashboard and alerts consume real session results even if demo is also enabled',()=>{
  for(const Component of [Dashboard,IntrusionAlerts]) {
    const html=render(React.createElement(Component),{phase:'complete',result},true)
    assert.match(html,/Bot/);assert.match(html,/INTRUSION/);assert.doesNotMatch(html,/DEMO EVENT/)
  }
})
test('offline input is selectable while validation is disabled; no fabricated progress',()=>{
  const html=render(React.createElement(TrafficFileInput),{phase:'idle',file:null,validation:null,result:null,error:null})
  assert.match(html,/Browse files/);assert.match(html,/Backend offline/);assert.match(html,/disabled=""[^>]*>Validate file/)
  const active=render(React.createElement(TrafficFileInput),{phase:'analyzing',file:null,validation:null,result:null,error:null})
  assert.match(active,/RUNNING FROZEN HTGNN INFERENCE/);assert.doesNotMatch(active,/\d+%/)
})
test('Network Monitor stays disconnected and Model Performance does not consume replay counts',()=>{
  assert.match(render(React.createElement(NetworkMonitor)),/Live capture not connected/)
  const html=render(React.createElement(ModelPerformance));assert.doesNotMatch(html,/graphnids-c2b-synthetic|Total predictions/)
})
test('real drawer fields derive from predictions without fabricated severity, timestamp or network identity',()=>{
  const html=render(React.createElement(RealIntrusionDetails,{result,event:result.predictions[0]}))
  for(const text of ['Model score','Window index','Target flow index','61/78','70 nodes','69 edges','E2 HTGNN','seed 2026','Source filename','Analysis ID','File validated'])assert.ok(html.includes(text),text)
  assert.doesNotMatch(html,/\b(?:Timestamp|Critical|High|Medium|Low|Source IP|Destination IP|DEMO|SIMULATED|confidence|probability|packet captured|host isolated)\b/i)
})


test('mobile cards expose bounded prediction fields alongside the unchanged desktop table',()=>{
  const predictions=Array.from({length:105},(_,i)=>({...result.predictions[0],window_index:i,target_flow_index:i*5+4}))
  const html=render(React.createElement(PredictionTable,{predictions}))
  assert.equal((html.match(/class="replay-prediction-card"/g)||[]).length,50)
  for(const text of ['Prediction','Status','Window','Target flow','Model score','Inspect window 49','0.'])assert.ok(html.includes(text),text)
  assert.match(html,/Page 1 of 3/);assert.doesNotMatch(html,/Inspect window 50/)
})
test('zero intrusion predictions have no pagination; a single prediction still has normal controls',()=>{
  const empty=render(React.createElement(IntrusionAlerts),{phase:'complete',result:wire.analysis})
  assert.match(empty,/No intrusion predictions/)
  assert.match(empty,/status-neutral">0 intrusions</)
  const single = render(React.createElement(IntrusionAlerts), {phase:'complete',result})
  assert.match(single,/status-bad">1 intrusion</)
  assert.doesNotMatch(empty,/<table|aria-label="Prediction table"|replay-pagination|Previous|Next|Page 1 of|Event severity legend/)
  const one=render(React.createElement(PredictionTable,{predictions:[result.predictions[0]]}))
  assert.match(one,/Page 1 of 1 · Showing 1 of 1 prediction</);assert.match(one,/Previous/);assert.match(one,/Next/)
})
test('file row state is neutral before validation, amber during validation, green only after success',()=>{
  const base={file:new File(['x'],'sample.csv'),result:null,validation:null,error:null}
  for(const [phase,validation,error,tone,label] of [
    ['file_selected',null,null,'selected','Selected; schema not validated'],
    ['validating',null,null,'validating','Validation in progress'],
    ['validated',wire.validation,null,'validated','Backend validated'],
    ['analyzing',wire.validation,null,'validating','Analysis in progress'],
    ['analysis_error',wire.validation,{code:'INFERENCE_FAILED',message:'Try again'},'error','Analysis not successful'],
    ['validation_error',null,{code:'INVALID_SCHEMA',message:'Invalid header'},'error','Validation not successful'],
    ['validation_error',null,{code:'EMPTY_FILE',message:'Empty file'},'error','File rejected locally'],
    ['unsupported',null,{code:'UNSUPPORTED_CSV_FORMAT',message:'Unsupported format'},'error','File rejected locally'],
    ['preparation_error',null,{code:'LOCAL_CANCELLED',message:'Cancelled locally'},'error','Local processing cancelled'],
    ['validation_error',null,{code:'CANCELLED',message:'Request cancelled'},'error','Validation cancelled'],
    ['analysis_error',wire.validation,{code:'CANCELLED',message:'Request cancelled'},'error','Analysis cancelled'],
    ['backend_offline',null,{code:'BACKEND_OFFLINE',message:'Offline'},'error','Validation not successful'],
    ['complete',wire.validation,null,'validated','Backend validated'],
  ]){
    const html=render(React.createElement(TrafficFileInput),{...base,phase,validation,error})
    assert.match(html,new RegExp('selected-file-row file-'+tone))
    assert.match(html,new RegExp('<span role="status">[^<]+'+label+'</span>'))
    if(!validation)assert.doesNotMatch(html,/file-validated|Backend validated/)
  }
})
test('severity legend appears only in demo, never idle or real replay',()=>{
  const idle=render(React.createElement(IntrusionAlerts),{phase:'idle',result:null})
  assert.doesNotMatch(idle,/Event severity legend|Filter event severity/)
  const demo=render(React.createElement(IntrusionAlerts),{phase:'idle',result:null},true)
  assert.match(demo,/Event severity legend/);assert.match(demo,/CRITICAL/);assert.match(demo,/DEMO DATA/)
  assert.match(demo,/aria-label="Filter event kind"/)
})
test('explicit mock presentation replaces real authenticity on all replay result surfaces',()=>{
  for(const component of [React.createElement(ReplayResults,{result,dashboard:true}),React.createElement(IntrusionAlerts),React.createElement(Dashboard),React.createElement(RealIntrusionDetails,{result,event:result.predictions[0]})]){
    const html=render(component,{phase:'complete',result},false,true)
    assert.doesNotMatch(html,/REAL ANALYSIS|FROZEN MODEL|[Rr]eal intrusion/)
    assert.match(html,/Mock|MOCKED/)
  }
  const html=render(React.createElement(ReplayResults,{result}),{phase:'complete',result},false,true)
  assert.match(html,/MOCKED UI VALIDATION/);assert.match(html,/NO MODEL OUTPUT/)
})

test('exact source profiles require explicit local preparation and never expose metadata values',()=>{
  for (const sourceProfile of ['standard_80','extended_84']) {
    const html=render(React.createElement(TrafficFileInput),{phase:'preparation_required',file:new File(['PRIVATE-METADATA'],'source.csv'),sourceProfile,preparedFile:null,preparation:null,validation:null,error:null})
    assert.match(html,/Source format recognized/);assert.match(html,/Prepare locally/)
    assert.match(html,/Only the resulting 78-feature CSV will be uploaded/)
    for(const field of CSV_SCHEMA.profiles[sourceProfile].removed_metadata_fields)assert.ok(html.includes(field))
    assert.doesNotMatch(html,/PRIVATE-METADATA|Backend validated/)
    assert.match(html,/disabled=""[^>]*>Validate file/)
    assert.doesNotMatch(html,/disabled=""[^>]*>Prepare locally/)
  }
})

test('prepared status is amber and distinct from backend validation, including offline',()=>{
  const preparedFile=new File(['canonical'],'graphnids-prepared.csv')
  const preparation={record_count:12,window_count:2,trailing_record_count:2,removed_metadata_fields:['Timestamp','Label'],source_sha256:'a'.repeat(64),prepared_sha256:'b'.repeat(64)}
  const html=render(React.createElement(TrafficFileInput),{phase:'prepared',file:new File(['source'],'source.csv'),sourceProfile:'standard_80',preparedFile,preparation,validation:null,error:null})
  assert.match(html,/Prepared locally — backend validation required/)
  assert.match(html,/Validate prepared file/);assert.match(html,/disabled=""[^>]*>Validate prepared file/)
  assert.match(html,/Source SHA-256 · local only/);assert.match(html,/backend authenticates only the prepared upload/)
  assert.doesNotMatch(html,/file-validated|Backend validated|Analyze traffic/)
  const validated=render(React.createElement(TrafficFileInput),{phase:'validated',file:new File(['source'],'source.csv'),sourceProfile:'standard_80',preparedFile,preparation,validation:wire.validation,error:null})
  assert.match(validated,/Backend validated/);assert.match(validated,/Model inference has not run yet/)
})

test('local inspection and preparation show indeterminate local status and cancellation',()=>{
  for(const phase of ['inspecting','preparing']) {
    const html=render(React.createElement(TrafficFileInput),{phase,file:new File(['source'],'source.csv'),sourceProfile:'extended_84',preparedFile:null,preparation:null,validation:null,error:null})
    assert.match(html,/Cancel local processing/);assert.match(html,/Browser worker only/)
    assert.match(html,/selected-file-row file-validating/)
    assert.doesNotMatch(html,/RUNNING FROZEN HTGNN|Backend validated|\d+%/)
  }
})

test('the demo event log distinguishes zero latency from an unreported latency',()=>{
  const event={severity:'info',timestamp:0,component:'Demo',title:'Sample event',description:'Synthetic test'};
  const html=render(React.createElement(EventsPanel),undefined,true,false,[
    {...event,id:'zero',latency:0}, {...event,id:'missing'}
  ]);
  assert.match(html,/<td>0\.0 ms<\/td>/);
  assert.match(html,/aria-label="Sample event · Inspect zero"/);
  assert.match(html,/<td>—<\/td>/);
});

test('the prediction table declares each heading as a column header',()=>{
  const html=render(React.createElement(PredictionTable,{predictions:result.predictions}));
  assert.equal((html.match(/<th scope="col">/g)||[]).length,6);
  const description = html.match(/<p id="([^"]+)" class="replay-helper">Window/);
  assert.ok(description);
  assert.ok(html.includes('aria-describedby="' + description[1] + '"'));
  assert.ok(html.includes('aria-describedby="' + description[1] + '"><dl>'));
  assert.match(html,/<caption class="sr-only">Replay window predictions<\/caption>/);
});

test('console buttons are non-submitting by default and honor an explicitly requested type', () => {
  assert.match(render(React.createElement(Button, null, 'Open')), /<button type="button"/)
  assert.match(render(React.createElement(Button, {type:'submit'}, 'Save')), /<button type="submit"/)
  assert.doesNotMatch(render(React.createElement(Button, {asChild:true}, React.createElement('a', {href:'#'}))), /<a[^>]+type=/)
})

test('graph mode tabs name the selector and identify the active comparison panel', () => {
  const html = render(React.createElement(GraphOptimization))
  assert.match(html, /role="tablist"[^>]+aria-label="Inference graph view"/)
  const activeTab = html.match(/role="tab" aria-selected="true" aria-controls="([^"]+)"/)
  assert.ok(activeTab)
  assert.ok(html.includes('id="' + activeTab[1] + '"'))
  assert.match(html, /role="tabpanel"/)
})

test('the skip link targets a focusable main element outside the normal tab order',()=>{
  const html=render(React.createElement(AppShell));
  assert.match(html,/<a href="#main-content" class="skip-link">Skip to content<\/a>/);
  assert.match(html,/<main id="main-content" tabindex="-1"/);
});

test('alert card actions identify the event they act on', () => {
  const html = render(React.createElement(AlertCard, {
    severity:'info', title:'Synthetic alert', description:'Fixture', onInspect:noop, onDismiss:noop,
  }))
  assert.match(html, /aria-haspopup="dialog" aria-label="Inspect event: Synthetic alert"/)
  assert.match(html, /aria-label="Dismiss Synthetic alert"/)
})

test('alert cards render the Unix epoch as a timestamp and omit unreported times',()=>{
  const props={severity:'info',title:'Demo event',description:'Synthetic fixture'};
  const epoch=render(React.createElement(AlertCard,{...props,timestamp:0}));
  assert.match(epoch,/<time dateTime="1970-01-01T00:00:00\.000Z">05:30:00 IST<\/time>/i);
  const undated=render(React.createElement(AlertCard,props));
  assert.doesNotMatch(undated,/<time/);
});

test('a single chart axis label is centered and ordinary labels span the domain', () => {
  assert.deepEqual(timeAxisTicks(100, 300, 0), [])
  assert.deepEqual(timeAxisTicks(NaN, 300, 3), [])
  assert.deepEqual(timeAxisTicks(100, Infinity, 1), [])
  assert.deepEqual(timeAxisTicks(-9e15, 300, 3), [])
  assert.deepEqual(timeAxisTicks(100, 9e15, 1), [])
  assert.deepEqual(timeAxisTicks(100, 300, 1), [200])
  assert.deepEqual(timeAxisTicks(100, 100, 5), [100])
  assert.deepEqual(timeAxisTicks(100, 300, 3), [100, 200, 300])
})

test('demo chart and event clocks preserve IST across midnight',()=>{
  assert.equal(eventTime(18 * 3600 + 29 * 60 + 59),'23:59:59');
  assert.equal(eventTime(18 * 3600 + 30 * 60),'00:00:00');
});

test('the demo detection ring fits both segments into one full circumference', () => {
  const events = [{id:'benign',severity:'safe'}, {id:'attack',severity:'high'}]
  const html = render(React.createElement(DetectionActivityPanel), undefined, true, false, events)
  assert.equal((html.match(/pathLength="100"/g) || []).length, 2)
  assert.equal((html.match(/stroke-dasharray="50 100"/g) || []).length, 2)
  assert.match(html, /stroke-dashoffset="-50"/)
})

test('the demo detection chart shows an empty ring when there are no detection events',()=>{
  const event={id:'preparing',severity:'info',timestamp:0,source:'demo'};
  const html=render(React.createElement(DetectionActivityPanel),undefined,true,false,[event]);
  assert.match(html,/0 benign and 0 intrusion demo events/);
  assert.match(html,/DEMO DETECTIONS/);
  assert.match(html,/0 demo detections/);
  assert.match(html,/stroke-dasharray="2 17"/);
  assert.doesNotMatch(html,/NaN|Infinity/);
});


test('demo timestamps outside the JavaScript date range render safely',()=>{
  const props={severity:'info',title:'Demo event',description:'Synthetic fixture'};
  const html=render(React.createElement(AlertCard,{...props,timestamp:Infinity}));
  assert.match(html,/<span>Time unavailable<\/span>/);
  assert.doesNotMatch(html,/<time|Time unavailable IST/);
  assert.equal(eventTime(NaN),'Time unavailable');
  assert.equal(eventTime(1e100),'Time unavailable');
});

test('the demo event log labels a missing time without time markup or an IST label',()=>{
  const event={id:'missing-time',severity:'info',timestamp:NaN,component:'Demo',title:'Sample',description:'Synthetic fixture'};
  const html=render(React.createElement(EventsPanel),undefined,true,false,[event]);
  assert.match(html,/<span>Time unavailable<\/span><small>DEMO<\/small>/);
  assert.doesNotMatch(html,/<time|IST · DEMO/);
});

test('the CSV workspace distinguishes a configuration error from an unreachable backend',()=>{
  const html=render(React.createElement(TrafficFileInput),{phase:'idle'},false,false,[],{state:'offline',status:null,reason:'configuration'});
  assert.match(html,/Backend address is invalid/);
  assert.doesNotMatch(html,/Backend offline/);
});

test('overview pages describe the current replay capability', () => {
  for (const [backend, message] of [
    [{state:'checking',status:null}, 'Checking CSV replay availability'],
    [{state:'offline',status:null,reason:'network'}, 'CSV replay requires a backend connection'],
    [{state:'connected',status:{file_replay_supported:false}}, 'Connected backend does not support CSV replay'],
    [{state:'connected',status:{file_replay_supported:true}}, 'CSV replay available in Analyze Traffic'],
  ]) {
    for (const Component of [Dashboard, NetworkMonitor]) {
      const html = render(React.createElement(Component), {phase:'idle',result:null}, false, false, [], backend)
      assert.ok(html.includes(message), message)
    }
  }
})

test('CSV upload controls respect the connected backend replay capability',()=>{
  const input={phase:'file_selected',file:new File(['x'],'flows.csv'),sourceProfile:'canonical_78'};
  const connected={state:'connected',status:{file_replay_supported:false}};
  const blocked=render(React.createElement(TrafficFileInput),input,false,false,[],connected);
  assert.match(blocked,/connected backend does not support CSV replay/);
  assert.match(blocked,/disabled=""[^>]*>Validate file/);
  const validated={...input,phase:'validated',validation:wire.validation};
  const analysis=render(React.createElement(TrafficFileInput),validated,false,false,[],connected);
  assert.match(analysis,/disabled=""[^>]*>Analyze traffic/);
  const available=render(React.createElement(TrafficFileInput),input,false,false,[],{...connected,status:{file_replay_supported:true}});
  assert.doesNotMatch(available,/disabled=""[^>]*>Validate file/);
});

test('validation stays disabled until a CSV with an unsupported filename is replaced', () => {
  const state = {phase:'validation_error', file:new File(['a'],'data.csv'), sourceProfile:'canonical_78',
    error:{code:'UNSUPPORTED_FILENAME',message:'Rename the CSV'}}
  const backend = {state:'connected',status:{file_replay_supported:true}}
  const html = render(React.createElement(TrafficFileInput), state, false, false, [], backend)
  assert.match(html, /disabled=""[^>]*>Validate file/)
  assert.match(html, /Replace file/)
})

test('demo controls stay hidden while CSV work is in progress',()=>{
  for(const phase of ['inspecting','preparing','validating','analyzing']){
    assert.equal(render(React.createElement(DemoControls),{phase}), '');
  }
  assert.match(render(React.createElement(DemoControls),{phase:'prepared'}), /Start demo/);
});

test('the demo action identifies when starting it clears a selected CSV', () => {
  const html = render(React.createElement(DemoControls), {phase:'file_selected',file:new File(['x'],'a.csv')})
  assert.match(html, /Start demo \(clear selected file\)/)
})

test('a one-result demo search reports one event', () => {
  const event = {id:'demo',severity:'info',timestamp:0,component:'Test',title:'Example',description:'Fixture'}
  const html = render(React.createElement(EventsPanel), undefined, true, false, [event])
  assert.match(html, /class="events-footer"><span>1 demo event</)
  assert.match(html, /class="events-table-wrap" tabindex="0" role="region" aria-label="Demo event table"/)
})

test('the idle event stream does not offer filters without demo data', () => {
  const idle = render(React.createElement(EventsPanel))
  const demo = render(React.createElement(EventsPanel), undefined, true)
  assert.doesNotMatch(idle, /Search events|Filter event severity/)
  assert.match(demo, /type="search"[^>]*aria-label="Search events"/)
})

test('an empty demo event log renders its empty state without an empty table',()=>{
  const html=render(React.createElement(EventsPanel),undefined,true);
  assert.match(html,/No demo events yet/);
  assert.doesNotMatch(html,/Adjust your search or filters/);
  assert.doesNotMatch(html,/<table/);
});

test('a paused demo keeps its stage visible without the animated pipeline particles', () => {
  const html = render(React.createElement(PipelinePanel), undefined, true, false, [], undefined, { mode: 'paused', step: 4 })
  assert.match(html, /aria-current="step" class="pipeline-step pipeline-current".*5-Flow Window/)
  assert.doesNotMatch(html, /pipeline-particle|pipeline-running/)
})

test('the selected traffic file shows small sizes without rounding to zero', () => {
  for (const [length, size] of [[0, '0 bytes'], [1, '1 byte'], [12, '12 bytes'], [1024, '1.0 KiB']]) {
    const file = new File(['x'.repeat(length)], 'sample.csv')
    const html = render(React.createElement(TrafficFileInput), { phase: 'file_selected', file })
    assert.ok(html.includes(`${size} · Selected; schema not validated`))
  }
})

test('Analyze Traffic keeps the paused demo scanner visible without running its animation', () => {
  const state = { phase: 'idle' }
  const paused = render(React.createElement(AnalyzeTraffic), state, true, false, [], undefined, { mode: 'paused', step: 4 })
  assert.match(paused, /DEMO · PREPARING 5-FLOW WINDOWS/)
  assert.doesNotMatch(paused, /scanner-active/)
  const running = render(React.createElement(AnalyzeTraffic), state, true, false, [], undefined, { step: 4 })
  assert.match(running, /scanner-active/)
  const stopped = render(React.createElement(AnalyzeTraffic), state, true, false, [], undefined, { mode: 'stopped', step: 4 })
  assert.doesNotMatch(stopped, /DEMO · PREPARING 5-FLOW WINDOWS/)
})

test('the shared chart clock displays midnight without a 24-hour rollover', () => {
  assert.equal(hmsTimeFmt.format(new Date(2026, 0, 1, 0, 0, 5)), '00:00:05')
})

test('validated file metadata exposes the full SHA-256 digest to assistive technology', () => {
  const validation = wire.validation
  const html = render(React.createElement(TrafficFileInput), { phase: 'validated', validation })
  assert.ok(html.includes(`<span aria-hidden="true">${validation.sha256.slice(0, 16)}…</span><span class="sr-only">${validation.sha256}</span>`))
})

test('selected filenames use bidirectional isolation', () => {
  const file = new File(['a'], '2026-تقرير.csv')
  const html = render(React.createElement(TrafficFileInput), { phase: 'file_selected', file })
  assert.match(html, /<bdi>2026-تقرير\.csv<\/bdi>/)
})

test('the CSV chooser and Browse button share their file requirements description', () => {
  const html = render(React.createElement(TrafficFileInput), { phase: 'idle' })
  const description = html.match(/<p id="([^"]+)">Canonical 78 features/)
  assert.ok(description)
  assert.equal(html.split(`aria-describedby="${description[1]}"`).length, 3)
})

test('the idle detection panel describes unavailable results', () => {
  const html = render(React.createElement(DetectionActivityPanel))
  assert.match(html, /Detections unavailable/)
  assert.doesNotMatch(html, />0 detections</)
})

test('the compact date ticker clamps a stale selection to the last visible sample', () => {
  const labels = Array.from({ length: 61 }, (_, index) => `Sample ${index}`)
  const html = render(React.createElement(DateTicker, { currentIndex: 90, labels, visible: true }))
  assert.match(html, />Sample 60</)
})

test('the current demo mode has a persistent announcement region', () => {
  const html = render(React.createElement(DemoControls), undefined, true, false, [], undefined, { mode: 'paused' })
  assert.match(html, /<span role="status" class="sr-only">Demo paused<\/span>/)
})

test('replay results distinguish zero trailing flows from a skipped partial window', () => {
  for (const [trailing, expected] of [[0, /All flows formed complete windows/], [2, /Incomplete window · not inferred/]]) {
    const html = render(React.createElement(ReplayResults, { result: { ...result, trailing_flow_count: trailing } }))
    assert.match(html, expected)
  }
})

test('CSV validation marks only actual trailing rows as skipped', () => {
  for (const [trailing, expected] of [[0, /Trailing flows<\/dt><dd>0<\/dd>/], [2, /Trailing flows<\/dt><dd>2 · not inferred<\/dd>/]]) {
    const html = render(React.createElement(TrafficFileInput), {
      phase: 'validated', validation: { ...wire.validation, trailing_flow_count: trailing },
    })
    assert.match(html, expected)
  }
})

test('the remove control identifies the selected CSV by name', () => {
  const file = new File(['a'], 'selected.csv')
  const html = render(React.createElement(TrafficFileInput), { phase: 'file_selected', file })
  const filename = html.match(/<strong id="([^"]+)"><bdi>selected\.csv/)
  assert.ok(filename)
  assert.ok(html.includes(`aria-label="Remove selected file" aria-describedby="${filename[1]}"`))
})

test('time axis caps an oversized label request while retaining the domain endpoints', () => {
  const labels = timeAxisTicks(0, 63, 2 ** 32)
  assert.equal(labels.length, 64)
  assert.equal(labels[0], 0)
  assert.equal(labels.at(-1), 63)
})
