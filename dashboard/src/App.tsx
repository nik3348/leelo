import { useEffect, useRef, useState } from 'react'
import { Chess } from 'chess.js'
import { Chessboard } from 'react-chessboard'
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  BrainCircuit,
  ChartNoAxesCombined,
  ChevronDown,
  CircleHelp,
  LoaderCircle,
  RefreshCw,
  RotateCcw,
  Sparkles,
} from 'lucide-react'
import type { Evaluation, Run } from './types'
import './App.css'

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
const NO_CHECKPOINTS: string[] = []

async function getRuns(): Promise<Run[]> {
  const response = await fetch('/api/runs')
  if (!response.ok) throw new Error('Could not load training runs')
  return response.json() as Promise<Run[]>
}

function App() {
  const [runs, setRuns] = useState<Run[]>([])
  const [runChoice, setRunChoice] = useState('')
  const [checkpointChoice, setCheckpointChoice] = useState('')
  const [fen, setFen] = useState(START_FEN)
  const [fenInput, setFenInput] = useState(START_FEN)
  const [evaluation, setEvaluation] = useState<Evaluation | null>(null)
  const [error, setError] = useState('')
  const [loadingRuns, setLoadingRuns] = useState(true)
  const [evaluating, setEvaluating] = useState(false)
  const requestId = useRef(0)

  const loadRuns = () =>
    getRuns()
      .then(setRuns)
      .catch((reason: unknown) => {
        setError(reason instanceof Error ? reason.message : 'Could not load training runs')
      })
      .finally(() => setLoadingRuns(false))

  const refreshRuns = () => {
    setLoadingRuns(true)
    setError('')
    void loadRuns()
  }

  useEffect(() => { void loadRuns() }, [])

  const selectedRun = runs.some((run) => run.name === runChoice)
    ? runChoice
    : runs[0]?.name ?? ''
  const activeRun = runs.find((run) => run.name === selectedRun)
  const checkpoints = activeRun?.checkpoints ?? NO_CHECKPOINTS
  const selectedCheckpoint = checkpoints.includes(checkpointChoice)
    ? checkpointChoice
    : checkpoints.includes('last.pt')
      ? 'last.pt'
      : checkpoints[0] ?? ''

  const latest = activeRun?.metrics.at(-1)
  const first = activeRun?.metrics[0]
  const policyTrend = latest && first ? latest.policy_loss - first.policy_loss : 0
  const chartData = activeRun?.metrics ?? []
  const lossMax = Math.max(
    1,
    ...chartData.map((metric) => Math.max(metric.policy_loss, metric.value_loss)),
  ) * 1.08
  const chartX = (index: number) =>
    chartData.length < 2 ? 55 : 55 + (685 * index) / (chartData.length - 1)
  const chartY = (value: number, max: number) => 16 + 194 * (1 - value / max)
  const linePath = (key: 'policy_loss' | 'value_loss' | 'top1') =>
    chartData.map((metric, index) => {
      const max = key === 'top1' ? 1 : lossMax
      return `${index === 0 ? 'M' : 'L'} ${chartX(index)} ${chartY(metric[key], max)}`
    }).join(' ')

  // Also cancels a pending request: its reply belongs to the previous position or model.
  const clearEvaluation = () => {
    requestId.current++
    setEvaluation(null)
    setEvaluating(false)
    setError('')
  }

  const evaluatePosition = async () => {
    if (!selectedRun || !selectedCheckpoint) return
    const id = ++requestId.current
    setEvaluating(true)
    setError('')
    try {
      const response = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run: selectedRun, checkpoint: selectedCheckpoint, fen }),
      })
      const result = (await response.json()) as Evaluation | { detail?: string }
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Evaluation failed')
      if (id === requestId.current) setEvaluation(result as Evaluation)
    } catch (reason) {
      if (id !== requestId.current) return
      setEvaluation(null)
      setError(reason instanceof Error ? reason.message : 'Evaluation failed')
    } finally {
      if (id === requestId.current) setEvaluating(false)
    }
  }

  const makeMove = ({ sourceSquare, targetSquare }: { sourceSquare: string; targetSquare: string | null }) => {
    if (!targetSquare) return false
    try {
      const game = new Chess(fen)
      game.move({ from: sourceSquare, to: targetSquare, promotion: 'q' })
      const nextFen = game.fen()
      setFen(nextFen)
      setFenInput(nextFen)
      clearEvaluation()
      return true
    } catch {
      return false
    }
  }

  const loadFen = () => {
    try {
      const nextFen = new Chess(fenInput).fen()
      setFen(nextFen)
      setFenInput(nextFen)
      clearEvaluation()
    } catch {
      setError('That FEN is not a valid chess position.')
    }
  }

  const resetBoard = () => {
    setFen(START_FEN)
    setFenInput(START_FEN)
    clearEvaluation()
  }

  const whiteChance = evaluation
    ? Math.round(evaluation.win_probability_for_white * 100)
    : null
  const valueForSide = evaluation
    ? evaluation.win_probability_for_side_to_move
    : null

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="Leelo home">
          <span className="brand-mark"><BrainCircuit size={19} /></span>
          <span>LEELO<span className="brand-light"> / LAB</span></span>
        </a>
        <div className="topbar-right">
          <span className="local-badge"><span className="status-dot" /> LOCAL WORKSPACE</span>
          <button className="icon-button" onClick={refreshRuns} title="Refresh runs">
            <RefreshCw size={16} className={loadingRuns ? 'spin' : ''} />
          </button>
        </div>
      </header>

      <main className="dashboard">
        <section className="page-heading">
          <div>
            <div className="eyebrow"><Activity size={14} /> MODEL OBSERVABILITY</div>
            <h1>Training console</h1>
            <p className="page-subtitle">Track optimization, inspect positions, and probe your model.</p>
          </div>
          <div className="run-controls">
            <label className="select-wrap">
              <span>RUN</span>
              <select value={selectedRun} onChange={(event) => { setRunChoice(event.target.value); clearEvaluation() }} disabled={!runs.length}>
                {!runs.length && <option value="">No runs found</option>}
                {runs.map((run) => <option value={run.name} key={run.name}>{run.name}</option>)}
              </select>
              <ChevronDown size={15} />
            </label>
            <label className="select-wrap checkpoint-select">
              <span>CHECKPOINT</span>
              <select
                value={selectedCheckpoint}
                onChange={(event) => {
                  setCheckpointChoice(event.target.value)
                  clearEvaluation()
                }}
                disabled={!checkpoints.length}
              >
                {!checkpoints.length && <option value="">No checkpoint yet</option>}
                {checkpoints.map((checkpoint) => <option value={checkpoint} key={checkpoint}>{checkpoint}</option>)}
              </select>
              <ChevronDown size={15} />
            </label>
          </div>
        </section>

        {error && <div className="error-banner" role="alert">{error}</div>}

        <section className="metric-grid" aria-label="Latest training metrics">
          <article className="metric-card">
            <div className="metric-top"><span>POLICY LOSS</span><span className="metric-icon violet"><ChartNoAxesCombined size={17} /></span></div>
            <div className="metric-value">{latest ? latest.policy_loss.toFixed(3) : '—'}</div>
            <div className="metric-foot">
              <span className={policyTrend <= 0 ? 'trend good' : 'trend'}>
                {latest && first ? (policyTrend <= 0 ? <ArrowDownRight size={14} /> : <ArrowUpRight size={14} />) : null}
                {latest && first ? `${Math.abs(policyTrend).toFixed(3)} since first eval` : 'Awaiting validation'}
              </span>
              <span>validation</span>
            </div>
          </article>
          <article className="metric-card">
            <div className="metric-top"><span>VALUE LOSS</span><span className="metric-icon blue"><Activity size={17} /></span></div>
            <div className="metric-value">{latest ? latest.value_loss.toFixed(3) : '—'}</div>
            <div className="metric-foot"><span className="metric-note">Binary cross-entropy</span><span>validation</span></div>
          </article>
          <article className="metric-card">
            <div className="metric-top"><span>POLICY TOP-1</span><span className="metric-icon green"><Sparkles size={17} /></span></div>
            <div className="metric-value">{latest ? <>{(latest.top1 * 100).toFixed(1)}<small>%</small></> : '—'}</div>
            <div className="metric-foot"><span className="metric-note">Exact move match</span><span>validation</span></div>
          </article>
          <article className="metric-card step-card">
            <div className="metric-top"><span>TRAINING STEP</span><span className="metric-icon amber"><BrainCircuit size={17} /></span></div>
            <div className="metric-value">{latest ? Math.round(latest.step).toLocaleString() : '—'}</div>
            <div className="metric-foot"><span className="metric-note">{activeRun?.name ?? 'No active run'}</span><span>latest eval</span></div>
          </article>
        </section>

        <section className="content-grid">
          <article className="panel loss-panel">
            <div className="panel-heading">
              <div>
                <div className="panel-kicker">OPTIMIZATION</div>
                <h2>Validation metrics</h2>
              </div>
              <div className="chart-period"><span className="chart-live-dot" /> {chartData.length} evaluations</div>
            </div>
            {chartData.length ? (
              <div className="chart-wrap">
                <svg className="metrics-chart" viewBox="0 0 780 250" preserveAspectRatio="none" role="img" aria-label="Validation policy loss, value loss, and top-one accuracy over training steps">
                  {[0, 1, 2, 3, 4].map((tick) => {
                    const y = 16 + 194 * tick / 4
                    return <g key={tick}>
                      <line x1="52" x2="744" y1={y} y2={y} stroke="#252934" strokeDasharray="3 5" />
                      <text x="45" y={y + 3} textAnchor="end" className="axis-label">{(lossMax * (1 - tick / 4)).toFixed(1)}</text>
                      <text x="751" y={y + 3} textAnchor="start" className="axis-label">{100 - tick * 25}%</text>
                    </g>
                  })}
                  <path d={linePath('policy_loss')} fill="none" stroke="#a78bfa" strokeWidth="2.2" vectorEffect="non-scaling-stroke" />
                  <path d={linePath('value_loss')} fill="none" stroke="#59b9d1" strokeWidth="2.2" vectorEffect="non-scaling-stroke" />
                  <path d={linePath('top1')} fill="none" stroke="#80c7a2" strokeWidth="2" vectorEffect="non-scaling-stroke" />
                  {chartData.map((metric, index) => (
                    <g key={metric.step}>
                      <circle cx={chartX(index)} cy={chartY(metric.policy_loss, lossMax)} r="3" fill="#a78bfa"><title>Step {metric.step}: policy loss {metric.policy_loss.toFixed(4)}</title></circle>
                      <circle cx={chartX(index)} cy={chartY(metric.value_loss, lossMax)} r="3" fill="#59b9d1"><title>Step {metric.step}: value loss {metric.value_loss.toFixed(4)}</title></circle>
                      <circle cx={chartX(index)} cy={chartY(metric.top1, 1)} r="3" fill="#80c7a2"><title>Step {metric.step}: top-1 {Math.round(metric.top1 * 100)}%</title></circle>
                    </g>
                  ))}
                  <text x="55" y="238" className="axis-label">{Math.round(chartData[0].step).toLocaleString()}</text>
                  <text x="740" y="238" textAnchor="end" className="axis-label">{Math.round(chartData.at(-1)?.step ?? 0).toLocaleString()} steps</text>
                </svg>
                <div className="chart-legend">
                  <span><i className="legend-policy" />Policy loss</span>
                  <span><i className="legend-value" />Value loss</span>
                  <span><i className="legend-accuracy" />Top-1 accuracy</span>
                </div>
              </div>
            ) : (
              <div className="empty-chart">
                <div className="empty-icon"><ChartNoAxesCombined size={21} /></div>
                <h3>{loadingRuns ? 'Looking for training logs…' : 'No validation history yet'}</h3>
                <p>Validation metrics appear here after the trainer reaches its first evaluation step.</p>
                {!loadingRuns && <code>uv run train.py --eval_every 100</code>}
              </div>
            )}
            <div className="panel-caption"><CircleHelp size={13} /> Validation values are logged at each evaluation interval.</div>
          </article>

          <article className="panel position-panel">
            <div className="panel-heading position-heading">
              <div>
                <div className="panel-kicker">POSITION EXPLORER</div>
                <h2>Model evaluation</h2>
              </div>
              <button className="icon-button subtle" onClick={resetBoard} title="Reset to initial position"><RotateCcw size={15} /></button>
            </div>
            <div className="board-frame">
              <Chessboard
                options={{
                  position: fen,
                  boardOrientation: 'white',
                  allowDrawingArrows: false,
                  boardStyle: { borderRadius: '6px', overflow: 'hidden' },
                  darkSquareStyle: { backgroundColor: '#76906f' },
                  lightSquareStyle: { backgroundColor: '#e5e5d8' },
                  onPieceDrop: makeMove,
                }}
              />
            </div>
            <label className="fen-label" htmlFor="fen-input">POSITION FEN</label>
            <div className="fen-entry">
              <input id="fen-input" value={fenInput} onChange={(event) => setFenInput(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') loadFen() }} spellCheck={false} />
              <button className="load-button" onClick={loadFen}>Load</button>
            </div>
            <button className="evaluate-button" onClick={() => void evaluatePosition()} disabled={!selectedCheckpoint || evaluating || fenInput !== fen}>
              {evaluating ? <LoaderCircle size={16} className="spin" /> : <Sparkles size={16} />}
              {evaluating ? 'Evaluating position…' : !selectedCheckpoint ? 'Select a checkpoint to evaluate' : fenInput !== fen ? 'Load the position first' : 'Evaluate with model'}
            </button>

            {evaluation ? (
              <div className="evaluation-result">
                <div className="evaluation-main">
                  <div><span className="eval-label">MODEL WIN CHANCE · {evaluation.side_to_move.toUpperCase()} TO MOVE</span><strong>{Math.round((valueForSide ?? 0) * 100)}<small>%</small></strong></div>
                  <div className="eval-bars" aria-label={`White win chance ${whiteChance} percent`}>
                    <div className="white-bar" style={{ width: `${whiteChance}%` }} />
                    <div className="black-bar" />
                  </div>
                  <div className="eval-bar-labels"><span>White {whiteChance}%</span><span>Black {100 - (whiteChance ?? 0)}%</span></div>
                </div>
                <div className="best-move"><span>POLICY SUGGESTION</span><strong>{evaluation.best_move ?? 'No legal move'}</strong></div>
                <p className="eval-disclaimer">Value is the model’s estimate, not a search-engine score. Early checkpoints may be poorly calibrated.</p>
              </div>
            ) : (
              <div className="evaluation-placeholder"><span className="placeholder-mark"><BrainCircuit size={16} /></span><span>Load a FEN or move pieces, then run an evaluation.</span></div>
            )}
          </article>
        </section>
        <footer className="footer"><span>LEELO TRAINING LAB</span><span>LOCAL INFERENCE · NO DATA LEAVES THIS MACHINE</span></footer>
      </main>
    </div>
  )
}

export default App
