import {behaviorStateLabels, numberText} from '@driver-monitor/shared';
import type {BehaviorState4, MonitorSnapshot} from '@driver-monitor/shared';

function metricNumber(value: number | string | null | undefined): number | null {
  if (value == null || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

export function BehaviorPanel({snapshot, stale}: {snapshot: MonitorSnapshot | null; stale: boolean}) {
  const m = snapshot?.quality.metrics;
  const rawState = typeof m?.behavior_state === 'string' ? (m.behavior_state as BehaviorState4) : null;
  if (!rawState) return null;
  const risk = metricNumber(m?.fixation_risk);
  const riskPct = risk == null ? null : Math.max(0, Math.min(100, Math.round(risk * 100)));
  const fixState = typeof m?.fixation_state === 'string' ? m.fixation_state : 'UNKNOWN';
  const noBlink = metricNumber(m?.no_blink_seconds);
  const perclos = metricNumber(m?.rolling_perclos);
  const nodCount = metricNumber(m?.nodding_count);
  const bClass = rawState === 'MICROSLEEP_CLOSED' || rawState === 'MICROSLEEP_OPEN' ? 'alert'
    : rawState === 'CUMULATIVE_FATIGUE' ? 'warning' : rawState === 'NORMAL_BLINK' ? 'normal' : 'unknown';
  const rClass = riskPct == null ? 'unknown' : riskPct >= 80 ? 'alert' : riskPct >= 65 ? 'warning' : 'normal';
  const fixTag = fixState === 'ALERT' ? 'Cảnh báo ngủ trắng'
    : fixState === 'WARNING' ? 'Đang đứng nhìn' : fixState === 'NORMAL' ? 'Bình thường' : 'Chưa đủ cửa sổ';
  return (
    <div className={`behavior-grid ${stale ? 'stale-data' : ''}`}>
      <section className="card behavior-card">
        <div className="card-kicker">PHÂN LOẠI 4 TRẠNG THÁI</div>
        <div className={`behavior-badge ${bClass}`}>{behaviorStateLabels[rawState] || rawState}</div>
        <p>PERCLOS 5s: {perclos == null ? '—' : `${Math.round(perclos * 100)}%`} · Gật đầu (30s): {nodCount == null ? '—' : nodCount} lần</p>
      </section>
      <section className="card behavior-card">
        <div className="card-kicker">FIXATION RISK (NGỦ TRẮNG)</div>
        <div className="fixation-row">
          <strong className={`fixation-score ${rClass}`}>{riskPct == null ? '—' : `${riskPct}%`}</strong>
          <span className={`fixation-tag ${rClass}`}>{fixTag}</span>
        </div>
        <div className="fixation-bar"><i className={rClass} style={{width: `${riskPct ?? 0}%`}} /></div>
        <p>Không chớp: {numberText(noBlink, 1)} s</p>
      </section>
    </div>
  );
}
