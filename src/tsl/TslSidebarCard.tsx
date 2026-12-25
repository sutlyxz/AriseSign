import { useCallback, useState } from 'react';
import {
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Hand,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
  Undo2,
  Volume2,
  X,
} from 'lucide-react';
import { speakThaiText, type UseTslTranslatorResult } from './useTslTranslator';
import './TslSidebarCard.css';

interface TslSidebarCardProps {
  tsl: UseTslTranslatorResult;
}

export function TslSidebarCard({ tsl }: TslSidebarCardProps) {
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [copied, setCopied] = useState(false);

  const {
    status,
    errorMessage,
    modelLabel,
    handsFreeConfirmEnabled,
    setHandsFreeConfirmEnabled,
    pendingCandidate,
    pendingRemainingMs,
    confirmPending,
    cancelPending,
    settings,
    setSettings,
    resetSettings,
    prediction,
    gateDecision,
    debug,
    tokens,
    removeToken,
    undoToken,
    clearTokens,
  } = tsl;

  const sentenceText = tokens.map((t) => t.displayTh).join(' ');

  const handleCopy = useCallback(async () => {
    if (!sentenceText) return;
    try {
      await navigator.clipboard.writeText(sentenceText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch {
      // Ignore clipboard errors
    }
  }, [sentenceText]);

  const shoulderAligned =
    debug.lShoulderX !== null &&
    debug.rShoulderX !== null &&
    debug.lShoulderX > debug.rShoulderX;

  return (
    <aside
      className="effect-sidebar"
      aria-label="TSL-51 Thai Sign Language Translator"
    >
      <section className="sidebar-card tsl-sidebar-card">
        <div className="sidebar-card-header">
          <div className="sidebar-heading-row">
            <Hand
              size={16}
              className="sidebar-heading-icon"
              aria-hidden="true"
            />
            <h2 className="sidebar-heading">Translator</h2>
          </div>
        </div>

        <div className="tsl-side-scroll">
          {errorMessage && (
            <div className="tsl-side-error" role="alert">
              {errorMessage}
            </div>
          )}

          {/* Live Top-1 Hero + Gate Status */}
          <div className="tsl-side-hero">
            <div className="tsl-side-hero-top">
              <span className="tsl-side-hero-label">คำแปลปัจจุบัน</span>
              {gateDecision && (
                <span
                  className={`tsl-side-gate ${
                    gateDecision.reason === 'committed'
                      ? 'is-committed'
                      : gateDecision.reason.startsWith('voting')
                        ? 'is-voting'
                        : ''
                  }`}
                >
                  {gateDecision.reason}
                </span>
              )}
            </div>
            <div className="tsl-side-hero-word">
              {status !== 'ready'
                ? 'เปิดกล้องเพื่อเริ่มแปล'
                : prediction
                  ? prediction.top1.displayTh
                  : 'กำลังเก็บเฟรม...'}
            </div>
          </div>

          {/* Top-3 + null_act Bars */}
          <div className="tsl-side-bars">
            {(prediction?.top3 ?? []).map((item, idx) => (
              <div key={item.classId} className="tsl-side-bar-row">
                <div className="tsl-side-bar-label">
                  <span className="tsl-side-rank">#{idx + 1}</span>
                  <span className="tsl-side-word">{item.displayTh}</span>
                  <span className="tsl-side-pct">{(item.prob * 100).toFixed(0)}%</span>
                </div>
                <div className="tsl-side-track">
                  <div
                    className={`tsl-side-fill ${idx === 0 ? 'is-top1' : ''}`}
                    style={{ width: `${Math.min(100, item.prob * 100)}%` }}
                  />
                </div>
              </div>
            ))}

            <div className="tsl-side-bar-row is-null">
              <div className="tsl-side-bar-label">
                <span className="tsl-side-rank">NULL</span>
                <span className="tsl-side-word">null_act</span>
                <span className="tsl-side-pct">
                  {prediction ? `${(prediction.pNull * 100).toFixed(0)}%` : '0%'}
                </span>
              </div>
              <div className="tsl-side-track">
                <div
                  className="tsl-side-fill is-null"
                  style={{
                    width: `${Math.min(100, (prediction?.pNull ?? 0) * 100)}%`,
                  }}
                />
              </div>
            </div>
          </div>

          {/* Hands-Free Pending Confirmation Card */}
          {pendingCandidate && (
            <div className="tsl-side-pending" role="status" aria-live="polite">
              <div className="tsl-side-pending-head">
                <div className="tsl-side-pending-word-wrap">
                  <span className="tsl-side-pending-badge">รอยืนยัน</span>
                  <strong className="tsl-side-pending-word">
                    {pendingCandidate.displayTh}
                  </strong>
                  <span className="tsl-side-pending-pct">
                    {(pendingCandidate.prob * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="tsl-side-pending-actions">
                  <button
                    type="button"
                    className="tsl-side-pending-btn is-confirm"
                    onClick={confirmPending}
                    title="ยืนยันคำนี้"
                    aria-label="ยืนยันคำนี้"
                  >
                    <Check size={12} />
                  </button>
                  <button
                    type="button"
                    className="tsl-side-pending-btn is-cancel"
                    onClick={cancelPending}
                    title="ยกเลิกคำนี้"
                    aria-label="ยกเลิกคำนี้"
                  >
                    <X size={12} />
                  </button>
                </div>
              </div>
              <div className="tsl-side-pending-track">
                <div
                  className="tsl-side-pending-fill"
                  style={{
                    width: `${Math.min(
                      100,
                      Math.max(0, (pendingRemainingMs / pendingCandidate.durationMs) * 100)
                    )}%`,
                  }}
                />
              </div>
              <div className="tsl-side-pending-hint">
                <span>พยักหน้า = ยืนยัน · ส่ายหน้า = ยกเลิก</span>
                <span>{(pendingRemainingMs / 1000).toFixed(1)}s</span>
              </div>
            </div>
          )}

          {/* Thai Sentence Builder */}
          <div className="tsl-side-sentence">
            <div className="tsl-side-sentence-head">
              <span>ประโยค ({tokens.length})</span>
              <div className="tsl-side-actions">
                <button
                  type="button"
                  className="tsl-side-icon-btn"
                  onClick={undoToken}
                  disabled={tokens.length === 0}
                  title="Undo"
                >
                  <Undo2 size={12} />
                </button>
                <button
                  type="button"
                  className="tsl-side-icon-btn"
                  onClick={clearTokens}
                  disabled={tokens.length === 0}
                  title="Clear"
                >
                  <Trash2 size={12} />
                </button>
                <button
                  type="button"
                  className="tsl-side-icon-btn"
                  onClick={() => void handleCopy()}
                  disabled={tokens.length === 0}
                  title="Copy"
                >
                  {copied ? <Check size={12} /> : <Copy size={12} />}
                </button>
              </div>
            </div>

            <div className="tsl-side-token-box">
              {tokens.length === 0 ? (
                <span className="tsl-side-empty">ทำท่าภาษามือไทยหน้ากล้องเพื่อสะสมคำ</span>
              ) : (
                <div className="tsl-side-tokens">
                  {tokens.map((t, idx) => (
                    <span key={t.id} className="tsl-side-token-wrap">
                      <span className="tsl-side-token">{t.displayTh}</span>
                      <button
                        type="button"
                        className="tsl-side-token-remove"
                        onClick={() => removeToken(idx)}
                        aria-label={`ลบคำว่า ${t.displayTh}`}
                        title="ลบคำนี้"
                      >
                        ×
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>

            {tokens.length > 0 && (
              <button
                type="button"
                className="tsl-side-speak-btn"
                onClick={() => speakThaiText(sentenceText)}
              >
                <Volume2 size={12} />
                <span>อ่านทั้งประโยค</span>
              </button>
            )}
          </div>

          {/* Collapsible Debug & Guardrails */}
          <div className="tsl-side-advanced">
            <button
              type="button"
              className="tsl-side-collapse-btn"
              onClick={() => setShowAdvanced((v) => !v)}
            >
              <span className="tsl-side-collapse-title">
                <SlidersHorizontal size={12} />
                <span>Debug &amp; Guardrails</span>
              </span>
              {showAdvanced ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            </button>

            {showAdvanced && (
              <div className="tsl-side-drawer">
                <div className="tsl-side-telemetry-line">
                  Model: <strong>{modelLabel}</strong>
                </div>
                <div className="tsl-side-debug-grid">
                  <div>
                    <span>L/R Shoulder</span>
                    <strong className={shoulderAligned ? 'is-ok' : 'is-warn'}>
                      {debug.lShoulderX !== null && debug.rShoulderX !== null
                        ? `${debug.lShoulderX.toFixed(2)} / ${debug.rShoulderX.toFixed(2)}`
                        : '—'}
                    </strong>
                  </div>
                  <div>
                    <span>Hands L/R</span>
                    <strong>
                      {debug.lhPresent} / {debug.rhPresent}
                    </strong>
                  </div>
                  <div>
                    <span>Motion</span>
                    <strong>{debug.motionEnergy.toFixed(3)}</strong>
                  </div>
                  <div>
                    <span>Buf Frames</span>
                    <strong>{debug.bufferFrames}</strong>
                  </div>
                  <div>
                    <span>Input FPS</span>
                    <strong>{debug.inputFps.toFixed(1)} fps</strong>
                  </div>
                  <div>
                    <span>Hand / Face</span>
                    <strong
                      className={
                        debug.handPresentRatio >= settings.minHandPresentRatio
                          ? 'is-ok'
                          : 'is-warn'
                      }
                    >
                      {(debug.handPresentRatio * 100).toFixed(0)}% /{' '}
                      {(debug.facePresentRatio * 100).toFixed(0)}%
                    </strong>
                  </div>
                  <div>
                    <span>Pose Z (med/rng)</span>
                    <strong>
                      {debug.poseZMed !== null &&
                      debug.poseZMin !== null &&
                      debug.poseZMax !== null
                        ? `${debug.poseZMed.toFixed(2)} [${debug.poseZMin.toFixed(2)},${debug.poseZMax.toFixed(2)}]`
                        : '—'}
                    </strong>
                  </div>
                  <div>
                    <span>Hand Z (med/rng)</span>
                    <strong>
                      {debug.handZMed !== null &&
                      debug.handZMin !== null &&
                      debug.handZMax !== null
                        ? `${debug.handZMed.toFixed(2)} [${debug.handZMin.toFixed(2)},${debug.handZMax.toFixed(2)}]`
                        : '—'}
                    </strong>
                  </div>
                </div>

                <label className="tsl-side-checkbox">
                  <input
                    type="checkbox"
                    checked={handsFreeConfirmEnabled}
                    onChange={(e) => setHandsFreeConfirmEnabled(e.target.checked)}
                  />
                  <span>Hands-Free Confirm (พยักหน้า/ส่ายหน้า)</span>
                </label>

                <label className="tsl-side-checkbox">
                  <input
                    type="checkbox"
                    checked={settings.mergeVariants}
                    onChange={(e) =>
                      setSettings((s) => ({ ...s, mergeVariants: e.target.checked }))
                    }
                  />
                  <span>Merge Variant Probs (base word)</span>
                </label>

                <label className="tsl-side-slider">
                  <span>Window: {settings.windowMs} ms</span>
                  <input
                    type="range"
                    min={1500}
                    max={3500}
                    step={100}
                    value={settings.windowMs}
                    onChange={(e) =>
                      setSettings((s) => ({ ...s, windowMs: Number(e.target.value) }))
                    }
                  />
                </label>

                <label className="tsl-side-slider">
                  <span>Conf ≥ {(settings.confThreshold * 100).toFixed(0)}%</span>
                  <input
                    type="range"
                    min={0.4}
                    max={0.95}
                    step={0.05}
                    value={settings.confThreshold}
                    onChange={(e) =>
                      setSettings((s) => ({ ...s, confThreshold: Number(e.target.value) }))
                    }
                  />
                </label>

                <label className="tsl-side-slider">
                  <span>Margin ≥ {(settings.marginThreshold * 100).toFixed(0)}%</span>
                  <input
                    type="range"
                    min={0.05}
                    max={0.5}
                    step={0.05}
                    value={settings.marginThreshold}
                    onChange={(e) =>
                      setSettings((s) => ({
                        ...s,
                        marginThreshold: Number(e.target.value),
                      }))
                    }
                  />
                </label>

                <label className="tsl-side-slider">
                  <span>Max p_null ≤ {(settings.maxNullProb * 100).toFixed(0)}%</span>
                  <input
                    type="range"
                    min={0.05}
                    max={0.6}
                    step={0.05}
                    value={settings.maxNullProb}
                    onChange={(e) =>
                      setSettings((s) => ({ ...s, maxNullProb: Number(e.target.value) }))
                    }
                  />
                </label>

                <label className="tsl-side-slider">
                  <span>Votes: {settings.stabilityVotes} · Cooldown: {settings.cooldownMs}ms</span>
                  <input
                    type="range"
                    min={1}
                    max={6}
                    step={1}
                    value={settings.stabilityVotes}
                    onChange={(e) =>
                      setSettings((s) => ({
                        ...s,
                        stabilityVotes: Number(e.target.value),
                      }))
                    }
                  />
                </label>

                <label className="tsl-side-slider">
                  <span>Min Motion: {settings.minMotion.toFixed(3)}</span>
                  <input
                    type="range"
                    min={0}
                    max={0.06}
                    step={0.005}
                    value={settings.minMotion}
                    onChange={(e) =>
                      setSettings((s) => ({ ...s, minMotion: Number(e.target.value) }))
                    }
                  />
                </label>

                <button
                  type="button"
                  className="tsl-side-speak-btn"
                  onClick={resetSettings}
                >
                  <RotateCcw size={12} />
                  <span>Reset Defaults</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </section>
    </aside>
  );
}
