import type { RefObject } from 'react';
import { AlertTriangle, Hand, Loader2, VideoOff } from 'lucide-react';
import type { VisionStatus } from '../core/useVisionEngine';
import type { EffectMetadata } from '../types/effect';

interface CameraStageProps {
  videoRef: RefObject<HTMLVideoElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  activeEffect: EffectMetadata | null;
  status: VisionStatus;
  errorMessage: string | null;
  handsDetected: number;
  debugLandmarks: boolean;
}

const STATUS_LABELS: Record<VisionStatus, string> = {
  idle: 'Idle',
  loading: 'Loading AI Model',
  ready: 'Camera Active',
  error: 'Error',
};

export function CameraStage({
  videoRef,
  canvasRef,
  activeEffect,
  status,
  errorMessage,
  handsDetected,
  debugLandmarks,
}: CameraStageProps) {
  const isReady = status === 'ready';
  const isLoading = status === 'loading';
  const isError = status === 'error';

  return (
    <section className="camera-stage-section" aria-label="Camera viewport">
      <div
        className={`camera-viewport ${isReady ? 'is-active' : ''} ${
          debugLandmarks ? 'is-debug' : ''
        } ${isError ? 'is-error' : ''}`}
      >
        {/* Mirrored webcam video and overlaid VFX/debug canvas */}
        <video
          ref={videoRef}
          className={`stage-media stage-video mirrored ${isReady ? 'is-visible' : ''}`}
          playsInline
          muted
          autoPlay
        />
        <canvas
          ref={canvasRef}
          className="stage-media stage-canvas mirrored"
          aria-label="Hand tracking and VFX overlay canvas"
        />

        {/* Ambient grid, inner hairline frame & electric-blue corner brackets */}
        <div
          className={`stage-backdrop ${isReady ? 'is-hidden' : ''}`}
          aria-hidden="true"
        />
        <div className="stage-inner-frame" aria-hidden="true" />
        <div className="stage-frame-corners" aria-hidden="true">
          <span className="corner top-left" />
          <span className="corner top-right" />
          <span className="corner bottom-left" />
          <span className="corner bottom-right" />
        </div>

        {/* Top HUD (NOT mirrored) */}
        <div className="stage-hud-top">
          {activeEffect ? (
            <div
              key={activeEffect.id}
              className="hud-effect-info"
              aria-live="polite"
            >
              <span className="hud-anime-tag">{activeEffect.anime}</span>
              <h2 className="hud-effect-name">{activeEffect.name}</h2>
            </div>
          ) : null}

          <div className="hud-top-right">
            <div
              className={`hud-hands-pill ${handsDetected > 0 ? 'has-hands' : ''}`}
              aria-live="polite"
            >
              <Hand size={13} aria-hidden="true" />
              <span>Hands: [{handsDetected}/2]</span>
            </div>
            <div
              className="hud-meta-pill"
              title="Camera video and canvas are mirrored horizontally"
            >
              MIRRORED
            </div>
          </div>
        </div>

        {/* Center placeholder / loading / error overlay (NOT mirrored) */}
        {!isReady && (
          <div className="stage-center">
            {isLoading && (
              <div className="sim-feed-content">
                <div className="sim-icon-ring is-active" aria-hidden="true">
                  <Loader2 size={26} className="spin-icon" />
                </div>
                <p className="sim-heading">Loading AI Model &amp; Camera...</p>
                <p className="sim-subtext">
                  Initializing MediaPipe HandLandmarker and requesting webcam access.
                </p>
              </div>
            )}

            {isError && (
              <div className="sim-feed-content">
                <div className="sim-icon-ring is-error" aria-hidden="true">
                  <AlertTriangle size={26} />
                </div>
                <p className="sim-heading is-error-heading">Camera Unavailable</p>
                <p className="sim-subtext sim-error-text">
                  {errorMessage ?? 'Unable to start the camera or hand tracking model.'}
                </p>
              </div>
            )}

            {status === 'idle' && (
              <div className="sim-feed-content">
                <div className="sim-icon-ring" aria-hidden="true">
                  <VideoOff size={26} />
                </div>
                <p className="sim-heading">Camera Feed Standby</p>
                <p className="sim-subtext">
                  Toggle <strong>Camera ON</strong> below to start the webcam and
                  real-time MediaPipe hand tracking.
                </p>
              </div>
            )}
          </div>
        )}

        {/* Bottom status bar (NOT mirrored) */}
        <div className="stage-hud-bottom" aria-label="Stage mode status">
          <div
            className={`stage-pill ${isReady ? 'is-on' : ''} ${
              isLoading ? 'is-loading' : ''
            } ${isError ? 'is-error' : ''}`}
          >
            <span className="stage-pill-dot" aria-hidden="true" />
            <span>Status: {STATUS_LABELS[status]}</span>
          </div>
          <div
            className={`stage-pill stage-pill-hands-dup ${
              handsDetected > 0 ? 'is-on' : ''
            }`}
          >
            <span className="stage-pill-dot" aria-hidden="true" />
            <span>Hands: [{handsDetected}/2]</span>
          </div>
          <div className={`stage-pill ${debugLandmarks ? 'is-on' : ''}`}>
            <span className="stage-pill-dot" aria-hidden="true" />
            <span>Debug Landmarks: {debugLandmarks ? 'ON' : 'OFF'}</span>
          </div>
        </div>
      </div>
    </section>
  );
}
