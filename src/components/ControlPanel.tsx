import {
  Camera,
  Check,
  Hand,
  Video,
  VideoOff,
  Volume2,
  VolumeX,
} from 'lucide-react';

interface ControlPanelProps {
  isCameraOn: boolean;
  debugLandmarks: boolean;
  soundEnabled: boolean;
  canCaptureSnapshot: boolean;
  snapshotSaved: boolean;
  onToggleCamera: () => void;
  onToggleDebugLandmarks: () => void;
  onToggleSound: () => void;
  onCaptureSnapshot: () => void;
}

export function ControlPanel({
  isCameraOn,
  debugLandmarks,
  soundEnabled,
  canCaptureSnapshot,
  snapshotSaved,
  onToggleCamera,
  onToggleDebugLandmarks,
  onToggleSound,
  onCaptureSnapshot,
}: ControlPanelProps) {
  return (
    <section className="control-panel" aria-label="Stage controls">
      <button
        type="button"
        className={`control-btn control-btn-primary ${isCameraOn ? 'is-active' : ''}`}
        onClick={onToggleCamera}
        aria-pressed={isCameraOn}
      >
        <span className="control-btn-top">
          {isCameraOn ? <Video size={18} /> : <VideoOff size={18} />}
          <span className="control-state">{isCameraOn ? 'ON' : 'OFF'}</span>
        </span>
        <span className="control-label">Camera</span>
        <span className="control-hint">Live webcam feed</span>
      </button>

      <button
        type="button"
        className={`control-btn ${debugLandmarks ? 'is-active' : ''}`}
        onClick={onToggleDebugLandmarks}
        aria-pressed={debugLandmarks}
      >
        <span className="control-btn-top">
          <Hand size={17} />
          <span className="control-state">{debugLandmarks ? 'ON' : 'OFF'}</span>
        </span>
        <span className="control-label">
          <span className="control-label-full">Debug Landmarks</span>
          <span className="control-label-short">Debug</span>
        </span>
        <span className="control-hint">Hand skeleton overlay</span>
      </button>

      <button
        type="button"
        className={`control-btn ${soundEnabled ? 'is-active' : ''}`}
        onClick={onToggleSound}
        aria-pressed={soundEnabled}
        aria-label={
          soundEnabled
            ? 'Sound ON — click to mute all SFX and TTS audio'
            : 'Sound OFF — click to unmute all SFX and TTS audio'
        }
        title={
          soundEnabled
            ? 'Sound ON (Mute all SFX & TTS)'
            : 'Sound OFF (Unmute all SFX & TTS)'
        }
      >
        <span className="control-btn-top">
          {soundEnabled ? <Volume2 size={17} /> : <VolumeX size={17} />}
          <span className="control-state">{soundEnabled ? 'ON' : 'OFF'}</span>
        </span>
        <span className="control-label">
          <span className="control-label-full">Sound</span>
          <span className="control-label-short">Sound</span>
        </span>
        <span className="control-hint">
          {soundEnabled ? 'SFX & TTS enabled' : 'All audio muted'}
        </span>
      </button>

      <button
        type="button"
        className={`control-btn control-btn-snapshot ${snapshotSaved ? 'is-active' : ''}`}
        onClick={onCaptureSnapshot}
        disabled={!canCaptureSnapshot}
      >
        <span className="control-btn-top">
          {snapshotSaved ? <Check size={17} /> : <Camera size={17} />}
          <span className="control-state">
            {snapshotSaved ? 'SAVED' : 'PNG'}
          </span>
        </span>
        <span className="control-label">
          <span className="control-label-full">Snapshot</span>
          <span className="control-label-short">Snap</span>
        </span>
        <span className="control-hint">
          {canCaptureSnapshot ? 'Save frame + VFX' : 'Turn camera ON'}
        </span>
      </button>
    </section>
  );
}
