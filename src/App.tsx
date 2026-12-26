import { useCallback, useEffect, useRef, useState } from 'react';
import { CameraStage } from './components/CameraStage';
import { ControlPanel } from './components/ControlPanel';
import { EffectSelector } from './components/EffectSelector';
import { Header } from './components/Header';
import { HyperModeModal } from './components/HyperModeModal';
import {
  isGlobalSoundEnabled,
  setGlobalSoundEnabled,
} from './core/audioManager';
import { useVisionEngine } from './core/useVisionEngine';
import { EFFECTS_LIST } from './data/effectsList';
import { TslSidebarCard } from './tsl/TslSidebarCard';
import { useTslTranslator } from './tsl/useTslTranslator';
import './App.css';

export function App() {
  const [hyperMode, setHyperMode] = useState<boolean>(false);
  const [isHyperModalOpen, setIsHyperModalOpen] = useState<boolean>(false);
  const [isCameraOn, setIsCameraOn] = useState<boolean>(false);
  const [debugLandmarks, setDebugLandmarks] = useState<boolean>(true);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(() =>
    isGlobalSoundEnabled()
  );
  const [snapshotSaved, setSnapshotSaved] = useState<boolean>(false);
  const snapshotTimerRef = useRef<number | null>(null);

  const tsl = useTslTranslator(isCameraOn, !hyperMode);

  const {
    videoRef,
    canvasRef,
    status,
    errorMessage,
    handsDetected,
    activeEffectId,
  } = useVisionEngine({
    isActive: isCameraOn,
    showDebug: debugLandmarks,
    soundEnabled,
    enableVfx: hyperMode,
    accentColor: hyperMode ? '#ff7722' : '#4da6ff',
    onVisionTick: tsl.pushFrame,
  });

  const activeEffect =
    hyperMode && activeEffectId
      ? EFFECTS_LIST.find((effect) => effect.id === activeEffectId) ?? null
      : null;

  useEffect(() => {
    setGlobalSoundEnabled(soundEnabled);
  }, [soundEnabled]);

  useEffect(() => {
    document.documentElement.dataset.hyperMode = hyperMode ? 'true' : 'false';
  }, [hyperMode]);

  useEffect(() => {
    return () => {
      if (snapshotTimerRef.current !== null) {
        window.clearTimeout(snapshotTimerRef.current);
      }
    };
  }, []);

  const handleCaptureSnapshot = useCallback(() => {
    const video = videoRef.current;
    const overlayCanvas = canvasRef.current;
    if (!video || !overlayCanvas || status !== 'ready') return;

    const width = video.videoWidth || overlayCanvas.width;
    const height = video.videoHeight || overlayCanvas.height;
    if (width <= 0 || height <= 0) return;

    const offscreen = document.createElement('canvas');
    offscreen.width = width;
    offscreen.height = height;
    const ctx = offscreen.getContext('2d');
    if (!ctx) return;

    // Mirror horizontally to match the CSS-mirrored `<video>` and `<canvas>` stage.
    ctx.save();
    ctx.translate(width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, width, height);
    ctx.drawImage(overlayCanvas, 0, 0, width, height);
    ctx.restore();

    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const link = document.createElement('a');
    link.download = `anime-vfx-${activeEffect?.id ?? 'capture'}-${stamp}.png`;
    link.href = offscreen.toDataURL('image/png');
    link.click();

    setSnapshotSaved(true);
    if (snapshotTimerRef.current !== null) {
      window.clearTimeout(snapshotTimerRef.current);
    }
    snapshotTimerRef.current = window.setTimeout(() => {
      setSnapshotSaved(false);
      snapshotTimerRef.current = null;
    }, 1400);
  }, [videoRef, canvasRef, status, activeEffect?.id]);

  const handleToggleHyperMode = useCallback(() => {
    if (hyperMode) {
      setHyperMode(false);
    } else {
      setIsHyperModalOpen(true);
    }
  }, [hyperMode]);

  const handleHyperAuthSuccess = useCallback(() => {
    setIsHyperModalOpen(false);
    setHyperMode(true);
  }, []);

  const handleHyperModalClose = useCallback(() => {
    setIsHyperModalOpen(false);
  }, []);

  return (
    <div
      className={`studio-app ${hyperMode ? 'hyper-mode' : ''}`}
      data-hyper-mode={hyperMode ? 'true' : 'false'}
    >
      <div className="studio-shell">
        <Header
          hyperMode={hyperMode}
          onToggleHyperMode={handleToggleHyperMode}
        />

        <main className="studio-main">
          <CameraStage
            videoRef={videoRef}
            canvasRef={canvasRef}
            activeEffect={activeEffect}
            status={status}
            errorMessage={errorMessage}
            handsDetected={handsDetected}
            debugLandmarks={debugLandmarks}
          />

          <div className="studio-side-panel">
            {hyperMode ? (
              <EffectSelector
                effects={EFFECTS_LIST}
                activeEffectId={activeEffectId}
              />
            ) : (
              <TslSidebarCard tsl={tsl} />
            )}
            <ControlPanel
              isCameraOn={isCameraOn}
              debugLandmarks={debugLandmarks}
              soundEnabled={soundEnabled}
              canCaptureSnapshot={status === 'ready'}
              snapshotSaved={snapshotSaved}
              onToggleCamera={() => setIsCameraOn((prev) => !prev)}
              onToggleDebugLandmarks={() => setDebugLandmarks((prev) => !prev)}
              onToggleSound={() => setSoundEnabled((prev) => !prev)}
              onCaptureSnapshot={handleCaptureSnapshot}
            />
          </div>
        </main>
      </div>

      <HyperModeModal
        isOpen={isHyperModalOpen}
        onSuccess={handleHyperAuthSuccess}
        onClose={handleHyperModalClose}
      />
    </div>
  );
}

export default App;
