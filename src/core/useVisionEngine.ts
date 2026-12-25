import { useCallback, useEffect, useRef, useState, type RefObject } from 'react';
import {
  DrawingUtils,
  FilesetResolver,
  HandLandmarker,
  type HandLandmarkerResult,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import { DEFAULT_ACCENT_COLOR, EFFECTS_LIST } from '../data/effectsList';
import { getEffectsByPriority } from '../effects/registry';
import type { AnimeEffect, EffectContext, VisionFrame } from '../types/effect';
import { AudioManager } from './audioManager';
import { ParticleSystem } from './particleSystem';

export type VisionStatus = 'idle' | 'loading' | 'ready' | 'error';

export interface UseVisionEngineOptions {
  isActive: boolean;
  showDebug: boolean;
  soundEnabled: boolean;
  enableVfx?: boolean;
  accentColor?: string;
  onVisionTick?: (
    video: HTMLVideoElement,
    handResult: HandLandmarkerResult,
    timestampMs: number
  ) => void;
}

export interface UseVisionEngineResult {
  videoRef: RefObject<HTMLVideoElement | null>;
  canvasRef: RefObject<HTMLCanvasElement | null>;
  latestLandmarksRef: RefObject<NormalizedLandmark[][]>;
  status: VisionStatus;
  errorMessage: string | null;
  handsDetected: number;
  activeEffectId: string | null;
}

const WASM_BASE_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const MAX_HANDS = 2;
const MAX_PARTICLES = 500;
const EFFECT_ACCENT_BY_ID = new Map(
  EFFECTS_LIST.map((effect) => [effect.id, effect.accentColor])
);

function getFriendlyErrorMessage(error: unknown): string {
  if (error instanceof DOMException) {
    switch (error.name) {
      case 'NotAllowedError':
      case 'PermissionDeniedError':
        return 'Camera permission was denied. Please allow camera access in your browser settings and try again.';
      case 'NotFoundError':
      case 'DevicesNotFoundError':
        return 'No camera device was found. Please connect a webcam and try again.';
      case 'NotReadableError':
      case 'TrackStartError':
        return 'Your camera is currently in use by another application. Close it and try again.';
      case 'OverconstrainedError':
        return 'The requested camera resolution is not supported by your device.';
      default:
        return error.message || 'Unable to access the camera.';
    }
  }

  if (error instanceof Error) {
    return error.message || 'Failed to initialize camera or MediaPipe HandLandmarker.';
  }

  return 'An unexpected error occurred while starting the vision engine.';
}

async function createHandLandmarker(): Promise<HandLandmarker> {
  const vision = await FilesetResolver.forVisionTasks(WASM_BASE_URL);

  const sharedOptions = {
    runningMode: 'VIDEO' as const,
    numHands: MAX_HANDS,
    minHandDetectionConfidence: 0.22,
    minHandPresenceConfidence: 0.22,
    minTrackingConfidence: 0.20,
  };

  try {
    return await HandLandmarker.createFromOptions(vision, {
      ...sharedOptions,
      baseOptions: {
        modelAssetPath: HAND_MODEL_URL,
        delegate: 'GPU',
      },
    });
  } catch (gpuError) {
    console.warn(
      '[VisionEngine] GPU delegate unavailable, falling back to CPU delegate.',
      gpuError
    );
    return await HandLandmarker.createFromOptions(vision, {
      ...sharedOptions,
      baseOptions: {
        modelAssetPath: HAND_MODEL_URL,
        delegate: 'CPU',
      },
    });
  }
}

export function useVisionEngine({
  isActive,
  showDebug,
  soundEnabled,
  enableVfx = true,
  accentColor,
  onVisionTick,
}: UseVisionEngineOptions): UseVisionEngineResult {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafIdRef = useRef<number | null>(null);
  const drawingUtilsRef = useRef<DrawingUtils | null>(null);
  const drawingCtxRef = useRef<CanvasRenderingContext2D | null>(null);
  const particleSystemRef = useRef<ParticleSystem | null>(null);
  const audioManagerRef = useRef<AudioManager | null>(null);

  const latestLandmarksRef = useRef<NormalizedLandmark[][]>([]);
  const handsCountRef = useRef<number>(0);
  const lastVideoTimeRef = useRef<number>(-1);
  const lastTimestampRef = useRef<number>(0);
  const lastFrameTimeRef = useRef<number>(0);

  const activeEffectRef = useRef<AnimeEffect | null>(null);
  const reportedEffectIdRef = useRef<string | null>(null);

  const showDebugRef = useRef<boolean>(showDebug);
  const soundEnabledRef = useRef<boolean>(soundEnabled);
  const enableVfxRef = useRef<boolean>(enableVfx);
  const accentColorRef = useRef<string>(accentColor || DEFAULT_ACCENT_COLOR);
  const onVisionTickRef = useRef(onVisionTick);

  const [engineStatus, setEngineStatus] = useState<VisionStatus>('idle');
  const [engineError, setEngineError] = useState<string | null>(null);
  const [engineHandsDetected, setEngineHandsDetected] = useState<number>(0);
  const [engineActiveEffectId, setEngineActiveEffectId] = useState<string | null>(
    null
  );

  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const stopCameraAndLoop = useCallback(() => {
    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }

    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }

    const video = videoRef.current;
    if (video) {
      video.pause();
      video.srcObject = null;
    }

    latestLandmarksRef.current = [];
    lastVideoTimeRef.current = -1;
    lastTimestampRef.current = 0;
    lastFrameTimeRef.current = 0;
    handsCountRef.current = 0;

    for (const effect of getEffectsByPriority()) {
      effect.reset?.();
    }
    activeEffectRef.current = null;
    if (reportedEffectIdRef.current !== null) {
      reportedEffectIdRef.current = null;
      setEngineActiveEffectId(null);
    }

    audioManagerRef.current?.stopAll();
    particleSystemRef.current?.clear();
    clearCanvas();
  }, [clearCanvas]);

  useEffect(() => {
    showDebugRef.current = showDebug;
  }, [showDebug]);

  useEffect(() => {
    onVisionTickRef.current = onVisionTick;
  }, [onVisionTick]);

  useEffect(() => {
    enableVfxRef.current = enableVfx;
    if (!enableVfx) {
      for (const effect of getEffectsByPriority()) {
        effect.reset?.();
      }
      activeEffectRef.current = null;
      if (reportedEffectIdRef.current !== null) {
        reportedEffectIdRef.current = null;
        setEngineActiveEffectId(null);
      }
      audioManagerRef.current?.stopAll();
      particleSystemRef.current?.clear();
      clearCanvas();
    }
  }, [enableVfx, clearCanvas]);

  useEffect(() => {
    soundEnabledRef.current = soundEnabled;
    if (!audioManagerRef.current) {
      audioManagerRef.current = new AudioManager(!soundEnabled);
    } else {
      audioManagerRef.current.setMuted(!soundEnabled);
    }
  }, [soundEnabled]);

  useEffect(() => {
    accentColorRef.current = accentColor || DEFAULT_ACCENT_COLOR;
  }, [accentColor]);

  // Close the MediaPipe HandLandmarker instance when the component unmounts.
  useEffect(() => {
    return () => {
      stopCameraAndLoop();
      if (landmarkerRef.current) {
        landmarkerRef.current.close();
        landmarkerRef.current = null;
      }
      if (audioManagerRef.current) {
        audioManagerRef.current.dispose();
        audioManagerRef.current = null;
      }
    };
  }, [stopCameraAndLoop]);

  useEffect(() => {
    if (!isActive) {
      stopCameraAndLoop();
      return;
    }

    let cancelled = false;

    const runDetectionLoop = () => {
      if (cancelled) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;
      const landmarker = landmarkerRef.current;

      if (
        video &&
        canvas &&
        landmarker &&
        video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
        video.videoWidth > 0 &&
        video.videoHeight > 0
      ) {
        if (
          canvas.width !== video.videoWidth ||
          canvas.height !== video.videoHeight
        ) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        const now = performance.now();
        const deltaTime =
          lastFrameTimeRef.current > 0
            ? Math.min(Math.max((now - lastFrameTimeRef.current) / 1000, 0.001), 0.05)
            : 1 / 60;
        lastFrameTimeRef.current = now;

        if (video.currentTime !== lastVideoTimeRef.current) {
          lastVideoTimeRef.current = video.currentTime;

          const timestamp =
            now > lastTimestampRef.current ? now : lastTimestampRef.current + 1;
          lastTimestampRef.current = timestamp;

          const result = landmarker.detectForVideo(video, timestamp);
          onVisionTickRef.current?.(video, result, timestamp);
          const landmarksList = result.landmarks ?? [];
          latestLandmarksRef.current = landmarksList;

          if (landmarksList.length !== handsCountRef.current) {
            handsCountRef.current = landmarksList.length;
            setEngineHandsDetected(landmarksList.length);
          }
        }

        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);

          const landmarksList = latestLandmarksRef.current;

          if (enableVfxRef.current) {
            if (!particleSystemRef.current) {
              particleSystemRef.current = new ParticleSystem(MAX_PARTICLES);
            }
            if (!audioManagerRef.current) {
              audioManagerRef.current = new AudioManager(!soundEnabledRef.current);
            }
            const particles = particleSystemRef.current;
            const audio = audioManagerRef.current;

            const frame: VisionFrame = {
              timestamp: now,
              deltaTime,
              width: canvas.width,
              height: canvas.height,
              landmarks: landmarksList,
            };

            const effectCtx: EffectContext = { ctx, particles, audio };
            const prioritizedEffects = getEffectsByPriority();
            const currentActive = activeEffectRef.current;

            if (currentActive !== null) {
              // Case A: An effect is currently active.
              const isDetected = currentActive.detect(frame);
              let preemptingEffect: AnimeEffect | null = null;

              if (!isDetected) {
                const currentPriority = currentActive.priority ?? 0;
                for (const candidate of prioritizedEffects) {
                  if (candidate === currentActive) continue;
                  if ((candidate.priority ?? 0) <= currentPriority) break;
                  if (candidate.detect(frame)) {
                    preemptingEffect = candidate;
                    break;
                  }
                }
              }

              if (preemptingEffect !== null) {
                currentActive.reset?.();
                particles.clear();
                activeEffectRef.current = preemptingEffect;
                preemptingEffect.render(frame, effectCtx);
              } else if (isDetected || (currentActive.isActive?.() ?? false)) {
                currentActive.render(frame, effectCtx);
              } else {
                currentActive.reset?.();
                activeEffectRef.current = null;
              }
            } else {
              // Case B: Idle — probe effects in descending priority order.
              for (const candidate of prioritizedEffects) {
                if (candidate.detect(frame)) {
                  activeEffectRef.current = candidate;
                  candidate.render(frame, effectCtx);
                  break;
                }
              }
            }

            const nextActiveId = activeEffectRef.current?.id ?? null;
            if (nextActiveId !== reportedEffectIdRef.current) {
              reportedEffectIdRef.current = nextActiveId;
              setEngineActiveEffectId(nextActiveId);
            }

            particles.update(deltaTime);
            particles.draw(ctx);
          }

          if (showDebugRef.current && landmarksList.length > 0) {
            if (drawingCtxRef.current !== ctx || !drawingUtilsRef.current) {
              drawingCtxRef.current = ctx;
              drawingUtilsRef.current = new DrawingUtils(ctx);
            }

            const activeAccent = activeEffectRef.current
              ? EFFECT_ACCENT_BY_ID.get(activeEffectRef.current.id)
              : undefined;
            const strokeColor =
              activeAccent ?? accentColorRef.current ?? DEFAULT_ACCENT_COLOR;
            const drawingUtils = drawingUtilsRef.current;

            for (const landmarks of landmarksList) {
              drawingUtils.drawConnectors(
                landmarks,
                HandLandmarker.HAND_CONNECTIONS,
                {
                  color: strokeColor,
                  lineWidth: 3,
                }
              );
              drawingUtils.drawLandmarks(landmarks, {
                color: '#ffffff',
                fillColor: strokeColor,
                lineWidth: 1.5,
                radius: 4,
              });
            }
          }
        }
      }

      rafIdRef.current = requestAnimationFrame(runDetectionLoop);
    };

    const startEngine = async () => {
      audioManagerRef.current?.unlock();
      activeEffectRef.current = null;
      reportedEffectIdRef.current = null;
      setEngineStatus('loading');
      setEngineError(null);
      setEngineHandsDetected(0);
      setEngineActiveEffectId(null);

      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error(
            'Webcam API is unavailable. Please open this app over HTTPS or localhost in a modern browser.'
          );
        }

        const [stream, landmarker] = await Promise.all([
          navigator.mediaDevices.getUserMedia({
            video: {
              facingMode: 'user',
              width: { ideal: 1280 },
              height: { ideal: 720 },
            },
            audio: false,
          }),
          landmarkerRef.current
            ? Promise.resolve(landmarkerRef.current)
            : createHandLandmarker(),
        ]);

        if (cancelled) {
          for (const track of stream.getTracks()) {
            track.stop();
          }
          if (!landmarkerRef.current) {
            landmarkerRef.current = landmarker;
          }
          return;
        }

        landmarkerRef.current = landmarker;
        streamRef.current = stream;

        const video = videoRef.current;
        if (!video) {
          throw new Error('Video element is not mounted.');
        }

        video.srcObject = stream;
        await video.play();

        if (cancelled) {
          stopCameraAndLoop();
          return;
        }

        const canvas = canvasRef.current;
        if (canvas && video.videoWidth > 0 && video.videoHeight > 0) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        setEngineStatus('ready');
        rafIdRef.current = requestAnimationFrame(runDetectionLoop);
      } catch (error) {
        if (cancelled) return;
        stopCameraAndLoop();
        setEngineStatus('error');
        setEngineError(getFriendlyErrorMessage(error));
      }
    };

    void startEngine();

    return () => {
      cancelled = true;
      stopCameraAndLoop();
    };
  }, [isActive, stopCameraAndLoop]);

  return {
    videoRef,
    canvasRef,
    latestLandmarksRef,
    status: isActive ? (engineStatus === 'idle' ? 'loading' : engineStatus) : 'idle',
    errorMessage: isActive ? engineError : null,
    handsDetected: isActive ? engineHandsDetected : 0,
    activeEffectId: isActive ? engineActiveEffectId : null,
  };
}
