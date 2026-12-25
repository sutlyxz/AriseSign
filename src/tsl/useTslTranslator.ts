import { useCallback, useEffect, useRef, useState } from 'react';
import {
  FaceLandmarker,
  FilesetResolver,
  PoseLandmarker,
  type HandLandmarkerResult,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import { TslPredictionGate, type GateDecision } from './gating';
import { TslOnnxEngine } from './inference';
import {
  cancelSpeechSynthesis,
  isGlobalSoundEnabled,
} from '../core/audioManager';
import {
  buildResampledTensor,
  extractRawFrame,
  FACE_DEFAULT_INDICES,
  getPreprocessOptionsFromConfig,
  TSL_IN_DIM,
  type RawLandmarkFrame,
} from './preprocess';
import {
  DEFAULT_GUARDRAIL_SETTINGS,
  type TslCommittedToken,
  type TslEngineStatus,
  type TslFrameDebug,
  type TslGuardrailSettings,
  type TslInferenceResult,
} from './types';

const MEDIAPIPE_WASM_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm';
const POSE_MODEL_VARIANT = 'full';
const POSE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';
const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

const INFERENCE_INTERVAL_MS = 200;
const MIN_BUFFER_FRAMES = 12;
const MIN_BUFFER_RETENTION_MS = 3600;
const PENDING_CONFIRM_MS = 2800;
const PENDING_GRACE_MS = 250;
const HEAD_WINDOW_MS = 1200;
const HEAD_TRIGGER_DEBOUNCE_MS = 500;
const HEAD_EMA_ALPHA = 0.45;
const HEAD_NOD_RANGE_THRESHOLD = 0.085;
const HEAD_SHAKE_RANGE_THRESHOLD = 0.085;
const HEAD_AXIS_DOMINANCE_RATIO = 1.25;
const HEAD_STEP_DEADZONE = 0.015;

export interface TslPendingCandidate {
  id: string;
  classId: string;
  displayTh: string;
  prob: number;
  startedAtMs: number;
  expiresAtMs: number;
  durationMs: number;
}

type HeadGesture = 'nod' | 'shake' | null;

interface HeadSample {
  t: number;
  x: number;
  y: number;
}

class HeadNodShakeDetector {
  private smoothX: number | null = null;
  private smoothY: number | null = null;
  private samples: HeadSample[] = [];
  private activeSinceMs = 0;
  private lastTriggerMs = -Infinity;

  reset(nowMs = 0): void {
    this.smoothX = null;
    this.smoothY = null;
    this.samples = [];
    this.activeSinceMs = nowMs;
  }

  private countReversals(values: number[]): number {
    let dir = 0;
    let reversals = 0;
    let anchor = values[0];
    for (let i = 1; i < values.length; i++) {
      const delta = values[i] - anchor;
      if (Math.abs(delta) < HEAD_STEP_DEADZONE) continue;
      const nextDir = delta > 0 ? 1 : -1;
      if (dir !== 0 && nextDir !== dir) {
        reversals++;
      }
      dir = nextDir;
      anchor = values[i];
    }
    return reversals;
  }

  update(landmarks: NormalizedLandmark[] | null, timestampMs: number): HeadGesture {
    if (!landmarks || landmarks.length < 455) {
      return null;
    }
    if (timestampMs - this.activeSinceMs < PENDING_GRACE_MS) {
      return null;
    }
    if (timestampMs - this.lastTriggerMs < HEAD_TRIGGER_DEBOUNCE_MS) {
      return null;
    }

    const nose = landmarks[1];
    const forehead = landmarks[10];
    const chin = landmarks[152];
    const leftEdge = landmarks[234];
    const rightEdge = landmarks[454];
    if (!nose || !forehead || !chin || !leftEdge || !rightEdge) {
      return null;
    }

    const faceWidth = Math.max(
      0.05,
      Math.hypot(rightEdge.x - leftEdge.x, rightEdge.y - leftEdge.y)
    );
    const faceHeight = Math.max(
      0.05,
      Math.hypot(chin.x - forehead.x, chin.y - forehead.y)
    );

    const normX = nose.x / faceWidth;
    const normY = nose.y / faceHeight;

    if (this.smoothX === null || this.smoothY === null) {
      this.smoothX = normX;
      this.smoothY = normY;
    } else {
      this.smoothX = HEAD_EMA_ALPHA * normX + (1 - HEAD_EMA_ALPHA) * this.smoothX;
      this.smoothY = HEAD_EMA_ALPHA * normY + (1 - HEAD_EMA_ALPHA) * this.smoothY;
    }

    this.samples.push({ t: timestampMs, x: this.smoothX, y: this.smoothY });
    const cutoff = timestampMs - HEAD_WINDOW_MS;
    while (this.samples.length > 0 && this.samples[0].t < cutoff) {
      this.samples.shift();
    }

    if (this.samples.length < 4) {
      return null;
    }

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    const xs: number[] = new Array(this.samples.length);
    const ys: number[] = new Array(this.samples.length);
    for (let i = 0; i < this.samples.length; i++) {
      const s = this.samples[i];
      xs[i] = s.x;
      ys[i] = s.y;
      if (s.x < minX) minX = s.x;
      if (s.x > maxX) maxX = s.x;
      if (s.y < minY) minY = s.y;
      if (s.y > maxY) maxY = s.y;
    }

    const rangeX = maxX - minX;
    const rangeY = maxY - minY;
    const revX = this.countReversals(xs);
    const revY = this.countReversals(ys);

    if (
      rangeY >= HEAD_NOD_RANGE_THRESHOLD &&
      rangeY > rangeX * HEAD_AXIS_DOMINANCE_RATIO &&
      revY >= 1
    ) {
      this.lastTriggerMs = timestampMs;
      this.reset(timestampMs);
      return 'nod';
    }

    if (
      rangeX >= HEAD_SHAKE_RANGE_THRESHOLD &&
      rangeX > rangeY * HEAD_AXIS_DOMINANCE_RATIO &&
      revX >= 1
    ) {
      this.lastTriggerMs = timestampMs;
      this.reset(timestampMs);
      return 'shake';
    }

    return null;
  }
}

function computeInputFps(buf: RawLandmarkFrame[]): number {
  const n = buf.length;
  if (n < 2) return 0;
  const latestTs = buf[n - 1].timestampMs;
  const cutoff = latestTs - 1000;
  let startIdx = n - 1;
  while (startIdx > 0 && buf[startIdx - 1].timestampMs >= cutoff) {
    startIdx--;
  }
  const count = n - 1 - startIdx;
  const spanMs = latestTs - buf[startIdx].timestampMs;
  if (count <= 0 || spanMs < 100) return 0;
  return (count * 1000) / spanMs;
}

function sliceWindowFrames(
  buf: RawLandmarkFrame[],
  windowMs: number
): RawLandmarkFrame[] {
  if (buf.length === 0) return [];
  const cutoff = buf[buf.length - 1].timestampMs - windowMs;
  let startIdx = 0;
  while (startIdx < buf.length && buf[startIdx].timestampMs < cutoff) {
    startIdx++;
  }
  return startIdx === 0 ? buf.slice() : buf.slice(startIdx);
}

function getBestNonNullProb(res: TslInferenceResult): number {
  for (const item of res.top3) {
    if (item.classId !== 'null_act') return item.prob;
  }
  return 0;
}

export function speakThaiText(text: string): void {
  if (!isGlobalSoundEnabled()) {
    cancelSpeechSynthesis();
    return;
  }
  if (typeof window === 'undefined' || !('speechSynthesis' in window) || !text.trim()) {
    return;
  }
  try {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = 'th-TH';
    utter.rate = 1.0;
    window.speechSynthesis.speak(utter);
  } catch {
    // Ignore unsupported browser TTS errors
  }
}

async function createPoseLandmarker(): Promise<PoseLandmarker> {
  const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
  const shared = {
    runningMode: 'VIDEO' as const,
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };
  try {
    return await PoseLandmarker.createFromOptions(vision, {
      ...shared,
      baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'GPU' },
    });
  } catch {
    return await PoseLandmarker.createFromOptions(vision, {
      ...shared,
      baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: 'CPU' },
    });
  }
}

async function createFaceLandmarker(): Promise<FaceLandmarker | null> {
  try {
    const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
    const shared = {
      runningMode: 'VIDEO' as const,
      numFaces: 1,
      outputFaceBlendshapes: false,
      outputFacialTransformationMatrixes: false,
    };
    try {
      return await FaceLandmarker.createFromOptions(vision, {
        ...shared,
        baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: 'GPU' },
      });
    } catch {
      return await FaceLandmarker.createFromOptions(vision, {
        ...shared,
        baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: 'CPU' },
      });
    }
  } catch (err) {
    console.warn(
      '[TSL] FaceLandmarker unavailable; continuing with face_present=0 fallback.',
      err
    );
    return null;
  }
}

export interface UseTslTranslatorResult {
  status: TslEngineStatus;
  errorMessage: string | null;
  modelLabel: string;
  handsFreeConfirmEnabled: boolean;
  setHandsFreeConfirmEnabled: (v: boolean) => void;
  pendingCandidate: TslPendingCandidate | null;
  pendingRemainingMs: number;
  confirmPending: () => void;
  cancelPending: () => void;
  settings: TslGuardrailSettings;
  setSettings: React.Dispatch<React.SetStateAction<TslGuardrailSettings>>;
  resetSettings: () => void;
  prediction: TslInferenceResult | null;
  gateDecision: GateDecision | null;
  debug: TslFrameDebug;
  tokens: TslCommittedToken[];
  removeToken: (index: number) => void;
  undoToken: () => void;
  clearTokens: () => void;
  pushFrame: (
    video: HTMLVideoElement,
    handResult: HandLandmarkerResult,
    timestampMs: number
  ) => void;
}

export function useTslTranslator(
  isCameraActive: boolean,
  enabled = true
): UseTslTranslatorResult {
  const [status, setStatus] = useState<TslEngineStatus>('idle');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [modelLabel, setModelLabel] = useState<string>(`— · Pose: ${POSE_MODEL_VARIANT}`);
  const [handsFreeConfirmEnabled, setHandsFreeConfirmEnabled] = useState(true);
  const [pendingCandidate, setPendingCandidate] = useState<TslPendingCandidate | null>(null);
  const [pendingRemainingMs, setPendingRemainingMs] = useState(0);
  const [settings, setSettings] = useState<TslGuardrailSettings>(
    DEFAULT_GUARDRAIL_SETTINGS
  );
  const [prediction, setPrediction] = useState<TslInferenceResult | null>(null);
  const [gateDecision, setGateDecision] = useState<GateDecision | null>(null);
  const [tokens, setTokens] = useState<TslCommittedToken[]>([]);
  const [debug, setDebug] = useState<TslFrameDebug>({
    lShoulderX: null,
    rShoulderX: null,
    shoulderDist: null,
    lhPresent: 0,
    rhPresent: 0,
    handPresentRatio: 0,
    facePresentRatio: 0,
    poseZMed: null,
    poseZMin: null,
    poseZMax: null,
    handZMed: null,
    handZMin: null,
    handZMax: null,
    motionEnergy: 0,
    bufferFrames: 0,
    usedShoulderFallback: false,
    inputFps: 0,
    winningWindowMs: DEFAULT_GUARDRAIL_SETTINGS.windowMs,
  });

  const onnxRef = useRef<TslOnnxEngine | null>(null);
  const poseRef = useRef<PoseLandmarker | null>(null);
  const faceRef = useRef<FaceLandmarker | null>(null);
  const faceIndicesRef = useRef<readonly number[]>(FACE_DEFAULT_INDICES);
  const needFaceRef = useRef(false);
  const gateRef = useRef<TslPredictionGate>(new TslPredictionGate());
  const bufferRef = useRef<RawLandmarkFrame[]>([]);
  const inferBusyRef = useRef(false);
  const isReadyRef = useRef(false);
  const enabledRef = useRef(enabled);

  const settingsRef = useRef(settings);
  const handsFreeConfirmRef = useRef(handsFreeConfirmEnabled);
  const pendingCandidateRef = useRef<TslPendingCandidate | null>(null);
  const headDetectorRef = useRef<HeadNodShakeDetector>(new HeadNodShakeDetector());

  const commitCandidateToken = useCallback(
    (candidate: Pick<TslPendingCandidate, 'classId' | 'displayTh' | 'prob'>) => {
      setTokens((prev) => [
        ...prev,
        {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          classId: candidate.classId,
          displayTh: candidate.displayTh,
          prob: candidate.prob,
          timestampMs: Date.now(),
        },
      ]);
    },
    []
  );

  const confirmPending = useCallback(() => {
    const active = pendingCandidateRef.current;
    if (!active) return;
    pendingCandidateRef.current = null;
    setPendingCandidate(null);
    setPendingRemainingMs(0);
    headDetectorRef.current.reset(performance.now());
    commitCandidateToken(active);
  }, [commitCandidateToken]);

  const cancelPending = useCallback(() => {
    if (!pendingCandidateRef.current) return;
    pendingCandidateRef.current = null;
    setPendingCandidate(null);
    setPendingRemainingMs(0);
    headDetectorRef.current.reset(performance.now());
  }, []);

  useEffect(() => {
    settingsRef.current = settings;
  }, [settings]);

  useEffect(() => {
    handsFreeConfirmRef.current = handsFreeConfirmEnabled;
    if (!handsFreeConfirmEnabled && pendingCandidateRef.current) {
      confirmPending();
    }
  }, [handsFreeConfirmEnabled, confirmPending]);

  useEffect(() => {
    if (!pendingCandidate) {
      setPendingRemainingMs(0);
      return;
    }
    const tick = () => {
      const active = pendingCandidateRef.current;
      if (!active) return;
      const remaining = Math.max(0, active.expiresAtMs - performance.now());
      setPendingRemainingMs(remaining);
      if (remaining <= 0) {
        confirmPending();
      }
    };
    tick();
    const id = window.setInterval(tick, 50);
    return () => window.clearInterval(id);
  }, [pendingCandidate, confirmPending]);

  useEffect(() => {
    enabledRef.current = enabled;
    if (!enabled) {
      bufferRef.current = [];
      pendingCandidateRef.current = null;
      headDetectorRef.current.reset(performance.now());
      gateRef.current.reset();
      setPendingCandidate(null);
      setPendingRemainingMs(0);
      setPrediction(null);
      setGateDecision(null);
    }
  }, [enabled]);

  // Initialize PoseLandmarker + ONNX Runtime when camera activates and TSL mode is enabled
  useEffect(() => {
    if (!isCameraActive || !enabled) {
      isReadyRef.current = false;
      bufferRef.current = [];
      pendingCandidateRef.current = null;
      headDetectorRef.current.reset(performance.now());
      gateRef.current.reset();
      setPendingCandidate(null);
      setPendingRemainingMs(0);
      setStatus('idle');
      setErrorMessage(null);
      setPrediction(null);
      setGateDecision(null);
      return;
    }

    let cancelled = false;
    setStatus('loading');
    setErrorMessage(null);
    bufferRef.current = [];
    gateRef.current.reset();

    const init = async () => {
      try {
        if (!onnxRef.current) {
          onnxRef.current = new TslOnnxEngine();
        }
        const [pose] = await Promise.all([
          poseRef.current ? Promise.resolve(poseRef.current) : createPoseLandmarker(),
          onnxRef.current.ensureModelLoaded(),
        ]);
        const cfg = onnxRef.current.getConfig();
        const needsFace = Boolean(cfg?.use_face_xy ?? cfg?.use_face ?? false);
        needFaceRef.current = needsFace;
        if (cfg?.face_indices && cfg.face_indices.length === 6) {
          faceIndicesRef.current = cfg.face_indices;
        }
        let face = faceRef.current;
        if (needsFace && !face) {
          face = await createFaceLandmarker();
        }
        if (cancelled) {
          if (!poseRef.current) poseRef.current = pose;
          if (!faceRef.current && face) faceRef.current = face;
          return;
        }
        poseRef.current = pose;
        faceRef.current = face;
        setModelLabel(
          `${onnxRef.current.getModelSummary()} · Pose: ${POSE_MODEL_VARIANT}`
        );
        isReadyRef.current = true;
        setStatus('ready');
      } catch (err) {
        if (!cancelled) {
          isReadyRef.current = false;
          setStatus('error');
          setErrorMessage(
            err instanceof Error ? err.message : 'Failed to initialize TSL-51 engine.'
          );
        }
      }
    };

    void init();

    return () => {
      cancelled = true;
      isReadyRef.current = false;
    };
  }, [isCameraActive, enabled]);

  // Throttled asynchronous ONNX inference timer (every 200ms, paused when Hyper Mode is ON)
  useEffect(() => {
    if (!isCameraActive || !enabled || status !== 'ready') return;

    const timerId = window.setInterval(() => {
      if (!isReadyRef.current || !enabledRef.current || inferBusyRef.current || !onnxRef.current) return;
      const buf = bufferRef.current;
      const inputFps = computeInputFps(buf);
      if (buf.length < MIN_BUFFER_FRAMES) {
        const last = buf[buf.length - 1];
        if (last) {
          setDebug((prev) => ({
            ...prev,
            lShoulderX: last.lShoulderX,
            rShoulderX: last.rShoulderX,
            shoulderDist: last.shoulderDist,
            lhPresent: last.lhPresent ? 1 : 0,
            rhPresent: last.rhPresent ? 1 : 0,
            bufferFrames: buf.length,
            inputFps,
          }));
        }
        return;
      }

      inferBusyRef.current = true;
      const snapshot = buf.slice();
      const latest = snapshot[snapshot.length - 1];
      const engine = onnxRef.current;
      const modelCfg = engine.getConfig();
      if (!modelCfg) {
        inferBusyRef.current = false;
        return;
      }
      const preprocessOpts = getPreprocessOptionsFromConfig(modelCfg);
      const expectedDim = modelCfg.feature_dim ?? modelCfg.in_dim ?? TSL_IN_DIM;
      const activeSettings = settingsRef.current;

      const candidateWindows: number[] = [activeSettings.windowMs];

      // Build distinct window slices (skip duplicate lengths when buffer span hasn't reached larger windows yet)
      const prepared: Array<{
        winMs: number;
        sliceLen: number;
        resampled: ReturnType<typeof buildResampledTensor>;
      }> = [];
      for (const winMs of candidateWindows) {
        const slice = sliceWindowFrames(snapshot, winMs);
        if (slice.length < MIN_BUFFER_FRAMES) continue;
        const resampled = buildResampledTensor(slice, preprocessOpts);
        if (resampled.featureDim !== expectedDim) continue;
        prepared.push({
          winMs,
          sliceLen: slice.length,
          resampled,
        });
      }

      if (prepared.length === 0) {
        setDebug((prev) => ({
          ...prev,
          lShoulderX: latest.lShoulderX,
          rShoulderX: latest.rShoulderX,
          shoulderDist: latest.shoulderDist,
          lhPresent: latest.lhPresent ? 1 : 0,
          rhPresent: latest.rhPresent ? 1 : 0,
          bufferFrames: snapshot.length,
          inputFps,
        }));
        inferBusyRef.current = false;
        return;
      }

      const runCandidates = async () => {
        const evaluated: Array<{
          winMs: number;
          sliceLen: number;
          resampled: ReturnType<typeof buildResampledTensor>;
          res: TslInferenceResult;
        }> = [];
        for (const item of prepared) {
          const res = await engine.predict(
            item.resampled.tensorData,
            activeSettings.mergeVariants
          );
          evaluated.push({ ...item, res });
        }

        // Pick window with highest non-null Top-1 confidence; if all are null_act, pick highest non-null candidate
        let best = evaluated[0];
        for (let i = 1; i < evaluated.length; i++) {
          const cur = evaluated[i];
          const curNonNull = cur.res.top1.classId !== 'null_act';
          const bestNonNull = best.res.top1.classId !== 'null_act';
          if (curNonNull && !bestNonNull) {
            best = cur;
          } else if (curNonNull && bestNonNull) {
            if (cur.res.top1.prob > best.res.top1.prob) best = cur;
          } else if (!curNonNull && !bestNonNull) {
            if (getBestNonNullProb(cur.res) > getBestNonNullProb(best.res)) best = cur;
          }
        }
        return best;
      };

      void runCandidates()
        .then((best) => {
          if (!isReadyRef.current || !enabledRef.current) return;
          const { res, resampled, winMs, sliceLen } = best;
          setPrediction(res);
          const decision = gateRef.current.evaluate(
            performance.now(),
            res,
            resampled.handPresentRatio,
            resampled.motionEnergy,
            settingsRef.current
          );
          setGateDecision(decision);

          setDebug({
            lShoulderX: latest.lShoulderX,
            rShoulderX: latest.rShoulderX,
            shoulderDist: latest.shoulderDist,
            lhPresent: latest.lhPresent ? 1 : 0,
            rhPresent: latest.rhPresent ? 1 : 0,
            handPresentRatio: resampled.handPresentRatio,
            facePresentRatio: resampled.facePresentRatio,
            poseZMed: resampled.poseZMed,
            poseZMin: resampled.poseZMin,
            poseZMax: resampled.poseZMax,
            handZMed: resampled.handZMed,
            handZMin: resampled.handZMin,
            handZMax: resampled.handZMax,
            motionEnergy: resampled.motionEnergy,
            bufferFrames: sliceLen,
            usedShoulderFallback: resampled.usedShoulderFallback,
            inputFps,
            winningWindowMs: winMs,
          });

          if (decision.committed) {
            const committed = decision.committed;
            if (!handsFreeConfirmRef.current) {
              commitCandidateToken(committed);
            } else if (!pendingCandidateRef.current) {
              const nowMs = performance.now();
              const candidate: TslPendingCandidate = {
                id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
                classId: committed.classId,
                displayTh: committed.displayTh,
                prob: committed.prob,
                startedAtMs: nowMs,
                expiresAtMs: nowMs + PENDING_CONFIRM_MS,
                durationMs: PENDING_CONFIRM_MS,
              };
              pendingCandidateRef.current = candidate;
              headDetectorRef.current.reset(nowMs);
              setPendingCandidate(candidate);
              setPendingRemainingMs(PENDING_CONFIRM_MS);
            }
          }
        })
        .catch((err) => {
          if (isReadyRef.current) {
            setErrorMessage(
              err instanceof Error ? err.message : 'TSL ONNX inference error.'
            );
          }
        })
        .finally(() => {
          inferBusyRef.current = false;
        });
    }, INFERENCE_INTERVAL_MS);

    return () => {
      window.clearInterval(timerId);
    };
  }, [isCameraActive, enabled, status]);

  // Cleanup resources on unmount
  useEffect(() => {
    return () => {
      poseRef.current?.close();
      poseRef.current = null;
      faceRef.current?.close();
      faceRef.current = null;
      void onnxRef.current?.dispose();
    };
  }, []);

  /**
   * Cheap synchronous frame tap invoked from useVisionEngine right after HandLandmarker.
   * Reuses the existing raw unmirrored HandLandmarkerResult.
   */
  const pushFrame = useCallback(
    (
      video: HTMLVideoElement,
      handResult: HandLandmarkerResult,
      timestampMs: number
    ) => {
      if (!isReadyRef.current || !enabledRef.current) return;
      const poseDetector = poseRef.current;
      let poseLandmarks: NormalizedLandmark[] | undefined = undefined;
      if (poseDetector) {
        try {
          const poseRes = poseDetector.detectForVideo(video, timestampMs);
          poseLandmarks = poseRes.landmarks?.[0];
        } catch {
          // Skip transient pose detection frame errors without affecting Anime VFX
        }
      }

      const faceDetector = faceRef.current;
      let faceLandmarks: NormalizedLandmark[] | null = null;
      if (needFaceRef.current && faceDetector) {
        try {
          const faceRes = faceDetector.detectForVideo(video, timestampMs);
          faceLandmarks = faceRes.faceLandmarks?.[0] ?? null;
        } catch {
          faceLandmarks = null;
        }
      }

      if (pendingCandidateRef.current && handsFreeConfirmRef.current) {
        const gesture = headDetectorRef.current.update(faceLandmarks, timestampMs);
        if (gesture === 'nod') {
          confirmPending();
        } else if (gesture === 'shake') {
          cancelPending();
        }
      }

      const rawFrame = extractRawFrame(
        timestampMs,
        poseLandmarks,
        handResult.landmarks ?? [],
        handResult.handednesses,
        false,
        faceLandmarks,
        faceIndicesRef.current
      );

      const buf = bufferRef.current;
      buf.push(rawFrame);
      const retainMs = Math.max(
        MIN_BUFFER_RETENTION_MS,
        settingsRef.current.windowMs + 200
      );
      const cutoff = timestampMs - retainMs;
      while (buf.length > 0 && buf[0].timestampMs < cutoff) {
        buf.shift();
      }
    },
    []
  );

  const removeToken = useCallback((index: number) => {
    setTokens((prev) => prev.filter((_, idx) => idx !== index));
  }, []);

  const undoToken = useCallback(() => {
    setTokens((prev) => prev.slice(0, -1));
  }, []);

  const clearTokens = useCallback(() => {
    pendingCandidateRef.current = null;
    headDetectorRef.current.reset(performance.now());
    setPendingCandidate(null);
    setPendingRemainingMs(0);
    setTokens([]);
    gateRef.current.reset();
  }, []);

  const resetSettings = useCallback(() => {
    setSettings(DEFAULT_GUARDRAIL_SETTINGS);
  }, []);

  return {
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
    pushFrame,
  };
}
