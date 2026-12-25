import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import type { TslInferenceConfig } from './types';

export const TSL_SEQ_LEN = 60;
export const TSL_BASE_DIM = 98;
export const TSL_VEL_DIM = 194;
export const TSL_FACE_Z_DIM = 267;
export const TSL_HANDSHAPE_DIM = 347;
export const TSL_IN_DIM = TSL_BASE_DIM;

// Exact MediaPipe Pose Landmarker indices matching ml/models/inference_config.json:
// [l_shoulder(11), r_shoulder(12), l_elbow(13), r_elbow(14), l_wrist(15), r_wrist(16)]
export const POSE_UPPER_INDICES = [11, 12, 13, 14, 15, 16] as const;

// Exact MediaPipe FaceMesh / FaceLandmarker indices matching inference_config.json (exp9c/exp10):
// [lbrow_outer(105), lbrow_inner(70), rbrow_inner(300), rbrow_outer(334), mouth_right(61), mouth_left(291)]
export const FACE_DEFAULT_INDICES = [105, 70, 300, 334, 61, 291] as const;

const SCALE_MIN_THRESHOLD = 1e-4;

export interface RawLandmarkFrame {
  timestampMs: number;
  // Raw unmirrored normalized [0..1] image coords before anchor normalization
  poseXY: Float32Array; // 12 values (6 * 2), (0,0) if missing
  poseZ: Float32Array; // 6 values
  poseValid: Uint8Array; // 6 flags
  poseZValid: Uint8Array; // 6 flags
  lhXY: Float32Array; // 42 values (21 * 2)
  lhZ: Float32Array; // 21 values
  lhZValid: Uint8Array; // 21 flags
  rhXY: Float32Array; // 42 values (21 * 2)
  rhZ: Float32Array; // 21 values
  rhZValid: Uint8Array; // 21 flags
  faceXY: Float32Array; // 12 values (6 * 2)
  faceValid: Uint8Array; // 6 flags
  lhPresent: boolean;
  rhPresent: boolean;
  facePresent: boolean;
  lShoulderX: number | null;
  rShoulderX: number | null;
  shoulderCenter: [number, number] | null;
  shoulderDist: number | null;
  shoulderMidZ: number | null;
}

export interface BuildTensorOptions {
  seqLen?: number;
  useVelocity?: boolean;
  useFaceXY?: boolean;
  useHeadCenter?: boolean;
  faceDeltaAfterHeadCenter?: boolean;
  useZ?: boolean;
  useHandshape?: boolean;
  handshapeEps?: number;
}

/**
 * Single source of truth mapping loaded inference_config.json -> BuildTensorOptions
 * for both live webcam inference and offline parity tests (supports 98 / 194 / 267 / 347-dim).
 */
export function getPreprocessOptionsFromConfig(
  config: TslInferenceConfig
): BuildTensorOptions {
  return {
    seqLen: config.seq_len || TSL_SEQ_LEN,
    useVelocity: Boolean(config.use_velocity ?? config.add_velocity ?? false),
    useFaceXY: Boolean(config.use_face_xy ?? config.use_face ?? false),
    useHeadCenter: Boolean(config.use_head_center ?? false),
    faceDeltaAfterHeadCenter: Boolean(config.face_delta_after_head_center ?? false),
    useZ: Boolean(config.use_z ?? false),
    useHandshape: Boolean(config.use_handshape ?? false),
    handshapeEps: config.handshape_eps ?? 1e-3,
  };
}

export interface ResampledWindowResult {
  tensorData: Float32Array;
  featureDim: number;
  handPresentRatio: number;
  facePresentRatio: number;
  poseZMed: number | null;
  poseZMin: number | null;
  poseZMax: number | null;
  handZMed: number | null;
  handZMin: number | null;
  handZMax: number | null;
  motionEnergy: number;
  usedShoulderFallback: boolean;
}

function isFinitePoint(lm: NormalizedLandmark | undefined): lm is NormalizedLandmark {
  return (
    lm !== undefined &&
    Number.isFinite(lm.x) &&
    Number.isFinite(lm.y)
  );
}

function dist2D(ax: number, ay: number, bx: number, by: number): number {
  return Math.hypot(ax - bx, ay - by);
}

/**
 * Extract raw unmirrored pose + left/right hand + optional 6-point face landmarks
 * (including z for pose & hands) from MediaPipe PoseLandmarker, HandLandmarker,
 * and FaceLandmarker outputs.
 *
 * Uses pose wrist proximity (l_wrist=15, r_wrist=16) when available to map anatomical
 * left/right hands reliably on unmirrored webcam frames, avoiding MediaPipe's selfie
 * handedness flip. Falls back to inverted MediaPipe handedness when pose is unavailable.
 * Note: swapHandsOverride ONLY swaps left/right hands and NEVER alters face slot order.
 */
export function extractRawFrame(
  timestampMs: number,
  poseLandmarks: NormalizedLandmark[] | undefined,
  handLandmarksList: NormalizedLandmark[][],
  handednessList: Array<Array<{ categoryName?: string }>> | undefined,
  swapHandsOverride = false,
  faceLandmarks?: NormalizedLandmark[] | null,
  faceIndices: readonly number[] = FACE_DEFAULT_INDICES
): RawLandmarkFrame {
  const poseXY = new Float32Array(12);
  const poseZ = new Float32Array(6);
  const poseValid = new Uint8Array(6);
  const poseZValid = new Uint8Array(6);

  let lShoulder: [number, number] | null = null;
  let rShoulder: [number, number] | null = null;
  let lShoulderZ: number | null = null;
  let rShoulderZ: number | null = null;
  let lWrist: [number, number] | null = null;
  let rWrist: [number, number] | null = null;

  if (poseLandmarks && poseLandmarks.length > 16) {
    for (let i = 0; i < POSE_UPPER_INDICES.length; i++) {
      const lm = poseLandmarks[POSE_UPPER_INDICES[i]];
      if (isFinitePoint(lm)) {
        poseXY[2 * i] = lm.x;
        poseXY[2 * i + 1] = lm.y;
        poseValid[i] = 1;
        if (Number.isFinite(lm.z)) {
          poseZ[i] = lm.z;
          poseZValid[i] = 1;
        }
      }
    }
    if (poseValid[0]) lShoulder = [poseXY[0], poseXY[1]];
    if (poseValid[1]) rShoulder = [poseXY[2], poseXY[3]];
    if (poseZValid[0]) lShoulderZ = poseZ[0];
    if (poseZValid[1]) rShoulderZ = poseZ[1];
    if (poseValid[4]) lWrist = [poseXY[8], poseXY[9]];
    if (poseValid[5]) rWrist = [poseXY[10], poseXY[11]];
  }

  let shoulderCenter: [number, number] | null = null;
  let shoulderDist: number | null = null;
  if (lShoulder && rShoulder) {
    shoulderCenter = [
      0.5 * (lShoulder[0] + rShoulder[0]),
      0.5 * (lShoulder[1] + rShoulder[1]),
    ];
    const d = dist2D(lShoulder[0], lShoulder[1], rShoulder[0], rShoulder[1]);
    if (d >= SCALE_MIN_THRESHOLD) {
      shoulderDist = d;
    }
  }
  const shoulderMidZ =
    lShoulderZ !== null && rShoulderZ !== null
      ? 0.5 * (lShoulderZ + rShoulderZ)
      : null;

  let lhSource: NormalizedLandmark[] | null = null;
  let rhSource: NormalizedLandmark[] | null = null;

  const validHands = handLandmarksList.filter((h) => h && h.length >= 21);

  if (validHands.length === 1) {
    const h = validHands[0];
    const wrist = h[0];
    if (lWrist && rWrist) {
      const dL = dist2D(wrist.x, wrist.y, lWrist[0], lWrist[1]);
      const dR = dist2D(wrist.x, wrist.y, rWrist[0], rWrist[1]);
      if (dL < dR) {
        lhSource = h;
      } else {
        rhSource = h;
      }
    } else {
      // Fallback: on unmirrored video, MediaPipe HandLandmarker's "Left" label is anatomical Right
      const cat = handednessList?.[0]?.[0]?.categoryName?.toLowerCase() ?? '';
      if (cat === 'right') {
        lhSource = h;
      } else {
        rhSource = h;
      }
    }
  } else if (validHands.length >= 2) {
    const h0 = validHands[0];
    const h1 = validHands[1];
    if (lWrist && rWrist) {
      const cost0L1R =
        dist2D(h0[0].x, h0[0].y, lWrist[0], lWrist[1]) +
        dist2D(h1[0].x, h1[0].y, rWrist[0], rWrist[1]);
      const cost0R1L =
        dist2D(h0[0].x, h0[0].y, rWrist[0], rWrist[1]) +
        dist2D(h1[0].x, h1[0].y, lWrist[0], lWrist[1]);
      if (cost0L1R <= cost0R1L) {
        lhSource = h0;
        rhSource = h1;
      } else {
        rhSource = h0;
        lhSource = h1;
      }
    } else {
      // Fallback: on unmirrored image, anatomical left hand is typically on higher x (right side of image)
      if (h0[0].x >= h1[0].x) {
        lhSource = h0;
        rhSource = h1;
      } else {
        rhSource = h0;
        lhSource = h1;
      }
    }
  }

  if (swapHandsOverride) {
    const tmp = lhSource;
    lhSource = rhSource;
    rhSource = tmp;
  }

  const lhXY = new Float32Array(42);
  const lhZ = new Float32Array(21);
  const lhZValid = new Uint8Array(21);
  const rhXY = new Float32Array(42);
  const rhZ = new Float32Array(21);
  const rhZValid = new Uint8Array(21);
  let lhPresent = false;
  let rhPresent = false;

  if (lhSource) {
    for (let i = 0; i < 21; i++) {
      const lm = lhSource[i];
      if (isFinitePoint(lm)) {
        lhXY[2 * i] = lm.x;
        lhXY[2 * i + 1] = lm.y;
        lhPresent = true;
        if (Number.isFinite(lm.z)) {
          lhZ[i] = lm.z;
          lhZValid[i] = 1;
        }
      }
    }
  }

  if (rhSource) {
    for (let i = 0; i < 21; i++) {
      const lm = rhSource[i];
      if (isFinitePoint(lm)) {
        rhXY[2 * i] = lm.x;
        rhXY[2 * i + 1] = lm.y;
        rhPresent = true;
        if (Number.isFinite(lm.z)) {
          rhZ[i] = lm.z;
          rhZValid[i] = 1;
        }
      }
    }
  }

  // Face 6 points: [105, 70, 300, 334, 61, 291] — never swapped by swapHandsOverride
  const faceXY = new Float32Array(12);
  const faceValid = new Uint8Array(6);
  let facePresent = false;
  if (faceLandmarks && faceLandmarks.length > 0) {
    const count = Math.min(6, faceIndices.length);
    for (let i = 0; i < count; i++) {
      const idx = faceIndices[i];
      const lm = faceLandmarks[idx];
      if (isFinitePoint(lm)) {
        faceXY[2 * i] = lm.x;
        faceXY[2 * i + 1] = lm.y;
        faceValid[i] = 1;
        facePresent = true;
      }
    }
  }

  return {
    timestampMs,
    poseXY,
    poseZ,
    poseValid,
    poseZValid,
    lhXY,
    lhZ,
    lhZValid,
    rhXY,
    rhZ,
    rhZValid,
    faceXY,
    faceValid,
    lhPresent,
    rhPresent,
    facePresent,
    lShoulderX: lShoulder ? lShoulder[0] : null,
    rShoulderX: rShoulder ? rShoulder[0] : null,
    shoulderCenter,
    shoulderDist,
    shoulderMidZ,
  };
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

function summarizeValues(values: number[]): {
  med: number | null;
  min: number | null;
  max: number | null;
} {
  if (values.length === 0) return { med: null, min: null, max: null };
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return { med: median(values), min, max };
}

/**
 * Append first-order temporal velocity features to a resampled (seqLen, 98) tensor,
 * matching ml/dataset.py extract_features(use_face=False, add_velocity=True) line-for-line:
 *   Output per frame (194 float32):
 *     [coords(96), delta_coords(96), lh_present(1), rh_present(1)]
 */
export function appendVelocityFeatures(
  base98: Float32Array,
  seqLen = TSL_SEQ_LEN
): Float32Array {
  const out = new Float32Array(seqLen * TSL_VEL_DIM);

  for (let k = 0; k < seqLen; k++) {
    const src = k * TSL_BASE_DIM;
    const dst = k * TSL_VEL_DIM;

    for (let c = 0; c < 96; c++) {
      out[dst + c] = base98[src + c];
    }
    out[dst + 192] = base98[src + 96];
    out[dst + 193] = base98[src + 97];

    if (k === 0) continue;

    const prev = (k - 1) * TSL_BASE_DIM;

    for (let j = 0; j < 6; j++) {
      const pOff = 2 * j;
      const prevValid =
        Math.abs(base98[prev + pOff]) + Math.abs(base98[prev + pOff + 1]) > 0;
      const currValid =
        Math.abs(base98[src + pOff]) + Math.abs(base98[src + pOff + 1]) > 0;
      if (prevValid && currValid) {
        out[dst + 96 + pOff] = base98[src + pOff] - base98[prev + pOff];
        out[dst + 96 + pOff + 1] = base98[src + pOff + 1] - base98[prev + pOff + 1];
      }
    }

    if (base98[prev + 96] > 0.5 && base98[src + 96] > 0.5) {
      for (let c = 12; c < 54; c++) {
        out[dst + 96 + c] = base98[src + c] - base98[prev + c];
      }
    }

    if (base98[prev + 97] > 0.5 && base98[src + 97] > 0.5) {
      for (let c = 54; c < 96; c++) {
        out[dst + 96 + c] = base98[src + c] - base98[prev + c];
      }
    }
  }

  for (let i = 0; i < out.length; i++) {
    if (!Number.isFinite(out[i])) out[i] = 0.0;
  }
  return out;
}

/**
 * Anchor-normalize all frames in the rolling window (no-AR), then uniformly resample by
 * timestamp to seqLen=60 using the exact no-blend-with-zero rule from ml/dataset.py and run_exp9.py.
 *
 * Config-driven output layout per frame:
 *   - 98-dim  (useVelocity=false, useFaceXY=false, useZ=false):
 *       [pose_xy(12), lh_xy(42), rh_xy(42), lh_present(1), rh_present(1)]
 *   - 194-dim (useVelocity=true,  useFaceXY=false, useZ=false):
 *       [pose_xy(12), lh_xy(42), rh_xy(42), d_pose(12), d_lh(42), d_rh(42), lh_pres(1), rh_pres(1)]
 *   - 267-dim (useVelocity=true,  useFaceXY=true,  useZ=true):
 *       [base194(0..193), face_xy(194..205), d_face_xy(206..217), face_pres(218),
 *        pose_z(219..224), lh_z(225..245), rh_z(246..266)]
 */
export function buildResampledTensor(
  frames: RawLandmarkFrame[],
  seqLenOrOpts: number | BuildTensorOptions = TSL_SEQ_LEN,
  addVelocityArg = false
): ResampledWindowResult {
  const opts: BuildTensorOptions =
    typeof seqLenOrOpts === 'number'
      ? { seqLen: seqLenOrOpts, useVelocity: addVelocityArg, useFaceXY: false, useZ: false }
      : seqLenOrOpts;

  const seqLen = opts.seqLen ?? TSL_SEQ_LEN;
  const useVelocity = Boolean(opts.useVelocity ?? false);
  const useFaceXY = Boolean(opts.useFaceXY ?? false);
  const useHeadCenter = Boolean(opts.useHeadCenter ?? false);
  const faceDeltaAfterHeadCenter = Boolean(opts.faceDeltaAfterHeadCenter ?? false);
  const useZ = Boolean(opts.useZ ?? false);
  const useHandshape = Boolean(opts.useHandshape ?? false);
  const handshapeEps = opts.handshapeEps ?? 1e-3;

  const baseFeatureDim = useVelocity ? TSL_VEL_DIM : TSL_BASE_DIM;
  const faceBlockDim = useFaceXY ? 25 : 0; // face_xy(12) + d_face_xy(12) + face_pres(1)
  const zBlockDim = useZ ? 48 : 0; // pose_z(6) + lh_z(21) + rh_z(21)
  const handshapeDim = useHandshape ? 80 : 0; // lh_hs(40) + rh_hs(40), j=1..20
  const featureDim = baseFeatureDim + faceBlockDim + zBlockDim + handshapeDim;

  const n = frames.length;
  if (n === 0) {
    return {
      tensorData: new Float32Array(seqLen * featureDim),
      featureDim,
      handPresentRatio: 0,
      facePresentRatio: 0,
      poseZMed: null,
      poseZMin: null,
      poseZMax: null,
      handZMed: null,
      handZMin: null,
      handZMax: null,
      motionEnergy: 0,
      usedShoulderFallback: true,
    };
  }

  // Pass 1: clip-level median fallbacks matching prepare_tsl51_phase2.py & audit_face_z.py
  const validScales: number[] = [];
  const validCx: number[] = [];
  const validCy: number[] = [];
  const validShZ: number[] = [];
  for (let i = 0; i < n; i++) {
    const f = frames[i];
    if (f.shoulderDist !== null) validScales.push(f.shoulderDist);
    if (f.shoulderCenter !== null) {
      validCx.push(f.shoulderCenter[0]);
      validCy.push(f.shoulderCenter[1]);
    }
    if (f.shoulderMidZ !== null) validShZ.push(f.shoulderMidZ);
  }
  const fallbackScale = validScales.length > 0 ? median(validScales) : 1.0;
  const fallbackCenter: [number, number] =
    validCx.length > 0 ? [median(validCx), median(validCy)] : [0.5, 0.5];
  const fallbackShZ = validShZ.length > 0 ? median(validShZ) : 0.0;

  // Normalize each source frame
  const normFrames = new Float32Array(n * TSL_BASE_DIM);
  const normFace = useFaceXY ? new Float32Array(n * 12) : null;
  const normZ = useZ ? new Float32Array(n * 48) : null;
  let usedShoulderFallback = false;

  for (let i = 0; i < n; i++) {
    const f = frames[i];
    const center = f.shoulderCenter ?? fallbackCenter;
    const scale = f.shoulderDist ?? fallbackScale;
    const shZ = f.shoulderMidZ ?? fallbackShZ;
    if (f.shoulderCenter === null || f.shoulderDist === null) {
      usedShoulderFallback = true;
    }
    const cx = center[0];
    const cy = center[1];
    const invScale = 1.0 / scale;
    const base = i * TSL_BASE_DIM;

    // Pose XY (0..11) & Z (0..5)
    for (let j = 0; j < 6; j++) {
      if (f.poseValid[j]) {
        normFrames[base + 2 * j] = (f.poseXY[2 * j] - cx) * invScale;
        normFrames[base + 2 * j + 1] = (f.poseXY[2 * j + 1] - cy) * invScale;
        if (normZ && f.poseZValid[j]) {
          normZ[i * 48 + j] = (f.poseZ[j] - shZ) * invScale;
        }
      }
    }

    // Left hand XY (12..53) & Z (6..26)
    if (f.lhPresent) {
      for (let j = 0; j < 21; j++) {
        normFrames[base + 12 + 2 * j] = (f.lhXY[2 * j] - cx) * invScale;
        normFrames[base + 12 + 2 * j + 1] = (f.lhXY[2 * j + 1] - cy) * invScale;
        if (normZ && f.lhZValid[j]) {
          normZ[i * 48 + 6 + j] = f.lhZ[j] * invScale;
        }
      }
      normFrames[base + 96] = 1.0;
    }

    // Right hand XY (54..95) & Z (27..47)
    if (f.rhPresent) {
      for (let j = 0; j < 21; j++) {
        normFrames[base + 54 + 2 * j] = (f.rhXY[2 * j] - cx) * invScale;
        normFrames[base + 54 + 2 * j + 1] = (f.rhXY[2 * j + 1] - cy) * invScale;
        if (normZ && f.rhZValid[j]) {
          normZ[i * 48 + 27 + j] = f.rhZ[j] * invScale;
        }
      }
      normFrames[base + 97] = 1.0;
    }

    // Face XY (6 pts -> 12 values)
    if (normFace && f.facePresent) {
      const fBase = i * 12;
      for (let j = 0; j < 6; j++) {
        if (f.faceValid[j]) {
          normFace[fBase + 2 * j] = (f.faceXY[2 * j] - cx) * invScale;
          normFace[fBase + 2 * j + 1] = (f.faceXY[2 * j + 1] - cy) * invScale;
        }
      }
    }
  }

  // Pass 2: timestamp-based uniform resampling to seqLen=60 (no-blend-with-zero)
  const outBase98 = new Float32Array(seqLen * TSL_BASE_DIM);
  const resFaceXY = useFaceXY ? new Float32Array(seqLen * 12) : null;
  const resFacePres = useFaceXY ? new Uint8Array(seqLen) : null;
  const resZ = useZ ? new Float32Array(seqLen * 48) : null;

  const tStart = frames[0].timestampMs;
  const tEnd = frames[n - 1].timestampMs;
  const span = tEnd - tStart;

  let srcPtr = 0;
  let anyHandPresentSteps = 0;
  let facePresentSteps = 0;
  const poseZSamples: number[] = [];
  const handZSamples: number[] = [];

  for (let k = 0; k < seqLen; k++) {
    let lo = 0;
    let hi = 0;
    let alpha = 0;

    if (n === 1 || span <= 0) {
      const pos = n === 1 ? 0 : (k * (n - 1)) / Math.max(1, seqLen - 1);
      lo = Math.floor(pos);
      hi = Math.ceil(pos);
      alpha = pos - lo;
    } else {
      const targetT = tStart + (k / Math.max(1, seqLen - 1)) * span;
      while (srcPtr < n - 2 && frames[srcPtr + 1].timestampMs < targetT) {
        srcPtr++;
      }
      lo = srcPtr;
      hi = Math.min(n - 1, srcPtr + 1);
      const dt = frames[hi].timestampMs - frames[lo].timestampMs;
      alpha = dt > 0 ? Math.min(1, Math.max(0, (targetT - frames[lo].timestampMs) / dt)) : 0;
    }

    const nearest = alpha < 0.5 ? lo : hi;
    const dstBase = k * TSL_BASE_DIM;
    const loBase = lo * TSL_BASE_DIM;
    const hiBase = hi * TSL_BASE_DIM;
    const nearBase = nearest * TSL_BASE_DIM;

    const resLhP = normFrames[nearBase + 96] > 0.5;
    const resRhP = normFrames[nearBase + 97] > 0.5;
    outBase98[dstBase + 96] = resLhP ? 1.0 : 0.0;
    outBase98[dstBase + 97] = resRhP ? 1.0 : 0.0;
    if (resLhP || resRhP) anyHandPresentSteps++;

    // Pose XY & Z (6 points, per-point no-blend-with-zero)
    for (let j = 0; j < 6; j++) {
      const pOff = 2 * j;
      const vLo =
        Math.abs(normFrames[loBase + pOff]) + Math.abs(normFrames[loBase + pOff + 1]) > 0;
      const vHi =
        Math.abs(normFrames[hiBase + pOff]) + Math.abs(normFrames[hiBase + pOff + 1]) > 0;
      if (vLo && vHi) {
        outBase98[dstBase + pOff] =
          (1 - alpha) * normFrames[loBase + pOff] + alpha * normFrames[hiBase + pOff];
        outBase98[dstBase + pOff + 1] =
          (1 - alpha) * normFrames[loBase + pOff + 1] + alpha * normFrames[hiBase + pOff + 1];
      } else if (vLo) {
        outBase98[dstBase + pOff] = normFrames[loBase + pOff];
        outBase98[dstBase + pOff + 1] = normFrames[loBase + pOff + 1];
      } else if (vHi) {
        outBase98[dstBase + pOff] = normFrames[hiBase + pOff];
        outBase98[dstBase + pOff + 1] = normFrames[hiBase + pOff + 1];
      }

      if (resZ && normZ) {
        let pz = 0;
        if (vLo && vHi) {
          pz = (1 - alpha) * normZ[lo * 48 + j] + alpha * normZ[hi * 48 + j];
        } else if (vLo) {
          pz = normZ[lo * 48 + j];
        } else if (vHi) {
          pz = normZ[hi * 48 + j];
        }
        resZ[k * 48 + j] = pz;
        if (vLo || vHi) poseZSamples.push(pz);
      }
    }

    // Left hand XY & Z (no-blend-with-zero; zeroed when resLhP is false)
    if (resLhP) {
      const vLo = normFrames[loBase + 96] > 0.5;
      const vHi = normFrames[hiBase + 96] > 0.5;
      if (vLo && vHi) {
        for (let c = 12; c < 54; c++) {
          outBase98[dstBase + c] =
            (1 - alpha) * normFrames[loBase + c] + alpha * normFrames[hiBase + c];
        }
        if (resZ && normZ) {
          for (let j = 0; j < 21; j++) {
            const hz = (1 - alpha) * normZ[lo * 48 + 6 + j] + alpha * normZ[hi * 48 + 6 + j];
            resZ[k * 48 + 6 + j] = hz;
            if (j > 0) handZSamples.push(hz);
          }
        }
      } else if (vLo) {
        for (let c = 12; c < 54; c++) outBase98[dstBase + c] = normFrames[loBase + c];
        if (resZ && normZ) {
          for (let j = 0; j < 21; j++) {
            const hz = normZ[lo * 48 + 6 + j];
            resZ[k * 48 + 6 + j] = hz;
            if (j > 0) handZSamples.push(hz);
          }
        }
      } else if (vHi) {
        for (let c = 12; c < 54; c++) outBase98[dstBase + c] = normFrames[hiBase + c];
        if (resZ && normZ) {
          for (let j = 0; j < 21; j++) {
            const hz = normZ[hi * 48 + 6 + j];
            resZ[k * 48 + 6 + j] = hz;
            if (j > 0) handZSamples.push(hz);
          }
        }
      }
    }

    // Right hand XY & Z (no-blend-with-zero; zeroed when resRhP is false)
    if (resRhP) {
      const vLo = normFrames[loBase + 97] > 0.5;
      const vHi = normFrames[hiBase + 97] > 0.5;
      if (vLo && vHi) {
        for (let c = 54; c < 96; c++) {
          outBase98[dstBase + c] =
            (1 - alpha) * normFrames[loBase + c] + alpha * normFrames[hiBase + c];
        }
        if (resZ && normZ) {
          for (let j = 0; j < 21; j++) {
            const hz = (1 - alpha) * normZ[lo * 48 + 27 + j] + alpha * normZ[hi * 48 + 27 + j];
            resZ[k * 48 + 27 + j] = hz;
            if (j > 0) handZSamples.push(hz);
          }
        }
      } else if (vLo) {
        for (let c = 54; c < 96; c++) outBase98[dstBase + c] = normFrames[loBase + c];
        if (resZ && normZ) {
          for (let j = 0; j < 21; j++) {
            const hz = normZ[lo * 48 + 27 + j];
            resZ[k * 48 + 27 + j] = hz;
            if (j > 0) handZSamples.push(hz);
          }
        }
      } else if (vHi) {
        for (let c = 54; c < 96; c++) outBase98[dstBase + c] = normFrames[hiBase + c];
        if (resZ && normZ) {
          for (let j = 0; j < 21; j++) {
            const hz = normZ[hi * 48 + 27 + j];
            resZ[k * 48 + 27 + j] = hz;
            if (j > 0) handZSamples.push(hz);
          }
        }
      }
    }

    // Face XY (6 points, per-point no-blend-with-zero)
    if (resFaceXY && resFacePres && normFace) {
      const fDst = k * 12;
      const fLo = lo * 12;
      const fHi = hi * 12;
      let anyFace = false;
      for (let j = 0; j < 6; j++) {
        const pOff = 2 * j;
        const vLo = Math.abs(normFace[fLo + pOff]) + Math.abs(normFace[fLo + pOff + 1]) > 0;
        const vHi = Math.abs(normFace[fHi + pOff]) + Math.abs(normFace[fHi + pOff + 1]) > 0;
        if (vLo && vHi) {
          resFaceXY[fDst + pOff] =
            (1 - alpha) * normFace[fLo + pOff] + alpha * normFace[fHi + pOff];
          resFaceXY[fDst + pOff + 1] =
            (1 - alpha) * normFace[fLo + pOff + 1] + alpha * normFace[fHi + pOff + 1];
          anyFace = true;
        } else if (vLo) {
          resFaceXY[fDst + pOff] = normFace[fLo + pOff];
          resFaceXY[fDst + pOff + 1] = normFace[fLo + pOff + 1];
          anyFace = true;
        } else if (vHi) {
          resFaceXY[fDst + pOff] = normFace[fHi + pOff];
          resFaceXY[fDst + pOff + 1] = normFace[fHi + pOff + 1];
          anyFace = true;
        }
      }
      if (anyFace) {
        resFacePres[k] = 1;
        facePresentSteps++;
      }
    }
  }

  // Compute max per-wrist mean motion energy across consecutive resampled frames (indices 8..11 = l_wrist, r_wrist)
  // Using Math.max(lWristMotion, rWristMotion) prevents 1-handed signs from being halved by an idle/absent second wrist.
  let lMotionSum = 0;
  let lMotionCount = 0;
  let rMotionSum = 0;
  let rMotionCount = 0;
  for (let k = 1; k < seqLen; k++) {
    const prev = (k - 1) * TSL_BASE_DIM;
    const curr = k * TSL_BASE_DIM;
    const lpValid = Math.abs(outBase98[prev + 8]) + Math.abs(outBase98[prev + 9]) > 0;
    const lcValid = Math.abs(outBase98[curr + 8]) + Math.abs(outBase98[curr + 9]) > 0;
    if (lpValid && lcValid) {
      lMotionSum += Math.hypot(
        outBase98[curr + 8] - outBase98[prev + 8],
        outBase98[curr + 9] - outBase98[prev + 9]
      );
      lMotionCount++;
    }
    const rpValid = Math.abs(outBase98[prev + 10]) + Math.abs(outBase98[prev + 11]) > 0;
    const rcValid = Math.abs(outBase98[curr + 10]) + Math.abs(outBase98[curr + 11]) > 0;
    if (rpValid && rcValid) {
      rMotionSum += Math.hypot(
        outBase98[curr + 10] - outBase98[prev + 10],
        outBase98[curr + 11] - outBase98[prev + 11]
      );
      rMotionCount++;
    }
  }
  const lWristMotion = lMotionCount > 0 ? lMotionSum / lMotionCount : 0;
  const rWristMotion = rMotionCount > 0 ? rMotionSum / rMotionCount : 0;
  const motionEnergy = Math.max(lWristMotion, rWristMotion);

  // Safety pass on base98
  for (let i = 0; i < outBase98.length; i++) {
    if (!Number.isFinite(outBase98[i])) outBase98[i] = 0.0;
  }

  const baseTensor = useVelocity ? appendVelocityFeatures(outBase98, seqLen) : outBase98;

  let tensorData: Float32Array;
  if (!useFaceXY && !useZ && !useHandshape) {
    tensorData = baseTensor;
  } else {
    // Precompute per-frame face mean if useHeadCenter is enabled
    const faceMeanX = useFaceXY && useHeadCenter ? new Float32Array(seqLen) : null;
    const faceMeanY = useFaceXY && useHeadCenter ? new Float32Array(seqLen) : null;
    if (faceMeanX && faceMeanY && resFaceXY && resFacePres) {
      for (let k = 0; k < seqLen; k++) {
        if (resFacePres[k] === 1) {
          const fCurr = k * 12;
          let sx = 0;
          let sy = 0;
          for (let j = 0; j < 6; j++) {
            sx += resFaceXY[fCurr + 2 * j];
            sy += resFaceXY[fCurr + 2 * j + 1];
          }
          faceMeanX[k] = sx / 6;
          faceMeanY[k] = sy / 6;
        }
      }
    }

    tensorData = new Float32Array(seqLen * featureDim);
    for (let k = 0; k < seqLen; k++) {
      const dst = k * featureDim;
      let offset = 0;

      // Base (98 or 194)
      const bSrc = k * baseFeatureDim;
      for (let c = 0; c < baseFeatureDim; c++) {
        tensorData[dst + offset + c] = baseTensor[bSrc + c];
      }
      offset += baseFeatureDim;

      // Face XY (12) + delta Face XY (12) + face_present (1) -> slots 194..218 when base=194
      if (useFaceXY && resFaceXY && resFacePres) {
        const fCurr = k * 12;
        if (resFacePres[k] === 1) {
          if (useHeadCenter && faceMeanX && faceMeanY) {
            const mx = faceMeanX[k];
            const my = faceMeanY[k];
            for (let j = 0; j < 6; j++) {
              tensorData[dst + offset + 2 * j] = resFaceXY[fCurr + 2 * j] - mx;
              tensorData[dst + offset + 2 * j + 1] = resFaceXY[fCurr + 2 * j + 1] - my;
            }
          } else {
            for (let c = 0; c < 12; c++) {
              tensorData[dst + offset + c] = resFaceXY[fCurr + c];
            }
          }
        }
        offset += 12;

        if (k > 0 && resFacePres[k] === 1 && resFacePres[k - 1] === 1) {
          const fPrev = (k - 1) * 12;
          if (useHeadCenter && faceDeltaAfterHeadCenter && faceMeanX && faceMeanY) {
            const dmx = faceMeanX[k] - faceMeanX[k - 1];
            const dmy = faceMeanY[k] - faceMeanY[k - 1];
            for (let j = 0; j < 6; j++) {
              tensorData[dst + offset + 2 * j] =
                resFaceXY[fCurr + 2 * j] - resFaceXY[fPrev + 2 * j] - dmx;
              tensorData[dst + offset + 2 * j + 1] =
                resFaceXY[fCurr + 2 * j + 1] - resFaceXY[fPrev + 2 * j + 1] - dmy;
            }
          } else {
            for (let c = 0; c < 12; c++) {
              tensorData[dst + offset + c] = resFaceXY[fCurr + c] - resFaceXY[fPrev + c];
            }
          }
        }
        offset += 12;

        tensorData[dst + offset] = resFacePres[k] === 1 ? 1.0 : 0.0;
        offset += 1;
      }

      // Z features (48): pose_z(6), lh_z(21), rh_z(21) -> slots 219..266 when base=194 + face=25
      if (useZ && resZ) {
        const zSrc = k * 48;
        for (let c = 0; c < 48; c++) {
          tensorData[dst + offset + c] = resZ[zSrc + c];
        }
        offset += 48;
      }

      // Wrist-centered normalized handshape (80): lh(40) + rh(40), j=1..20, scale=max(||mid_mcp(9)-wrist(0)||, eps)
      if (useHandshape) {
        const base98Off = k * TSL_BASE_DIM;
        // Left hand (slots 267..306)
        if (outBase98[base98Off + 96] > 0.5) {
          const lhOff = base98Off + 12;
          const wx = outBase98[lhOff];
          const wy = outBase98[lhOff + 1];
          const scale = Math.max(
            Math.hypot(outBase98[lhOff + 18] - wx, outBase98[lhOff + 19] - wy),
            handshapeEps
          );
          const invS = 1.0 / scale;
          for (let j = 1; j <= 20; j++) {
            tensorData[dst + offset + 2 * (j - 1)] = (outBase98[lhOff + 2 * j] - wx) * invS;
            tensorData[dst + offset + 2 * (j - 1) + 1] =
              (outBase98[lhOff + 2 * j + 1] - wy) * invS;
          }
        }
        offset += 40;

        // Right hand (slots 307..346)
        if (outBase98[base98Off + 97] > 0.5) {
          const rhOff = base98Off + 54;
          const wx = outBase98[rhOff];
          const wy = outBase98[rhOff + 1];
          const scale = Math.max(
            Math.hypot(outBase98[rhOff + 18] - wx, outBase98[rhOff + 19] - wy),
            handshapeEps
          );
          const invS = 1.0 / scale;
          for (let j = 1; j <= 20; j++) {
            tensorData[dst + offset + 2 * (j - 1)] = (outBase98[rhOff + 2 * j] - wx) * invS;
            tensorData[dst + offset + 2 * (j - 1) + 1] =
              (outBase98[rhOff + 2 * j + 1] - wy) * invS;
          }
        }
        offset += 40;
      }
    }

    for (let i = 0; i < tensorData.length; i++) {
      if (!Number.isFinite(tensorData[i])) tensorData[i] = 0.0;
    }
  }

  const poseZStat = summarizeValues(poseZSamples);
  const handZStat = summarizeValues(handZSamples);

  return {
    tensorData,
    featureDim,
    handPresentRatio: anyHandPresentSteps / seqLen,
    facePresentRatio: useFaceXY ? facePresentSteps / seqLen : 0,
    poseZMed: poseZStat.med,
    poseZMin: poseZStat.min,
    poseZMax: poseZStat.max,
    handZMed: handZStat.med,
    handZMin: handZStat.min,
    handZMax: handZStat.max,
    motionEnergy,
    usedShoulderFallback,
  };
}
