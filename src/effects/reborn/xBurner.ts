import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import type { AnimeEffect, EffectContext, VisionFrame } from '../../types/effect';

const SOFT_FLAME_COLORS = ['#ff7722', '#ffb347', '#ffe066'];
const CHARGE_SPARK_COLORS = ['#ff7722', '#ffb347', '#ffe066', '#fffce6'];
const BLAST_SPARK_COLORS = ['#ff7722', '#ffb347', '#ffe066', '#fffce6', '#ffffff'];

const FINGER_PAIRS: ReadonlyArray<readonly [tip: number, pip: number]> = [
  [8, 6], // Index
  [12, 10], // Middle
  [16, 14], // Ring
  [20, 18], // Pinky
];

const MIN_HAND_SIZE = 0.025;
const MIN_FRONT_SOLO_SIZE = 0.055;
const FRONT_SIZE_RATIO = 1.06;
const POWER_RAMP_SECONDS = 1.15;
const LOST_TRACKING_GRACE_MS = 400;
const IMPACT_FLASH_MS = 125;

const MIN_FV = 120_000;
const MAX_FV = 200_000;
const GAUGE_SEGMENTS = 12;

const BLAST_RAY_COUNT = 24;
const BLAST_RAYS = Array.from({ length: BLAST_RAY_COUNT }, (_, i) => ({
  angleOffset: (i / BLAST_RAY_COUNT) * Math.PI * 2 + (i % 2 === 0 ? 0 : 0.06),
  lengthFactor: i % 3 === 0 ? 1.0 : i % 2 === 0 ? 0.74 : 0.5,
  widthFactor: i % 3 === 0 ? 1.0 : i % 2 === 0 ? 0.6 : 0.36,
  isMajor: i % 2 === 0,
  phase: i * 1.23,
}));

const SPEED_LINE_COUNT = 42;

type XBurnerMode = 'idle' | 'operationX' | 'firing';
type FrontHandLabel = 'NONE' | 'FIST' | 'OPEN';

interface NormalizedPoint {
  x: number;
  y: number;
}

interface XBurnerState {
  mode: XBurnerMode;
  prevMode: XBurnerMode;
  frontHandState: FrontHandLabel;
  frontPos: NormalizedPoint | null;
  backPos: NormalizedPoint | null;
  frontSize: number;
  backSize: number;
  powerLevel: number;
  lostTrackingTimer: number;
  firedAt: number;
}

const state: XBurnerState = {
  mode: 'idle',
  prevMode: 'idle',
  frontHandState: 'NONE',
  frontPos: null,
  backPos: null,
  frontSize: 0.14,
  backSize: 0.09,
  powerLevel: 0,
  lostTrackingTimer: 0,
  firedAt: 0,
};

let activeAudio: EffectContext['audio'] | null = null;

function dist2D(a: NormalizedLandmark, b: NormalizedLandmark): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function pseudoRandom(seed: number): number {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return x - Math.floor(x);
}

function degToRad(deg: number): number {
  return (deg * Math.PI) / 180;
}

/**
 * Measures apparent hand scale on screen using wrist [0] to middle MCP [9].
 */
export function getHandSize(hand: NormalizedLandmark[]): number {
  if (hand.length < 10) return 0;
  return dist2D(hand[0], hand[9]);
}

/**
 * Counts how many of the 4 main fingers are extended relative to the hand's
 * own scale (`getHandSize`). Uses relaxed thresholds so palms facing directly
 * toward the camera (foreshortened) are still recognized reliably.
 */
function countExtendedFingers(hand: NormalizedLandmark[]): number {
  if (hand.length < 21) return 0;
  const handSize = getHandSize(hand);
  if (handSize < MIN_HAND_SIZE) return 0;

  const wrist = hand[0];
  const palm = hand[9];

  let extended = 0;
  for (const [tipIdx, pipIdx] of FINGER_PAIRS) {
    const tipToWrist = dist2D(hand[tipIdx], wrist);
    const pipToWrist = dist2D(hand[pipIdx], wrist);
    const tipToPalm = dist2D(hand[tipIdx], palm);

    if (
      (tipToWrist > pipToWrist * 0.98 && tipToPalm > handSize * 0.42) ||
      tipToWrist > handSize * 1.18
    ) {
      extended += 1;
    }
  }

  return extended;
}

/**
 * Checks whether fingertips [8, 12, 16, 20] are curled close to the palm
 * center [9] or wrist [0] relative to `getHandSize`.
 */
export function isFist(hand: NormalizedLandmark[]): boolean {
  if (hand.length < 21) return false;
  const handSize = getHandSize(hand);
  if (handSize < MIN_HAND_SIZE) return false;

  const wrist = hand[0];
  const palm = hand[9];

  let curledCount = 0;
  for (const [tipIdx, pipIdx] of FINGER_PAIRS) {
    const tipToWrist = dist2D(hand[tipIdx], wrist);
    const pipToWrist = dist2D(hand[pipIdx], wrist);
    const tipToPalm = dist2D(hand[tipIdx], palm);

    if (tipToWrist < pipToWrist * 1.02 || tipToPalm < handSize * 0.62) {
      curledCount += 1;
    }
  }

  return curledCount >= 3 && countExtendedFingers(hand) <= 1;
}

/**
 * Checks whether the hand is reasonably open relative to its own scale,
 * including hands facing straight toward the camera with foreshortened fingers.
 */
export function isOpenPalm(hand: NormalizedLandmark[]): boolean {
  if (hand.length < 21) return false;
  const handSize = getHandSize(hand);
  if (handSize < MIN_HAND_SIZE) return false;

  const extendedFingers = countExtendedFingers(hand);
  if (extendedFingers >= 3) return true;

  // Allow 2 extended main fingers + clearly extended thumb for angled/foreshortened palms.
  const thumbOpen =
    dist2D(hand[4], hand[9]) > handSize * 0.46 &&
    dist2D(hand[4], hand[0]) > dist2D(hand[3], hand[0]) * 0.98;

  return extendedFingers >= 2 && thumbOpen;
}

function classifyFrontHand(hand: NormalizedLandmark[]): FrontHandLabel {
  return isFist(hand) ? 'FIST' : 'OPEN';
}

function resetState(resetPrevMode: boolean = false): void {
  state.mode = 'idle';
  if (resetPrevMode) {
    state.prevMode = 'idle';
  }
  state.frontHandState = 'NONE';
  state.frontPos = null;
  state.backPos = null;
  state.powerLevel = 0;
  state.lostTrackingTimer = 0;
  state.firedAt = 0;
}

function drawJaggedPolygon(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  baseRadius: number,
  points: number,
  jaggedness: number,
  rotation: number,
  phase: number,
  fillStyle: string
): void {
  const steps = points * 2;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rotation);
  ctx.fillStyle = fillStyle;
  ctx.beginPath();

  for (let i = 0; i <= steps; i += 1) {
    const a = (i / steps) * Math.PI * 2;
    const isPeak = i % 2 === 0;
    const wave =
      Math.sin(i * 1.9 + phase) * 0.16 +
      Math.cos(i * 3.3 - phase * 1.5) * 0.1 +
      Math.sin(i * 5.1 + phase * 2.1) * 0.05;
    const r = baseRadius * ((isPeak ? 1 + jaggedness : 1 - jaggedness * 0.62) + wave);
    const px = Math.cos(a) * r;
    const py = Math.sin(a) * r;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }

  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawVignette(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  intensity: number,
  rimIntensity: number
): void {
  const maxR = Math.hypot(width, height) * 0.72;
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  const dark = ctx.createRadialGradient(
    width / 2,
    height / 2,
    maxR * 0.3,
    width / 2,
    height / 2,
    maxR
  );
  dark.addColorStop(0, 'rgba(0, 0, 0, 0)');
  dark.addColorStop(0.68, `rgba(24, 12, 2, ${0.3 * intensity})`);
  dark.addColorStop(1, `rgba(12, 6, 0, ${0.7 * intensity})`);
  ctx.fillStyle = dark;
  ctx.fillRect(0, 0, width, height);

  if (rimIntensity > 0) {
    ctx.globalCompositeOperation = 'lighter';
    const rim = ctx.createRadialGradient(
      width / 2,
      height / 2,
      maxR * 0.5,
      width / 2,
      height / 2,
      maxR
    );
    rim.addColorStop(0, 'rgba(255, 119, 34, 0)');
    rim.addColorStop(0.8, `rgba(255, 119, 34, ${0.14 * rimIntensity})`);
    rim.addColorStop(1, `rgba(255, 179, 71, ${0.32 * rimIntensity})`);
    ctx.fillStyle = rim;
    ctx.fillRect(0, 0, width, height);
  }
  ctx.restore();
}

function drawCurvedSegmentedGauge(
  ctx: CanvasRenderingContext2D,
  innerR: number,
  outerR: number,
  startDeg: number,
  endDeg: number,
  fillRatio: number,
  segmentCount: number,
  colors: readonly string[],
  glowColor: string,
  baseScale: number,
  reverseFill: boolean = false
): void {
  const startRad = degToRad(startDeg);
  const endRad = degToRad(endDeg);
  const totalSpan = endRad - startRad;
  const gap = degToRad(1.35);
  const step = totalSpan / segmentCount;
  const activeCount = Math.round(Math.max(0, Math.min(1, fillRatio)) * segmentCount);

  for (let i = 0; i < segmentCount; i += 1) {
    const logicalIndex = reverseFill ? segmentCount - 1 - i : i;
    const isActive = logicalIndex < activeCount;

    const a0 = startRad + i * step + gap * 0.5;
    const a1 = startRad + (i + 1) * step - gap * 0.5;

    ctx.beginPath();
    ctx.arc(0, 0, outerR, a0, a1);
    ctx.arc(0, 0, innerR, a1, a0, true);
    ctx.closePath();

    if (isActive) {
      const colorIdx = Math.min(
        colors.length - 1,
        Math.floor((logicalIndex / Math.max(1, segmentCount - 1)) * colors.length)
      );
      ctx.save();
      ctx.shadowColor = glowColor;
      ctx.shadowBlur = 10 * baseScale;
      ctx.fillStyle = colors[colorIdx];
      ctx.fill();
      ctx.restore();

      ctx.strokeStyle = 'rgba(255, 255, 255, 0.92)';
      ctx.lineWidth = Math.max(1.1, 1.5 * baseScale);
      ctx.stroke();
    } else {
      ctx.fillStyle = 'rgba(18, 8, 2, 0.42)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)';
      ctx.lineWidth = Math.max(0.8, 1.0 * baseScale);
      ctx.stroke();
    }
  }
}

/**
 * Draws Tsuna's iconic centered contact-lens "Operation X" HUD.
 * Counter-flips horizontally (`scale(-1, 1)`) so visual top-right, bottom-left,
 * and all text read naturally despite the CSS-mirrored `<canvas>`.
 */
function drawContactLensHud(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  powerLevel: number,
  timestamp: number,
  baseScale: number
): void {
  const centerX = width / 2;
  const centerY = height / 2;
  const lensR = Math.min(width, height) * 0.4;
  const maxSpan = Math.hypot(width, height) * 0.65;
  const pulse = 0.92 + Math.sin(timestamp * 0.008) * 0.08;
  const flicker = 0.94 + Math.sin(timestamp * 0.019) * 0.06;
  const displayPower = Math.min(1, powerLevel + (powerLevel >= 0.95 ? Math.sin(timestamp * 0.012) * 0.025 : 0));

  ctx.save();
  ctx.translate(centerX, centerY);
  ctx.scale(-1, 1);

  // 1. Subtle dark vignette outside the contact lens + warm orange lens tint inside.
  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  const outsideGrad = ctx.createRadialGradient(0, 0, lensR * 0.94, 0, 0, maxSpan);
  outsideGrad.addColorStop(0, 'rgba(0, 0, 0, 0)');
  outsideGrad.addColorStop(0.28, 'rgba(22, 10, 2, 0.34)');
  outsideGrad.addColorStop(1, 'rgba(10, 4, 0, 0.66)');
  ctx.fillStyle = outsideGrad;
  ctx.fillRect(-width / 2, -height / 2, width, height);

  const lensTint = ctx.createRadialGradient(0, 0, lensR * 0.08, 0, 0, lensR);
  lensTint.addColorStop(0, 'rgba(255, 224, 102, 0.05)');
  lensTint.addColorStop(0.55, 'rgba(255, 179, 71, 0.14)');
  lensTint.addColorStop(0.88, 'rgba(255, 179, 71, 0.24)');
  lensTint.addColorStop(1, 'rgba(255, 224, 102, 0.38)');
  ctx.fillStyle = lensTint;
  ctx.beginPath();
  ctx.arc(0, 0, lensR, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // 2. Subtle glowing flame wisps & diagonal light streaks behind the lens rim.
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  const streakCount = 12;
  for (let i = 0; i < streakCount; i += 1) {
    const a = degToRad(-40 + (i / streakCount) * 360) + timestamp * 0.00025;
    const isDiag = i % 3 === 0;
    const inner = lensR * 0.88;
    const outer = lensR * (isDiag ? 1.38 : 1.16) * (0.92 + Math.sin(timestamp * 0.01 + i) * 0.08);
    const halfW = (isDiag ? 7 : 3.5) * baseScale;
    const grad = ctx.createLinearGradient(
      Math.cos(a) * inner,
      Math.sin(a) * inner,
      Math.cos(a) * outer,
      Math.sin(a) * outer
    );
    grad.addColorStop(0, `rgba(255, 252, 230, ${0.42 * pulse})`);
    grad.addColorStop(0.45, `rgba(255, 224, 102, ${0.24 * pulse})`);
    grad.addColorStop(0.85, `rgba(255, 179, 71, ${0.1 * pulse})`);
    grad.addColorStop(1, 'rgba(255, 179, 71, 0)');
    ctx.fillStyle = grad;
    ctx.save();
    ctx.rotate(a);
    ctx.beginPath();
    ctx.moveTo(inner, -halfW);
    ctx.lineTo(outer, 0);
    ctx.lineTo(inner, halfW);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }
  ctx.restore();

  // 3. Crisp subtle crosshair grid lines clipped inside the circular lens.
  ctx.save();
  ctx.beginPath();
  ctx.arc(0, 0, lensR - 2, 0, Math.PI * 2);
  ctx.clip();

  const gridStep = Math.max(26, lensR * 0.22);
  ctx.strokeStyle = 'rgba(255, 224, 102, 0.14)';
  ctx.lineWidth = Math.max(0.8, 1 * baseScale);
  ctx.beginPath();
  for (let g = -lensR; g <= lensR; g += gridStep) {
    ctx.moveTo(g, -lensR);
    ctx.lineTo(g, lensR);
    ctx.moveTo(-lensR, g);
    ctx.lineTo(lensR, g);
  }
  ctx.stroke();

  // Primary horizontal & vertical crosshair axes with subtle graduation ticks.
  ctx.strokeStyle = 'rgba(255, 252, 230, 0.34)';
  ctx.lineWidth = Math.max(1, 1.3 * baseScale);
  ctx.beginPath();
  ctx.moveTo(-lensR, 0);
  ctx.lineTo(lensR, 0);
  ctx.moveTo(0, -lensR);
  ctx.lineTo(0, lensR);
  ctx.stroke();

  const tickStep = lensR * 0.1;
  ctx.beginPath();
  for (let t = -lensR * 0.9; t <= lensR * 0.9; t += tickStep) {
    if (Math.abs(t) < lensR * 0.08) continue;
    const h = Math.round(t / tickStep) % 2 === 0 ? 6 * baseScale : 3 * baseScale;
    ctx.moveTo(t, -h);
    ctx.lineTo(t, h);
    ctx.moveTo(-h, t);
    ctx.lineTo(h, t);
  }
  ctx.stroke();
  ctx.restore();

  // 4. Outer glowing circular lens rim & calibration ticks.
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.shadowColor = 'rgba(255, 179, 71, 0.88)';
  ctx.shadowBlur = 16 * baseScale;
  ctx.strokeStyle = `rgba(255, 179, 71, ${0.9 * pulse})`;
  ctx.lineWidth = Math.max(2.4, 3.6 * baseScale);
  ctx.beginPath();
  ctx.arc(0, 0, lensR, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  ctx.strokeStyle = 'rgba(255, 252, 230, 0.82)';
  ctx.lineWidth = Math.max(1, 1.4 * baseScale);
  ctx.beginPath();
  ctx.arc(0, 0, lensR - 5 * baseScale, 0, Math.PI * 2);
  ctx.stroke();

  // Rotating dashed accent ring just outside the lens rim.
  ctx.save();
  ctx.rotate(timestamp * 0.0006);
  ctx.strokeStyle = 'rgba(255, 224, 102, 0.48)';
  ctx.lineWidth = Math.max(1.2, 1.8 * baseScale);
  ctx.setLineDash([lensR * 0.28, lensR * 0.14, lensR * 0.08, lensR * 0.14]);
  ctx.beginPath();
  ctx.arc(0, 0, lensR + 8 * baseScale, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // 5. Two curved, segmented power gauges framing the center.
  const gaugeInnerR = lensR * 0.6;
  const gaugeOuterR = lensR * 0.73;

  // Top-right curved segmented bar: Soft Flame balance (green/lime with white outlines).
  const softFill = Math.min(1, displayPower * (0.94 + Math.sin(timestamp * 0.013 + 1.1) * 0.04));
  drawCurvedSegmentedGauge(
    ctx,
    gaugeInnerR,
    gaugeOuterR,
    -80,
    -12,
    softFill,
    GAUGE_SEGMENTS,
    ['#16a34a', '#22c55e', '#4ade80', '#84cc16', '#bef264'],
    'rgba(132, 204, 22, 0.85)',
    baseScale,
    true // Fill upward from right (-12°) toward top (-80°)
  );

  // Bottom-left curved segmented bar: Hard Flame output (red/orange-amber with white outlines).
  const hardFill = Math.min(1, displayPower * (0.96 + Math.cos(timestamp * 0.015) * 0.04));
  drawCurvedSegmentedGauge(
    ctx,
    gaugeInnerR,
    gaugeOuterR,
    100,
    168,
    hardFill,
    GAUGE_SEGMENTS,
    ['#dc2626', '#ef4444', '#f97316', '#f59e0b', '#fbbf24'],
    'rgba(249, 115, 22, 0.9)',
    baseScale,
    false // Fill upward from bottom (100°) toward left (168°)
  );

  // Compact gauge labels.
  const tagSize = Math.max(10, Math.round(11 * baseScale));
  ctx.font = `800 ${tagSize}px Inter, system-ui, sans-serif`;
  ctx.textBaseline = 'middle';

  const softLabelAngle = degToRad(-88);
  ctx.textAlign = 'left';
  ctx.fillStyle = '#bef264';
  ctx.shadowColor = 'rgba(34, 197, 94, 0.85)';
  ctx.shadowBlur = 8;
  ctx.fillText(
    'SOFT FLAME',
    Math.cos(softLabelAngle) * (gaugeOuterR + 10 * baseScale),
    Math.sin(softLabelAngle) * (gaugeOuterR + 10 * baseScale)
  );

  const hardLabelAngle = degToRad(176);
  ctx.textAlign = 'right';
  ctx.fillStyle = '#fbbf24';
  ctx.shadowColor = 'rgba(239, 68, 68, 0.85)';
  ctx.shadowBlur = 8;
  ctx.fillText(
    'HARD FLAME',
    Math.cos(hardLabelAngle) * (gaugeOuterR + 10 * baseScale),
    Math.sin(hardLabelAngle) * (gaugeOuterR + 10 * baseScale)
  );
  ctx.shadowBlur = 0;

  // 6. Central targeting reticle (concentric orange/white circle + fine diagonal needle).
  const retOuter = lensR * 0.28;
  const retInner = lensR * 0.14;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.shadowColor = 'rgba(255, 179, 71, 0.92)';
  ctx.shadowBlur = 12 * baseScale;

  // Soft golden-white center reticle flare.
  const reticleFlare = ctx.createRadialGradient(0, 0, 1, 0, 0, retInner * 0.95);
  reticleFlare.addColorStop(0, `rgba(255, 252, 230, ${0.55 * flicker})`);
  reticleFlare.addColorStop(0.5, `rgba(255, 224, 102, ${0.22 * flicker})`);
  reticleFlare.addColorStop(1, 'rgba(255, 179, 71, 0)');
  ctx.fillStyle = reticleFlare;
  ctx.beginPath();
  ctx.arc(0, 0, retInner * 0.95, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = `rgba(255, 179, 71, ${0.9 * flicker})`;
  ctx.lineWidth = Math.max(1.8, 2.4 * baseScale);
  ctx.beginPath();
  ctx.arc(0, 0, retOuter, 0, Math.PI * 2);
  ctx.stroke();

  ctx.save();
  ctx.rotate(-timestamp * 0.0018);
  ctx.strokeStyle = 'rgba(255, 252, 230, 0.88)';
  ctx.lineWidth = Math.max(1.2, 1.6 * baseScale);
  ctx.setLineDash([retOuter * 0.42, retOuter * 0.25]);
  ctx.beginPath();
  ctx.arc(0, 0, retOuter * 0.74, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  ctx.strokeStyle = 'rgba(255, 224, 102, 0.94)';
  ctx.lineWidth = Math.max(1.2, 1.6 * baseScale);
  ctx.beginPath();
  ctx.arc(0, 0, retInner, 0, Math.PI * 2);
  ctx.stroke();

  // Center pinpoint dot.
  ctx.fillStyle = '#fffce6';
  ctx.beginPath();
  ctx.arc(0, 0, Math.max(2.5, 3.2 * baseScale), 0, Math.PI * 2);
  ctx.fill();

  // Fine diagonal needle/pointer sweeping into alignment as power peaks.
  const needleAngle =
    degToRad(-42) + (1 - displayPower) * degToRad(-38) + Math.sin(timestamp * 0.007) * degToRad(2.5);
  ctx.save();
  ctx.rotate(needleAngle);
  ctx.strokeStyle = 'rgba(255, 252, 230, 0.95)';
  ctx.lineWidth = Math.max(1.4, 2 * baseScale);
  ctx.beginPath();
  ctx.moveTo(-retInner * 1.15, 0);
  ctx.lineTo(retOuter * 1.48, 0);
  ctx.stroke();

  // Tiny arrow tip at the end of the diagonal needle.
  const tipX = retOuter * 1.48;
  ctx.fillStyle = '#ffe066';
  ctx.beginPath();
  ctx.moveTo(tipX + 8 * baseScale, 0);
  ctx.lineTo(tipX - 3 * baseScale, -4 * baseScale);
  ctx.lineTo(tipX - 3 * baseScale, 4 * baseScale);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
  ctx.restore();

  // 7. Readout text near the bottom of the lens (FV power + READY prompt).
  const fvRaw = MIN_FV + (MAX_FV - MIN_FV) * displayPower;
  const fvRounded = Math.round(fvRaw / 100) * 100;
  const isReady = powerLevel >= 0.9;

  const fvFontSize = Math.max(18, Math.round(24 * baseScale));
  const fvY = lensR * 0.72;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = `900 ${fvFontSize}px Inter, system-ui, sans-serif`;
  ctx.shadowColor = 'rgba(255, 179, 71, 0.95)';
  ctx.shadowBlur = 14;
  ctx.lineWidth = 4;
  ctx.strokeStyle = 'rgba(24, 10, 0, 0.92)';
  const fvText = `${fvRounded.toLocaleString('en-US')} FV`;
  ctx.strokeText(fvText, 0, fvY);

  const fvGrad = ctx.createLinearGradient(0, fvY - fvFontSize / 2, 0, fvY + fvFontSize / 2);
  fvGrad.addColorStop(0, '#fffce6');
  fvGrad.addColorStop(0.55, '#ffe066');
  fvGrad.addColorStop(1, '#ffb347');
  ctx.fillStyle = fvGrad;
  ctx.fillText(fvText, 0, fvY);

  const subFontSize = Math.max(11, Math.round(13 * baseScale));
  const subY = fvY + fvFontSize * 0.92;
  const subText = isReady
    ? 'READY — OPEN FRONT HAND TO FIRE'
    : 'OPERATION X — CALIBRATING...';
  const subAlpha = isReady ? 0.72 + Math.sin(timestamp * 0.012) * 0.28 : 0.85;
  ctx.font = `800 ${subFontSize}px Inter, system-ui, sans-serif`;
  ctx.shadowColor = isReady ? 'rgba(255, 224, 102, 0.95)' : 'rgba(255, 179, 71, 0.78)';
  ctx.shadowBlur = 10;
  ctx.fillStyle = isReady
    ? `rgba(255, 252, 230, ${subAlpha})`
    : `rgba(255, 224, 102, ${subAlpha})`;
  ctx.strokeStyle = 'rgba(20, 8, 0, 0.9)';
  ctx.lineWidth = 3;
  ctx.strokeText(subText, 0, subY);
  ctx.fillText(subText, 0, subY);

  // Subtle top label inside the lens rim.
  const topLabelSize = Math.max(10, Math.round(12 * baseScale));
  ctx.font = `800 ${topLabelSize}px Inter, system-ui, sans-serif`;
  ctx.fillStyle = 'rgba(255, 252, 230, 0.88)';
  ctx.shadowColor = 'rgba(255, 179, 71, 0.82)';
  ctx.shadowBlur = 8;
  ctx.fillText('OPERATION X', 0, -lensR * 0.82);

  ctx.restore();
}

function drawUnmirroredLabel(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  font: string,
  fillStyle: string | CanvasGradient,
  shadowColor: string,
  shadowBlur: number,
  strokeWidth: number,
  maxWidth?: number
): void {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(-1, 1);

  ctx.font = font;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  ctx.shadowColor = shadowColor;
  ctx.shadowBlur = shadowBlur;
  if (strokeWidth > 0) {
    ctx.lineWidth = strokeWidth;
    ctx.strokeStyle = 'rgba(28, 4, 0, 0.94)';
    ctx.strokeText(text, 0, 0, maxWidth);
  }
  ctx.fillStyle = fillStyle;
  ctx.fillText(text, 0, 0, maxWidth);

  ctx.restore();
}

function drawSoftFlameExhaust(
  ctx: CanvasRenderingContext2D,
  sx: number,
  sy: number,
  backAngle: number,
  softRadius: number,
  isFiring: boolean,
  timestamp: number,
  baseScale: number
): void {
  const flicker = 0.88 + Math.sin(timestamp * 0.04) * 0.12;
  const scale = isFiring ? 1.55 : 0.95;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.translate(sx, sy);
  ctx.rotate(backAngle);

  const tongues = [
    { angle: -0.34, len: 1.45, w: 0.36, color: 'rgba(255, 119, 34, 0.62)' },
    { angle: 0.34, len: 1.45, w: 0.36, color: 'rgba(255, 119, 34, 0.62)' },
    { angle: 0, len: 1.9, w: 0.52, color: 'rgba(255, 179, 71, 0.74)' },
    { angle: 0, len: 1.25, w: 0.3, color: 'rgba(255, 224, 102, 0.86)' },
    { angle: 0, len: 0.72, w: 0.16, color: 'rgba(255, 252, 230, 0.95)' },
  ];

  for (let i = 0; i < tongues.length; i += 1) {
    const t = tongues[i];
    const wave = Math.sin(timestamp * 0.028 + i * 1.9) * 0.12;
    const len = softRadius * t.len * scale * flicker * (0.9 + Math.abs(wave));
    const w = softRadius * t.w * scale;

    ctx.save();
    ctx.rotate(t.angle + wave);
    ctx.fillStyle = t.color;
    ctx.beginPath();
    ctx.moveTo(-softRadius * 0.15, 0);
    ctx.quadraticCurveTo(len * 0.25, -w, len, 0);
    ctx.quadraticCurveTo(len * 0.25, w, -softRadius * 0.15, 0);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  const baseGrad = ctx.createRadialGradient(0, 0, 2 * baseScale, 0, 0, softRadius * 1.2 * scale);
  baseGrad.addColorStop(0, 'rgba(255, 252, 230, 0.86)');
  baseGrad.addColorStop(0.45, 'rgba(255, 179, 71, 0.44)');
  baseGrad.addColorStop(1, 'rgba(255, 119, 34, 0)');
  ctx.fillStyle = baseGrad;
  ctx.beginPath();
  ctx.arc(0, 0, softRadius * 1.2 * scale, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();
}

function drawAnimeSpeedLines(
  ctx: CanvasRenderingContext2D,
  hx: number,
  hy: number,
  maxSpan: number,
  hardRadius: number,
  timestamp: number,
  baseScale: number
): void {
  const tick = Math.floor(timestamp / 42);
  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.translate(hx, hy);

  for (let i = 0; i < SPEED_LINE_COUNT; i += 1) {
    const seed = tick * 31.7 + i * 17.3;
    const angle = (i / SPEED_LINE_COUNT) * Math.PI * 2 + (pseudoRandom(seed) - 0.5) * 0.08;
    const outerR = maxSpan * 0.98;
    const innerR = Math.max(
      hardRadius * 2.25,
      maxSpan * (0.28 + pseudoRandom(seed + 1.5) * 0.24)
    );
    const halfOuterW = (2.5 + pseudoRandom(seed + 2.8) * 7.5) * baseScale;
    const alpha = 0.28 + pseudoRandom(seed + 4.1) * 0.48;

    ctx.save();
    ctx.rotate(angle);
    ctx.fillStyle = i % 3 === 0
      ? `rgba(255, 252, 230, ${alpha})`
      : i % 2 === 0
        ? `rgba(255, 224, 102, ${alpha * 0.86})`
        : `rgba(255, 179, 71, ${alpha * 0.74})`;
    ctx.beginPath();
    ctx.moveTo(innerR, 0);
    ctx.lineTo(outerR, -halfOuterW);
    ctx.lineTo(outerR, halfOuterW);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  ctx.restore();
}

function drawFrontBlast(
  ctx: CanvasRenderingContext2D,
  hx: number,
  hy: number,
  width: number,
  height: number,
  hardRadius: number,
  timestamp: number,
  baseScale: number
): void {
  const flicker =
    0.92 + Math.sin(timestamp * 0.06) * 0.08 + Math.cos(timestamp * 0.091) * 0.05;
  const maxSpan = Math.hypot(width, height);
  const tPhase = timestamp * 0.032;

  ctx.save();
  ctx.globalCompositeOperation = 'lighter';
  ctx.translate(hx, hy);

  const bloomR = Math.max(hardRadius * 3.8, maxSpan * 0.42) * flicker;
  const bloomGrad = ctx.createRadialGradient(0, 0, hardRadius * 0.1, 0, 0, bloomR);
  bloomGrad.addColorStop(0, 'rgba(255, 255, 255, 0.94)');
  bloomGrad.addColorStop(0.26, 'rgba(255, 224, 102, 0.68)');
  bloomGrad.addColorStop(0.6, 'rgba(255, 179, 71, 0.34)');
  bloomGrad.addColorStop(1, 'rgba(255, 119, 34, 0)');
  ctx.fillStyle = bloomGrad;
  ctx.beginPath();
  ctx.arc(0, 0, bloomR, 0, Math.PI * 2);
  ctx.fill();

  const rayRot = timestamp * 0.0018;
  for (const ray of BLAST_RAYS) {
    const shimmer = 0.68 + Math.sin(timestamp * 0.026 + ray.phase) * 0.32;
    const rayLen = maxSpan * 0.9 * ray.lengthFactor * (0.88 + shimmer * 0.16);
    const halfBaseW = hardRadius * 0.3 * ray.widthFactor * shimmer;

    ctx.save();
    ctx.rotate(ray.angleOffset + rayRot);

    const rayGrad = ctx.createLinearGradient(0, 0, rayLen, 0);
    rayGrad.addColorStop(0, `rgba(255, 224, 102, ${0.84 * shimmer})`);
    rayGrad.addColorStop(0.32, `rgba(255, 179, 71, ${0.48 * shimmer})`);
    rayGrad.addColorStop(0.75, `rgba(255, 119, 34, ${0.18 * shimmer})`);
    rayGrad.addColorStop(1, 'rgba(255, 119, 34, 0)');
    ctx.fillStyle = rayGrad;
    ctx.beginPath();
    ctx.moveTo(0, -halfBaseW);
    ctx.lineTo(rayLen, 0);
    ctx.lineTo(0, halfBaseW);
    ctx.closePath();
    ctx.fill();

    if (ray.isMajor) {
      const coreGrad = ctx.createLinearGradient(0, 0, rayLen * 0.72, 0);
      coreGrad.addColorStop(0, `rgba(255, 255, 255, ${0.96 * shimmer})`);
      coreGrad.addColorStop(0.5, `rgba(255, 252, 230, ${0.46 * shimmer})`);
      coreGrad.addColorStop(1, 'rgba(255, 252, 230, 0)');
      ctx.fillStyle = coreGrad;
      ctx.beginPath();
      ctx.moveTo(0, -halfBaseW * 0.28);
      ctx.lineTo(rayLen * 0.72, 0);
      ctx.lineTo(0, halfBaseW * 0.28);
      ctx.closePath();
      ctx.fill();
    }

    ctx.restore();
  }

  drawJaggedPolygon(
    ctx,
    0,
    0,
    hardRadius * 2.15 * flicker,
    18,
    0.4,
    timestamp * 0.004,
    tPhase,
    'rgba(255, 119, 34, 0.78)'
  );
  drawJaggedPolygon(
    ctx,
    0,
    0,
    hardRadius * 1.52 * flicker,
    16,
    0.34,
    -timestamp * 0.0055,
    tPhase * 1.35,
    'rgba(255, 224, 102, 0.92)'
  );
  drawJaggedPolygon(
    ctx,
    0,
    0,
    hardRadius * 0.95 * flicker,
    14,
    0.26,
    timestamp * 0.007,
    tPhase * 1.75,
    'rgba(255, 252, 230, 0.99)'
  );

  for (let i = 0; i < 3; i += 1) {
    const phase = (timestamp * 0.003 + i / 3) % 1;
    const eased = 1 - Math.pow(1 - phase, 2.2);
    const ringR = hardRadius * 0.55 + eased * maxSpan * 0.64;
    const alpha = (1 - phase) * 0.85;

    ctx.strokeStyle = `rgba(255, 179, 71, ${alpha * 0.68})`;
    ctx.lineWidth = Math.max(3, (1 - phase) * 16 * baseScale);
    ctx.beginPath();
    ctx.arc(0, 0, ringR, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = `rgba(255, 252, 230, ${alpha})`;
    ctx.lineWidth = Math.max(1.5, (1 - phase) * 4.2 * baseScale);
    ctx.beginPath();
    ctx.arc(0, 0, ringR, 0, Math.PI * 2);
    ctx.stroke();
  }

  ctx.restore();
}

function drawDebugStatusReadout(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  baseScale: number
): void {
  const modeLabel =
    state.mode === 'firing'
      ? 'FIRING'
      : state.mode === 'operationX'
        ? 'OPERATION X'
        : 'IDLE';
  const text = `X-BURNER: ${modeLabel}  ·  FRONT: ${state.frontHandState}`;
  const fontSize = Math.max(10, Math.round(11 * baseScale));
  const y = height - Math.max(58, height * 0.075);

  ctx.save();
  ctx.translate(width / 2, y);
  ctx.scale(-1, 1);

  ctx.font = `700 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
  const metrics = ctx.measureText(text);
  const padX = 10 * baseScale;
  const boxW = metrics.width + padX * 2;
  const boxH = fontSize + 10 * baseScale;

  ctx.fillStyle = 'rgba(9, 9, 11, 0.62)';
  ctx.strokeStyle =
    state.mode === 'firing'
      ? 'rgba(255, 119, 34, 0.75)'
      : state.mode === 'operationX'
        ? 'rgba(255, 179, 71, 0.68)'
        : 'rgba(161, 161, 170, 0.35)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(-boxW / 2, -boxH / 2, boxW, boxH, boxH / 2);
  ctx.fill();
  ctx.stroke();

  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle =
    state.mode === 'firing'
      ? '#ffe066'
      : state.mode === 'operationX'
        ? '#fffce6'
        : 'rgba(228, 228, 231, 0.78)';
  ctx.fillText(text, 0, 0.5);
  ctx.restore();
}

export const xBurner: AnimeEffect = {
  id: 'x-burner',
  priority: 20,

  isActive(): boolean {
    return state.mode !== 'idle';
  },

  reset(): void {
    activeAudio?.stop('operation-x');
    activeAudio?.stop('x-burner-fire');
    activeAudio = null;
    resetState(true);
  },

  detect(frame: VisionFrame): boolean {
    const dtMs = Math.min(Math.max(frame.deltaTime * 1000, 1), 100);
    const validHands = frame.landmarks.filter(
      (h) => h.length >= 21 && getHandSize(h) >= MIN_HAND_SIZE
    );
    let poseDetected = false;

    if (validHands.length >= 2) {
      const h0 = validHands[0];
      const h1 = validHands[1];
      const size0 = getHandSize(h0);
      const size1 = getHandSize(h1);

      const is0Larger = size0 >= size1;
      const rawFront = is0Larger ? h0 : h1;
      const rawBack = is0Larger ? h1 : h0;
      const rawFrontSize = is0Larger ? size0 : size1;
      const rawBackSize = is0Larger ? size1 : size0;

      const frontHand = rawFront;
      const backHand = rawBack;
      const frontSize = rawFrontSize;
      const backSize = rawBackSize;

      const hasSizeSeparation = rawFrontSize > rawBackSize * FRONT_SIZE_RATIO;
      const frontIsFist = isFist(frontHand);
      const frontReleased = !frontIsFist || countExtendedFingers(frontHand) >= 3;
      const backIsOpen = isOpenPalm(backHand);

      state.frontHandState = classifyFrontHand(frontHand);

      if (state.mode === 'idle') {
        if (hasSizeSeparation && frontIsFist && backIsOpen) {
          state.mode = 'operationX';
          state.powerLevel = 0.15;
          state.lostTrackingTimer = 0;
          state.frontPos = { x: frontHand[9].x, y: frontHand[9].y };
          state.backPos = { x: backHand[9].x, y: backHand[9].y };
          state.frontSize = frontSize;
          state.backSize = backSize;
          poseDetected = true;
        }
      } else if (state.mode === 'operationX') {
        state.frontPos = { x: frontHand[9].x, y: frontHand[9].y };
        state.backPos = { x: backHand[9].x, y: backHand[9].y };
        state.frontSize = frontSize;
        state.backSize = backSize;

        if (frontReleased) {
          // Release fist -> fire X-Burner immediately even if back hand briefly flickers.
          state.mode = 'firing';
          state.firedAt = frame.timestamp;
          state.powerLevel = 1;
          state.lostTrackingTimer = 0;
          poseDetected = true;
        } else {
          // Still holding front fist: hold Operation X smoothly.
          state.lostTrackingTimer = 0;
          poseDetected = true;
        }
      } else {
        // Currently firing.
        state.frontPos = { x: frontHand[9].x, y: frontHand[9].y };
        state.backPos = { x: backHand[9].x, y: backHand[9].y };
        state.frontSize = frontSize;
        state.backSize = backSize;

        if (frontIsFist && backIsOpen) {
          state.mode = 'operationX';
          state.powerLevel = 0.85;
          state.lostTrackingTimer = 0;
          poseDetected = true;
        } else if (frontReleased) {
          state.lostTrackingTimer = 0;
          poseDetected = true;
        } else {
          state.lostTrackingTimer += dtMs;
        }
      }
    } else if (validHands.length === 1) {
      const solo = validHands[0];
      const soloSize = getHandSize(solo);
      const isLargeEnough = soloSize >= MIN_FRONT_SOLO_SIZE;
      state.frontHandState = isLargeEnough ? classifyFrontHand(solo) : 'NONE';

      if (state.mode === 'operationX' && isLargeEnough) {
        state.frontPos = { x: solo[9].x, y: solo[9].y };
        state.frontSize = soloSize;

        if (!isFist(solo) || countExtendedFingers(solo) >= 3) {
          // Allow firing immediately if the small back hand briefly dropped while releasing.
          state.mode = 'firing';
          state.firedAt = frame.timestamp;
          state.powerLevel = 1;
          state.lostTrackingTimer = 0;
          poseDetected = true;
        } else {
          state.lostTrackingTimer += dtMs;
        }
      } else if (state.mode === 'firing' && isLargeEnough && !isFist(solo)) {
        // Keep firing smoothly from the remaining large hand during the grace period.
        state.frontPos = { x: solo[9].x, y: solo[9].y };
        state.frontSize = soloSize;
        state.lostTrackingTimer += dtMs * 0.65;
      } else if (state.mode !== 'idle') {
        state.lostTrackingTimer += dtMs;
      }
    } else {
      state.frontHandState = 'NONE';
      if (state.mode !== 'idle') {
        state.lostTrackingTimer += dtMs;
      }
    }

    if (state.mode !== 'idle' && state.lostTrackingTimer >= LOST_TRACKING_GRACE_MS) {
      resetState();
      poseDetected = false;
    }

    return poseDetected;
  },

  render(frame: VisionFrame, effectCtx: EffectContext): void {
    const { ctx, particles, audio } = effectCtx;
    activeAudio = audio;
    const { width, height, timestamp, deltaTime } = frame;
    const baseScale = Math.max(0.7, Math.min(1.5, Math.min(width, height) / 720));

    if (state.mode !== state.prevMode) {
      if (state.mode === 'operationX') {
        audio.stop('x-burner-fire');
        audio.play('operation-x');
      } else if (state.mode === 'firing') {
        audio.stop('operation-x');
        audio.play('x-burner-fire');
      } else {
        audio.stop('operation-x');
      }
      state.prevMode = state.mode;
    }

    if (state.mode === 'idle' || !state.frontPos) {
      drawDebugStatusReadout(ctx, width, height, baseScale);
      return;
    }

    const isFiring = state.mode === 'firing';
    if (!isFiring) {
      // Smoothly ramp power gauge toward ~97.5% and hold/pulse until manual firing.
      state.powerLevel = Math.min(
        0.975,
        state.powerLevel + deltaTime / POWER_RAMP_SECONDS
      );
    }

    const hx = state.frontPos.x * width;
    const hy = state.frontPos.y * height;
    const fallbackBack = state.backPos ?? {
      x: Math.min(0.92, Math.max(0.08, state.frontPos.x + 0.25)),
      y: state.frontPos.y,
    };
    const sx = fallbackBack.x * width;
    const sy = fallbackBack.y * height;

    const refDim = Math.min(width, height);
    const frontSizePx = state.frontSize * refDim;
    const backSizePx = state.backSize * refDim;

    const dtScale = Math.min(deltaTime * 60, 1.5);
    const hardRadius = Math.max(46, Math.min(150, frontSizePx * 0.98));
    const softRadius = Math.max(28, Math.min(88, backSizePx * 0.8));
    const maxSpan = Math.hypot(width, height);

    // 1. Soft Flame exhaust flames behind the back open palm.
    const backAngle = Math.atan2(sy - hy, sx - hx);
    const softCount = Math.max(4, Math.round((isFiring ? 10 : 5) * dtScale));
    for (let i = 0; i < softCount; i += 1) {
      const spread = (Math.random() - 0.5) * 1.15;
      const a = backAngle + spread;
      const speed = (isFiring ? 4.8 + Math.random() * 6.5 : 2.4 + Math.random() * 3.6) * baseScale;
      particles.emit({
        x: sx + (Math.random() - 0.5) * softRadius * 0.4,
        y: sy + (Math.random() - 0.5) * softRadius * 0.4,
        vx: Math.cos(a) * speed,
        vy: Math.sin(a) * speed,
        size: (isFiring ? 10 + Math.random() * 11 : 6.5 + Math.random() * 7.5) * baseScale,
        maxLife: 0.28 + Math.random() * 0.3,
        color: SOFT_FLAME_COLORS[Math.floor(Math.random() * SOFT_FLAME_COLORS.length)],
        type: 'flame',
        drag: 0.96,
      });
    }

    // 2. Front hand particles (subtle charging sparks in Phase 1, radial blast streaks in Phase 2).
    if (!isFiring) {
      const chargeCount = Math.max(3, Math.round((5 + state.powerLevel * 5) * dtScale));
      for (let i = 0; i < chargeCount; i += 1) {
        const a = Math.random() * Math.PI * 2;
        const dist = hardRadius * (1.2 + Math.random() * 1.6);
        const speed = (3.5 + Math.random() * 4.5) * baseScale;
        particles.emit({
          x: hx + Math.cos(a) * dist,
          y: hy + Math.sin(a) * dist,
          vx: -Math.cos(a) * speed - Math.sin(a) * 1.4 * baseScale,
          vy: -Math.sin(a) * speed + Math.cos(a) * 1.4 * baseScale,
          size: (i % 3 === 0 ? 5.5 + Math.random() * 5 : 1.8 + Math.random() * 2.2) * baseScale,
          maxLife: Math.min(0.5, Math.max(0.18, dist / (speed * 60))),
          color: CHARGE_SPARK_COLORS[Math.floor(Math.random() * CHARGE_SPARK_COLORS.length)],
          type: i % 3 === 0 ? 'flame' : 'spark',
        });
      }

      drawSoftFlameExhaust(ctx, sx, sy, backAngle, softRadius, false, timestamp, baseScale);

      // Subtle glowing flame aura around the front fist behind the contact-lens HUD.
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      const fistR = hardRadius * (0.65 + state.powerLevel * 0.35);
      drawJaggedPolygon(
        ctx,
        hx,
        hy,
        fistR,
        10,
        0.3,
        timestamp * 0.003,
        timestamp * 0.016,
        'rgba(255, 179, 71, 0.45)'
      );
      drawJaggedPolygon(
        ctx,
        hx,
        hy,
        fistR * 0.6,
        8,
        0.24,
        -timestamp * 0.004,
        timestamp * 0.022,
        'rgba(255, 224, 102, 0.68)'
      );
      ctx.restore();

      // Draw Tsuna's iconic centered contact-lens "Operation X" HUD.
      drawContactLensHud(ctx, width, height, state.powerLevel, timestamp, baseScale);
      drawDebugStatusReadout(ctx, width, height, baseScale);
      return;
    }

    // --- Phase 2: X-Burner Firing ---
    const sparkCount = Math.max(10, Math.round(16 * dtScale));
    for (let i = 0; i < sparkCount; i += 1) {
      const a = Math.random() * Math.PI * 2;
      const speed = (16 + Math.random() * 26) * baseScale;
      const offset = Math.random() * hardRadius * 0.45;
      particles.emit({
        x: hx + Math.cos(a) * offset,
        y: hy + Math.sin(a) * offset,
        vx: Math.cos(a) * speed,
        vy: Math.sin(a) * speed,
        size: (2.4 + Math.random() * 3.6) * baseScale,
        maxLife: 0.2 + Math.random() * 0.26,
        color: BLAST_SPARK_COLORS[Math.floor(Math.random() * BLAST_SPARK_COLORS.length)],
        type: 'spark',
      });
    }

    drawVignette(ctx, width, height, 0.95, 1);

    const sinceFire = timestamp - state.firedAt;
    const recoilBoost = sinceFire < 180 ? 1 + (1 - sinceFire / 180) * 0.9 : 1;
    const shakeAmp = 12 * recoilBoost * baseScale;
    const shakeX = (Math.random() - 0.5) * shakeAmp;
    const shakeY = (Math.random() - 0.5) * shakeAmp;

    ctx.save();
    ctx.translate(shakeX, shakeY);
    drawSoftFlameExhaust(ctx, sx, sy, backAngle, softRadius, true, timestamp, baseScale);
    drawAnimeSpeedLines(ctx, hx, hy, maxSpan, hardRadius, timestamp, baseScale);
    drawFrontBlast(ctx, hx, hy, width, height, hardRadius, timestamp, baseScale);
    ctx.restore();

    // Brief white-gold impact flash during the first ~125ms.
    if (sinceFire >= 0 && sinceFire < IMPACT_FLASH_MS) {
      const flashAlpha = Math.pow(1 - sinceFire / IMPACT_FLASH_MS, 1.5) * 0.86;
      ctx.save();
      ctx.globalCompositeOperation = 'lighter';
      const flashGrad = ctx.createRadialGradient(hx, hy, 10, hx, hy, maxSpan * 0.95);
      flashGrad.addColorStop(0, `rgba(255, 255, 255, ${flashAlpha})`);
      flashGrad.addColorStop(0.5, `rgba(255, 252, 230, ${flashAlpha * 0.78})`);
      flashGrad.addColorStop(1, `rgba(255, 179, 71, ${flashAlpha * 0.36})`);
      ctx.fillStyle = flashGrad;
      ctx.fillRect(0, 0, width, height);
      ctx.restore();
    }

    const titleY = height - Math.max(102, height * 0.145);
    const pulse = 0.88 + Math.sin(timestamp * 0.018) * 0.12;
    const fontSize = Math.max(24, Math.min(44, Math.round(width * 0.036)));
    const grad = ctx.createLinearGradient(0, -fontSize / 2, 0, fontSize / 2);
    grad.addColorStop(0, '#ffffff');
    grad.addColorStop(0.35, '#fffce6');
    grad.addColorStop(0.68, '#ffe066');
    grad.addColorStop(1, '#ff7722');
    drawUnmirroredLabel(
      ctx,
      'X-BURNER!!',
      width / 2 + shakeX * 0.35,
      titleY + shakeY * 0.35,
      `900 italic ${fontSize}px Inter, system-ui, sans-serif`,
      grad,
      `rgba(255, 119, 34, ${0.96 * pulse})`,
      24,
      5,
      width * 0.9
    );
    drawDebugStatusReadout(ctx, width, height, baseScale);
  },
};
