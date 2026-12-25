import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import type { AnimeEffect, EffectContext, VisionFrame } from '../../types/effect';
import { isFist } from './xBurner';

const FLAME_EDGE_COLORS = ['#ff7722', '#ffb347', '#ffe066'];
const SPARK_COLORS = ['#ff7722', '#ffb347', '#ffe066', '#fffce6', '#ffffff'];

const FINGER_PAIRS: ReadonlyArray<readonly [tip: number, pip: number]> = [
  [8, 6], // Index
  [12, 10], // Middle
  [16, 14], // Ring
  [20, 18], // Pinky
];

const MAX_PALM_DISTANCE = 0.36;
const MAX_HORIZONTAL_SPREAD = 0.28;
const CHARGE_DURATION_SECONDS = 2.75;
const DECAY_DURATION_SECONDS = 0.6;
const LOST_TRACKING_GRACE_MS = 350;

const RAY_COUNT = 22;
const RAYS = Array.from({ length: RAY_COUNT }, (_, i) => ({
  angleOffset: (i / RAY_COUNT) * Math.PI * 2 + (i % 3 === 1 ? 0.05 : i % 3 === 2 ? -0.04 : 0),
  lengthFactor: i % 4 === 0 ? 1.0 : i % 2 === 0 ? 0.68 : 0.42,
  widthFactor: i % 4 === 0 ? 1.0 : i % 2 === 0 ? 0.55 : 0.32,
  isMajor: i % 2 === 0,
  phase: i * 1.43,
}));

function dist2D(a: NormalizedLandmark, b: NormalizedLandmark): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function easeOutCubic(t: number): number {
  const c = clamp01(t);
  return 1 - Math.pow(1 - c, 3);
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

function stochasticCount(rate: number): number {
  if (rate <= 0) return 0;
  const whole = Math.floor(rate);
  return whole + (Math.random() < rate - whole ? 1 : 0);
}

/**
 * Deterministic lightweight hash for crisp anime-style frame-quantized jitter.
 */
function pseudoRandom(seed: number): number {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return x - Math.floor(x);
}

function isReasonablyOpenHand(hand: NormalizedLandmark[]): boolean {
  if (hand.length < 21) return false;

  const wrist = hand[0];
  const palmCenter = hand[9];
  const palmSize = dist2D(wrist, palmCenter);
  if (palmSize < 0.035) return false;

  let openFingers = 0;
  for (const [tipIdx, pipIdx] of FINGER_PAIRS) {
    const tipDist = dist2D(hand[tipIdx], wrist);
    const pipDist = dist2D(hand[pipIdx], wrist);
    if (tipDist > pipDist * 1.02 && tipDist > palmSize * 1.08) {
      openFingers += 1;
    }
  }

  return openFingers >= 3;
}

function drawCinematicVignette(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  midX: number,
  midY: number,
  pulse: number,
  intensity: number
): void {
  const strength = smoothstep(0.02, 0.95, intensity);
  if (strength <= 0.002) return;

  const surge = intensity * intensity;
  const maxR = Math.hypot(width, height) * 0.72;
  const cx = width * 0.5 * 0.65 + midX * 0.35;
  const cy = height * 0.5 * 0.65 + midY * 0.35;

  ctx.save();
  ctx.globalCompositeOperation = 'source-over';
  const vignette = ctx.createRadialGradient(cx, cy, maxR * 0.26, cx, cy, maxR);
  vignette.addColorStop(0, 'rgba(0, 0, 0, 0)');
  vignette.addColorStop(0.62, `rgba(24, 12, 2, ${0.26 * strength})`);
  vignette.addColorStop(0.88, `rgba(32, 14, 2, ${0.54 * strength})`);
  vignette.addColorStop(1, `rgba(14, 6, 0, ${0.76 * strength})`);
  ctx.fillStyle = vignette;
  ctx.fillRect(0, 0, width, height);

  // Subtle warm amber rim tint along screen edges.
  const rimStrength = strength * (0.65 + surge * 0.5);
  ctx.globalCompositeOperation = 'lighter';
  const rim = ctx.createRadialGradient(width / 2, height / 2, maxR * 0.52, width / 2, height / 2, maxR);
  rim.addColorStop(0, 'rgba(255, 119, 34, 0)');
  rim.addColorStop(0.8, `rgba(255, 119, 34, ${0.12 * pulse * rimStrength})`);
  rim.addColorStop(1, `rgba(255, 179, 71, ${0.24 * pulse * rimStrength})`);
  ctx.fillStyle = rim;
  ctx.fillRect(0, 0, width, height);
  ctx.restore();
}

function drawJaggedCore(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  baseRadius: number,
  spikes: number,
  jaggedness: number,
  rotation: number,
  timePhase: number,
  fillStyle: string
): void {
  const steps = spikes * 2;
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(rotation);
  ctx.fillStyle = fillStyle;
  ctx.beginPath();

  for (let i = 0; i <= steps; i += 1) {
    const a = (i / steps) * Math.PI * 2;
    const isPeak = i % 2 === 0;
    const wave =
      Math.sin(i * 2.1 + timePhase) * 0.14 +
      Math.cos(i * 3.7 - timePhase * 1.4) * 0.08;
    const r = baseRadius * ((isPeak ? 1 + jaggedness : 1 - jaggedness * 0.58) + wave);
    const px = Math.cos(a) * r;
    const py = Math.sin(a) * r;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }

  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawPalmFlamePlumes(
  ctx: CanvasRenderingContext2D,
  px: number,
  py: number,
  midX: number,
  midY: number,
  radius: number,
  timestamp: number,
  directionSign: number,
  intensity: number,
  power: number
): void {
  const fade = smoothstep(0, 0.12, intensity);
  if (fade <= 0.002) return;

  const toMidAngle = Math.atan2(midY - py, midX - px);
  const rot = timestamp * (0.0018 + power * 0.0016) * directionSign;

  ctx.save();
  ctx.translate(px, py);

  // Subtle glowing palm core & crisp geometric seal ring.
  const glowAlpha = fade * (0.38 + power * 0.62);
  const glow = ctx.createRadialGradient(0, 0, radius * 0.08, 0, 0, radius * (1.25 + power * 0.35));
  glow.addColorStop(0, `rgba(255, 252, 230, ${0.88 * glowAlpha})`);
  glow.addColorStop(0.35, `rgba(255, 224, 102, ${0.5 * glowAlpha})`);
  glow.addColorStop(0.72, `rgba(255, 179, 71, ${0.18 * glowAlpha})`);
  glow.addColorStop(1, 'rgba(255, 119, 34, 0)');
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(0, 0, radius * (1.25 + power * 0.35), 0, Math.PI * 2);
  ctx.fill();

  // Sharp curved Dying Will Flame tongues swirling around the palm.
  const tongueAlpha = smoothstep(0.1, 0.72, intensity);
  if (tongueAlpha > 0.01) {
    const tongueCount = 6;
    for (let i = 0; i < tongueCount; i += 1) {
      const a = rot + (i / tongueCount) * Math.PI * 2;
      const flicker = 0.78 + Math.sin(timestamp * 0.018 + i * 2.1) * 0.22;
      const len = radius * (0.55 + power * 0.85 + (i % 2) * 0.45 * power) * flicker;
      const w = radius * (0.14 + power * 0.16) * flicker;
      const curve = radius * (0.2 + power * 0.2) * directionSign;

      ctx.save();
      ctx.rotate(a);
      ctx.fillStyle =
        i % 2 === 0
          ? `rgba(255, 119, 34, ${0.62 * tongueAlpha})`
          : `rgba(255, 179, 71, ${0.68 * tongueAlpha})`;
      ctx.beginPath();
      ctx.moveTo(radius * 0.35, -w);
      ctx.quadraticCurveTo(radius * 0.9, -w * 0.6 + curve, radius * 0.35 + len, curve * 0.8);
      ctx.quadraticCurveTo(radius * 0.85, w * 0.6 + curve * 0.3, radius * 0.35, w);
      ctx.closePath();
      ctx.fill();

      // Inner white-gold flame highlight.
      ctx.fillStyle = `rgba(255, 252, 230, ${0.76 * tongueAlpha})`;
      ctx.beginPath();
      ctx.moveTo(radius * 0.4, -w * 0.38);
      ctx.quadraticCurveTo(radius * 0.75, -w * 0.2 + curve * 0.55, radius * 0.4 + len * 0.65, curve * 0.48);
      ctx.quadraticCurveTo(radius * 0.72, w * 0.2 + curve * 0.2, radius * 0.4, w * 0.38);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  }

  // Converging flame ribbon licking toward the midpoint core.
  const ribbonAlpha = smoothstep(0.18, 0.78, intensity);
  const distToMid = Math.hypot(midX - px, midY - py);
  if (ribbonAlpha > 0.01 && distToMid > radius * 0.6) {
    ctx.save();
    ctx.rotate(toMidAngle);
    const wave = Math.sin(timestamp * 0.02 + directionSign) * radius * 0.32 * (0.5 + power * 0.5);
    const ribHalfW = radius * (0.1 + power * 0.16);
    const ribGrad = ctx.createLinearGradient(0, 0, distToMid, 0);
    ribGrad.addColorStop(0, `rgba(255, 119, 34, ${0.65 * ribbonAlpha})`);
    ribGrad.addColorStop(0.42, `rgba(255, 179, 71, ${0.72 * ribbonAlpha})`);
    ribGrad.addColorStop(0.75, `rgba(255, 224, 102, ${0.84 * ribbonAlpha})`);
    ribGrad.addColorStop(1, `rgba(255, 252, 230, ${0.94 * ribbonAlpha})`);
    ctx.fillStyle = ribGrad;
    ctx.beginPath();
    ctx.moveTo(0, -ribHalfW);
    ctx.quadraticCurveTo(distToMid * 0.5, wave - ribHalfW * 0.58, distToMid, 0);
    ctx.quadraticCurveTo(distToMid * 0.5, wave + ribHalfW * 0.58, 0, ribHalfW);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // Crisp segmented hand seal ring.
  const ringAlpha = smoothstep(0.05, 0.45, intensity) * (0.35 + power * 0.65);
  ctx.save();
  ctx.rotate(-rot * 1.15);
  ctx.strokeStyle = `rgba(255, 224, 102, ${0.78 * ringAlpha})`;
  ctx.lineWidth = Math.max(1.2, radius * 0.055);
  ctx.setLineDash([radius * 0.55, radius * 0.28, radius * 0.16, radius * 0.24]);
  ctx.beginPath();
  ctx.arc(0, 0, radius * 0.88, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  ctx.restore();
}

function drawLightningArc(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  segments: number,
  jitter: number,
  seed: number,
  baseScale: number,
  alpha: number
): void {
  if (alpha <= 0.01) return;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 4) return;
  const nx = -dy / len;
  const ny = dx / len;

  const points: Array<{ x: number; y: number }> = [{ x: x1, y: y1 }];
  for (let i = 1; i < segments; i += 1) {
    const t = i / segments;
    const envelope = Math.sin(t * Math.PI);
    const offset = (pseudoRandom(seed + i * 7.3) - 0.5) * 2 * jitter * envelope;
    points.push({
      x: x1 + dx * t + nx * offset,
      y: y1 + dy * t + ny * offset,
    });
  }
  points.push({ x: x2, y: y2 });

  const trace = () => {
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length; i += 1) {
      ctx.lineTo(points[i].x, points[i].y);
    }
    ctx.stroke();
  };

  ctx.lineCap = 'round';
  ctx.lineJoin = 'miter';
  ctx.strokeStyle = `rgba(255, 179, 71, ${0.68 * alpha})`;
  ctx.lineWidth = Math.max(2.0, (2.4 + alpha * 1.4) * baseScale);
  trace();

  ctx.strokeStyle = `rgba(255, 252, 230, ${0.96 * alpha})`;
  ctx.lineWidth = Math.max(0.9, (1.0 + alpha * 0.45) * baseScale);
  trace();
}

function drawSkillTitle(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  timestamp: number,
  intensity: number,
  power: number
): void {
  const alpha = smoothstep(0.02, 0.35, intensity) * (0.55 + power * 0.45);
  if (alpha <= 0.01) return;

  const pulse = 0.88 + Math.sin(timestamp * 0.008) * 0.12;
  const fontSize = Math.max(14, Math.min(26, Math.round(width * 0.021)));
  const y = height - Math.max(84, height * 0.12);

  ctx.save();
  ctx.globalAlpha = alpha;
  // Counter-flip canvas CSS `scaleX(-1)` so text reads left-to-right.
  ctx.translate(width / 2, y);
  ctx.scale(-1, 1);

  ctx.font = `700 ${fontSize}px 'Montserrat', 'Noto Sans Thai', sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.letterSpacing = '0.08em';

  ctx.shadowColor = `rgba(255, 179, 71, ${(0.65 + power * 0.35) * pulse})`;
  ctx.shadowBlur = 10 + power * 14;
  ctx.lineWidth = 4;
  ctx.strokeStyle = 'rgba(28, 12, 0, 0.92)';
  ctx.strokeText('ZERO POINT BREAKTHROUGH: REVISED', 0, 0, width * 0.9);

  const textGrad = ctx.createLinearGradient(0, -fontSize / 2, 0, fontSize / 2);
  textGrad.addColorStop(0, '#ffffff');
  textGrad.addColorStop(0.45, '#ffe066');
  textGrad.addColorStop(0.8, '#ffb347');
  textGrad.addColorStop(1, '#ff7722');
  ctx.fillStyle = textGrad;
  ctx.fillText('ZERO POINT BREAKTHROUGH: REVISED', 0, 0, width * 0.9);

  ctx.restore();
}

interface CachedPalm {
  palmX: number;
  palmY: number;
  wristX: number;
  wristY: number;
}

let hasPlayedZeroPoint = false;
let holdIntensity = 0;
let lastFrameTime = 0;
let lostTrackingTimer = 0;
let isPoseCurrentlyHeld = false;
let cachedPalm0: CachedPalm | null = null;
let cachedPalm1: CachedPalm | null = null;
let activeAudio: EffectContext['audio'] | null = null;

function isTwoHandPoseHeld(frame: VisionFrame): boolean {
  if (frame.landmarks.length < 2) return false;

  const hand0 = frame.landmarks[0];
  const hand1 = frame.landmarks[1];
  if (hand0.length < 21 || hand1.length < 21) return false;

  const palm0 = hand0[9];
  const palm1 = hand1[9];
  const dx = Math.abs(palm0.x - palm1.x);
  const dy = Math.abs(palm0.y - palm1.y);
  const palmDist = Math.hypot(dx, dy);

  if (palmDist > MAX_PALM_DISTANCE || dx > MAX_HORIZONTAL_SPREAD) return false;

  const isVerticalOrDiagonal = dy >= dx * 0.25 || palmDist <= 0.2;
  if (!isVerticalOrDiagonal) return false;

  return (
    isReasonablyOpenHand(hand0) &&
    isReasonablyOpenHand(hand1) &&
    !isFist(hand0) &&
    !isFist(hand1)
  );
}

export const zeroPointRevised: AnimeEffect = {
  id: 'zero-point-revised',
  priority: 10,

  isActive(): boolean {
    if (isPoseCurrentlyHeld) return true;
    if (!cachedPalm0 || !cachedPalm1) return false;
    if (holdIntensity > 0.01) return true;
    return holdIntensity > 0 && lostTrackingTimer <= LOST_TRACKING_GRACE_MS;
  },

  reset(): void {
    activeAudio?.stop('zero-point');
    hasPlayedZeroPoint = false;
    holdIntensity = 0;
    lastFrameTime = 0;
    lostTrackingTimer = 0;
    isPoseCurrentlyHeld = false;
    cachedPalm0 = null;
    cachedPalm1 = null;
    activeAudio = null;
  },

  detect(frame: VisionFrame): boolean {
    const rawDtMs =
      lastFrameTime > 0 ? frame.timestamp - lastFrameTime : frame.deltaTime * 1000;
    const dtMs = Math.min(Math.max(rawDtMs, 1), 100);
    const dtSec = dtMs / 1000;
    lastFrameTime = frame.timestamp;

    const poseHeld = isTwoHandPoseHeld(frame);
    isPoseCurrentlyHeld = poseHeld;

    if (poseHeld) {
      lostTrackingTimer = 0;
      holdIntensity = clamp01(holdIntensity + dtSec / CHARGE_DURATION_SECONDS);

      const hand0 = frame.landmarks[0];
      const hand1 = frame.landmarks[1];
      cachedPalm0 = {
        palmX: hand0[9].x,
        palmY: hand0[9].y,
        wristX: hand0[0].x,
        wristY: hand0[0].y,
      };
      cachedPalm1 = {
        palmX: hand1[9].x,
        palmY: hand1[9].y,
        wristX: hand1[0].x,
        wristY: hand1[0].y,
      };
      return true;
    }

    if (holdIntensity > 0) {
      lostTrackingTimer += dtMs;
      if (lostTrackingTimer > LOST_TRACKING_GRACE_MS) {
        holdIntensity = clamp01(holdIntensity - dtSec / DECAY_DURATION_SECONDS);
        if (holdIntensity <= 0.01) {
          holdIntensity = 0;
          lostTrackingTimer = 0;
          hasPlayedZeroPoint = false;
          cachedPalm0 = null;
          cachedPalm1 = null;
        }
      }
      return false;
    }

    holdIntensity = 0;
    lostTrackingTimer = 0;
    hasPlayedZeroPoint = false;
    cachedPalm0 = null;
    cachedPalm1 = null;
    return false;
  },

  render(frame: VisionFrame, effectCtx: EffectContext): void {
    const { ctx, particles, audio } = effectCtx;
    activeAudio = audio;
    const { width, height, timestamp, deltaTime } = frame;
    if (!cachedPalm0 || !cachedPalm1 || holdIntensity <= 0.001) return;

    const intensity = clamp01(holdIntensity);
    const power = easeOutCubic(intensity);
    const surge = intensity * intensity;
    const rayFactor = smoothstep(0.12, 0.95, intensity);
    const arcFactor = smoothstep(0.32, 0.85, intensity);

    if (!hasPlayedZeroPoint && isPoseCurrentlyHeld) {
      hasPlayedZeroPoint = true;
      audio.play('zero-point');
    }

    const p0 = { x: cachedPalm0.palmX * width, y: cachedPalm0.palmY * height };
    const p1 = { x: cachedPalm1.palmX * width, y: cachedPalm1.palmY * height };
    const midX = (p0.x + p1.x) * 0.5;
    const midY = (p0.y + p1.y) * 0.5;

    const palmPx0 = Math.hypot(
      (cachedPalm0.palmX - cachedPalm0.wristX) * width,
      (cachedPalm0.palmY - cachedPalm0.wristY) * height
    );
    const palmPx1 = Math.hypot(
      (cachedPalm1.palmX - cachedPalm1.wristX) * width,
      (cachedPalm1.palmY - cachedPalm1.wristY) * height
    );
    const avgPalmPx = (palmPx0 + palmPx1) * 0.5;
    const baseScale = Math.max(0.75, Math.min(1.5, Math.min(width, height) / 720));
    const maxCoreRadius = Math.max(46, Math.min(128, avgPalmPx * 0.98));
    const coreRadius = maxCoreRadius * (0.24 + power * 0.86 + surge * 0.16);
    const pulse = 1 + Math.sin(timestamp * (0.01 + power * 0.008)) * (0.04 + power * 0.065);
    const dtScale = Math.min(deltaTime * 60, 1.5);
    const emitGate = isPoseCurrentlyHeld
      ? 1
      : lostTrackingTimer <= LOST_TRACKING_GRACE_MS
        ? 0.55
        : 0.15 * intensity;

    // 1. Emit sharp 'flame' tongues swirling inward toward the midpoint.
    const flameCount = stochasticCount(
      (0.25 + power * 6.2 + surge * 4.5) * dtScale * emitGate
    );
    for (let i = 0; i < flameCount; i += 1) {
      const angle = Math.random() * Math.PI * 2;
      const spawnDist =
        coreRadius * (1.15 + power * 1.15 + Math.random() * (1.1 + power * 1.9));
      const sx = midX + Math.cos(angle) * spawnDist;
      const sy = midY + Math.sin(angle) * spawnDist;

      const inwardSpeed =
        (1.6 + power * 2.8 + surge * 1.9 + Math.random() * (1.5 + power * 3.4)) * baseScale;
      const swirlSpeed =
        (0.6 + power * 1.5 + Math.random() * (0.8 + power * 1.9)) *
        baseScale *
        (i % 2 === 0 ? 1 : -0.85);
      const vx = -Math.cos(angle) * inwardSpeed - Math.sin(angle) * swirlSpeed;
      const vy = -Math.sin(angle) * inwardSpeed + Math.cos(angle) * swirlSpeed;

      particles.emit({
        x: sx,
        y: sy,
        vx,
        vy,
        size: (3.2 + power * 4.6 + surge * 2.8 + Math.random() * (2.5 + power * 6.2)) * baseScale,
        maxLife: Math.min(0.68, Math.max(0.22, (spawnDist / (inwardSpeed * 60)) * 0.9)),
        color: FLAME_EDGE_COLORS[Math.floor(Math.random() * FLAME_EDGE_COLORS.length)],
        type: 'flame',
        drag: 0.985,
      });
    }

    // Emit sharp tapered 'spark' streaks zipping inward and bursting off both palms.
    const sparkCount = stochasticCount(
      (0.55 + power * 6.8 + surge * 5.2) * dtScale * emitGate
    );
    for (let i = 0; i < sparkCount; i += 1) {
      const isOutward = i % 3 === 0;
      const angle = Math.random() * Math.PI * 2;
      if (isOutward) {
        const origin = i % 2 === 0 ? p0 : p1;
        const speed = (2.8 + power * 4.8 + surge * 3.2 + Math.random() * (3.5 + power * 8.5)) * baseScale;
        particles.emit({
          x: origin.x + (Math.random() - 0.5) * (8 + power * 8) * baseScale,
          y: origin.y + (Math.random() - 0.5) * (8 + power * 8) * baseScale,
          vx: Math.cos(angle) * speed,
          vy: Math.sin(angle) * speed,
          size: (1.3 + power * 1.4 + Math.random() * (1.2 + power * 2.0)) * baseScale,
          maxLife: 0.18 + Math.random() * (0.16 + power * 0.14),
          color: SPARK_COLORS[Math.floor(Math.random() * SPARK_COLORS.length)],
          type: 'spark',
          drag: 0.96,
        });
      } else {
        const spawnDist =
          coreRadius * (1.4 + power * 1.2 + Math.random() * (1.4 + power * 2.0));
        const speed = (2.6 + power * 4.4 + surge * 2.8 + Math.random() * (3.2 + power * 6.2)) * baseScale;
        particles.emit({
          x: midX + Math.cos(angle) * spawnDist,
          y: midY + Math.sin(angle) * spawnDist,
          vx: -Math.cos(angle) * speed,
          vy: -Math.sin(angle) * speed,
          size: (1.2 + power * 1.3 + Math.random() * (1.0 + power * 1.9)) * baseScale,
          maxLife: Math.min(0.55, Math.max(0.16, (spawnDist / (speed * 60)) * 0.88)),
          color: SPARK_COLORS[Math.floor(Math.random() * SPARK_COLORS.length)],
          type: 'spark',
        });
      }
    }

    // 2. Dark cinematic vignette tinted warm amber so the golden aura pops.
    drawCinematicVignette(ctx, width, height, midX, midY, pulse, intensity);

    ctx.save();
    ctx.globalCompositeOperation = 'lighter';

    // 3. Crisp anime starburst light rays (sharp tapered triangles + white cores).
    const maxRayLength = Math.hypot(width, height) * 0.88;
    const baseRot = timestamp * (0.00025 + power * 0.0003);

    ctx.save();
    ctx.translate(midX, midY);

    if (rayFactor > 0.005) {
      const minorRayFactor = smoothstep(0.35, 0.92, intensity);
      for (const ray of RAYS) {
        const thisRayVis = ray.isMajor ? rayFactor : minorRayFactor;
        if (thisRayVis <= 0.005) continue;

        const shimmer = 0.68 + Math.sin(timestamp * 0.011 + ray.phase) * 0.32;
        const rayLen =
          maxRayLength *
          ray.lengthFactor *
          (0.14 + rayFactor * 0.78 + surge * 0.22) *
          (0.86 + shimmer * 0.18);
        const baseHalfW = coreRadius * (0.09 + rayFactor * 0.17) * ray.widthFactor * shimmer;
        const angle = ray.angleOffset + baseRot;

        ctx.save();
        ctx.rotate(angle);

        // Outer golden tapered triangle.
        const rayGrad = ctx.createLinearGradient(0, 0, rayLen, 0);
        rayGrad.addColorStop(0, `rgba(255, 224, 102, ${0.82 * shimmer * thisRayVis})`);
        rayGrad.addColorStop(0.3, `rgba(255, 179, 71, ${0.48 * shimmer * thisRayVis})`);
        rayGrad.addColorStop(0.72, `rgba(255, 119, 34, ${0.18 * shimmer * thisRayVis})`);
        rayGrad.addColorStop(1, 'rgba(255, 119, 34, 0)');
        ctx.fillStyle = rayGrad;
        ctx.beginPath();
        ctx.moveTo(0, -baseHalfW);
        ctx.lineTo(rayLen, 0);
        ctx.lineTo(0, baseHalfW);
        ctx.closePath();
        ctx.fill();

        // Razor-sharp glowing white inner core triangle on major rays.
        if (ray.isMajor) {
          const coreGrad = ctx.createLinearGradient(0, 0, rayLen * 0.78, 0);
          coreGrad.addColorStop(0, `rgba(255, 252, 230, ${0.96 * shimmer * thisRayVis})`);
          coreGrad.addColorStop(0.45, `rgba(255, 224, 102, ${0.46 * shimmer * thisRayVis})`);
          coreGrad.addColorStop(1, 'rgba(255, 224, 102, 0)');
          ctx.fillStyle = coreGrad;
          ctx.beginPath();
          ctx.moveTo(0, -baseHalfW * 0.28);
          ctx.lineTo(rayLen * 0.78, 0);
          ctx.lineTo(0, baseHalfW * 0.28);
          ctx.closePath();
          ctx.fill();
        }

        ctx.restore();
      }
    }

    // Crisp 4-point diamond star flare at the center.
    const flareVis = smoothstep(0.08, 0.85, intensity);
    if (flareVis > 0.005) {
      const flareLen = coreRadius * (1.5 + flareVis * 3.2 + surge * 0.8) * pulse;
      const flareW = coreRadius * (0.08 + flareVis * 0.1) * pulse;
      for (let k = 0; k < 2; k += 1) {
        ctx.save();
        ctx.rotate(k * (Math.PI / 2) + baseRot * 0.6);
        ctx.fillStyle = `rgba(255, 252, 230, ${0.84 * flareVis})`;
        ctx.beginPath();
        ctx.moveTo(-flareLen, 0);
        ctx.lineTo(0, -flareW);
        ctx.lineTo(flareLen, 0);
        ctx.lineTo(0, flareW);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
    }

    ctx.restore();

    // 4. Multi-layered Dying Will Flame plumes swirling around both palms.
    const sealRadius = Math.max(14, Math.min(68, avgPalmPx * (0.24 + power * 0.28)));
    drawPalmFlamePlumes(ctx, p0.x, p0.y, midX, midY, sealRadius, timestamp, 1, intensity, power);
    drawPalmFlamePlumes(ctx, p1.x, p1.y, midX, midY, sealRadius, timestamp, -1, intensity, power);

    // 5. Jagged golden-white energy core at the midpoint.
    const entryFade = smoothstep(0, 0.08, intensity);
    const bloomAlpha = entryFade * (0.4 + power * 0.6);
    const bloomR = coreRadius * (1.45 + power * 0.75 + surge * 0.35) * pulse;
    const bloomGrad = ctx.createRadialGradient(midX, midY, coreRadius * 0.08, midX, midY, bloomR);
    bloomGrad.addColorStop(0, `rgba(255, 252, 230, ${0.95 * bloomAlpha})`);
    bloomGrad.addColorStop(0.28, `rgba(255, 224, 102, ${0.68 * bloomAlpha})`);
    bloomGrad.addColorStop(0.62, `rgba(255, 179, 71, ${0.3 * bloomAlpha})`);
    bloomGrad.addColorStop(1, 'rgba(255, 119, 34, 0)');
    ctx.fillStyle = bloomGrad;
    ctx.beginPath();
    ctx.arc(midX, midY, bloomR, 0, Math.PI * 2);
    ctx.fill();

    const tPhase = timestamp * 0.012;
    const outerCoreAlpha = smoothstep(0.12, 0.68, intensity);
    const midCoreAlpha = smoothstep(0.04, 0.42, intensity);
    const innerCoreAlpha = entryFade * (0.35 + power * 0.65);

    if (outerCoreAlpha > 0.01) {
      drawJaggedCore(
        ctx,
        midX,
        midY,
        coreRadius * (0.78 + power * 0.24) * pulse,
        14,
        0.16 + power * 0.2,
        timestamp * 0.0022,
        tPhase,
        `rgba(255, 119, 34, ${0.68 * outerCoreAlpha})`
      );
    }
    if (midCoreAlpha > 0.01) {
      drawJaggedCore(
        ctx,
        midX,
        midY,
        coreRadius * (0.55 + power * 0.16) * pulse,
        12,
        0.1 + power * 0.2,
        -timestamp * 0.0031,
        tPhase * 1.3,
        `rgba(255, 224, 102, ${0.88 * midCoreAlpha})`
      );
    }
    drawJaggedCore(
      ctx,
      midX,
      midY,
      coreRadius * (0.36 + power * 0.1) * pulse,
      10,
      0.06 + power * 0.18,
      timestamp * 0.0042,
      tPhase * 1.7,
      `rgba(255, 252, 230, ${0.98 * innerCoreAlpha})`
    );

    // 6. Thin crackling energy arcs / lightning flickers (quantized ~18fps).
    if (arcFactor > 0.01) {
      const arcTick = Math.floor(timestamp / 55);
      const arcCount = Math.round(1 + arcFactor * 4);
      for (let i = 0; i < arcCount; i += 1) {
        const seed = arcTick * 19.1 + i * 41.7;
        const a1 = pseudoRandom(seed) * Math.PI * 2;
        const a2 = a1 + (0.55 + pseudoRandom(seed + 2) * 0.9);
        const r1 = coreRadius * (0.75 + pseudoRandom(seed + 3) * 0.55);
        const r2 = coreRadius * (1.2 + pseudoRandom(seed + 4) * (0.65 + arcFactor * 0.55));
        drawLightningArc(
          ctx,
          midX + Math.cos(a1) * r1,
          midY + Math.sin(a1) * r1,
          midX + Math.cos(a2) * r2,
          midY + Math.sin(a2) * r2,
          6,
          (9 + arcFactor * 7) * baseScale,
          seed + 10,
          baseScale,
          arcFactor
        );
      }

      // Occasional lightning bridge between both palms.
      if (arcFactor > 0.2 && pseudoRandom(arcTick * 3.7) > 0.35) {
        drawLightningArc(
          ctx,
          p0.x,
          p0.y,
          p1.x,
          p1.y,
          7,
          (10 + arcFactor * 8) * baseScale,
          arcTick * 9.3,
          baseScale,
          arcFactor
        );
      }
    }

    ctx.restore();

    drawSkillTitle(ctx, width, height, timestamp, intensity, power);
  },
};
