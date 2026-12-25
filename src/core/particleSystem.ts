export type ParticleType = 'dot' | 'spark' | 'flame';

export interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  life: number;
  maxLife: number;
  color: string;
  type: ParticleType;
  drag: number;
}

export interface ParticleEmitOptions {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  maxLife: number;
  life?: number;
  color: string;
  type?: ParticleType;
  drag?: number;
}

const DEFAULT_MAX_PARTICLES = 500;
const BASE_FRAME_SECONDS = 1 / 60;

export class ParticleSystem {
  private particles: Particle[] = [];
  private readonly maxParticles: number;

  constructor(maxParticles: number = DEFAULT_MAX_PARTICLES) {
    this.maxParticles = Math.max(1, maxParticles);
  }

  emit(options: ParticleEmitOptions): void {
    const particle: Particle = {
      x: options.x,
      y: options.y,
      vx: options.vx,
      vy: options.vy,
      size: options.size,
      life: options.life ?? options.maxLife,
      maxLife: options.maxLife,
      color: options.color,
      type: options.type ?? 'dot',
      drag: options.drag ?? 1,
    };

    if (this.particles.length >= this.maxParticles) {
      // Drop the oldest particle so new bursts always appear smoothly.
      this.particles.shift();
    }

    this.particles.push(particle);
  }

  update(deltaTime: number = BASE_FRAME_SECONDS): void {
    const clampedDt = Math.min(Math.max(deltaTime, 0.001), 0.05);
    const step = clampedDt / BASE_FRAME_SECONDS;

    let writeIndex = 0;
    for (let i = 0; i < this.particles.length; i += 1) {
      const p = this.particles[i];
      p.life -= clampedDt;
      if (p.life <= 0) continue;

      if (p.drag !== 1) {
        const damping = Math.pow(p.drag, step);
        p.vx *= damping;
        p.vy *= damping;
      }

      p.x += p.vx * step;
      p.y += p.vy * step;

      this.particles[writeIndex] = p;
      writeIndex += 1;
    }

    this.particles.length = writeIndex;
  }

  draw(ctx: CanvasRenderingContext2D): void {
    if (this.particles.length === 0) return;

    ctx.save();
    ctx.globalCompositeOperation = 'lighter';

    for (let i = 0; i < this.particles.length; i += 1) {
      const p = this.particles[i];
      const ratio = Math.max(0, Math.min(1, p.life / p.maxLife));
      // Smooth ease-out fade & subtle shrink curve.
      const fade = ratio * ratio * (3 - 2 * ratio);
      const shrink = 0.28 + Math.pow(ratio, 0.65) * 0.72;

      if (p.type === 'spark') {
        this.drawSpark(ctx, p, ratio, fade, shrink);
      } else if (p.type === 'flame') {
        this.drawFlame(ctx, p, fade, shrink);
      } else {
        this.drawDot(ctx, p, fade, shrink);
      }
    }

    ctx.restore();
  }

  private drawDot(
    ctx: CanvasRenderingContext2D,
    p: Particle,
    fade: number,
    shrink: number
  ): void {
    const radius = Math.max(0.5, p.size * shrink);

    ctx.globalAlpha = fade * 0.32;
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius * 1.85, 0, Math.PI * 2);
    ctx.fill();

    ctx.globalAlpha = fade * 0.9;
    ctx.beginPath();
    ctx.arc(p.x, p.y, radius * 0.7, 0, Math.PI * 2);
    ctx.fill();
  }

  private drawSpark(
    ctx: CanvasRenderingContext2D,
    p: Particle,
    ratio: number,
    fade: number,
    shrink: number
  ): void {
    const speed = Math.hypot(p.vx, p.vy);
    const angle = speed > 0.05 ? Math.atan2(p.vy, p.vx) : 0;
    const len = Math.max(p.size * 3.2, speed * (2.6 + ratio * 2.2));
    const halfW = Math.max(0.75, p.size * 0.44 * shrink);

    ctx.save();
    ctx.translate(p.x, p.y);
    ctx.rotate(angle);

    // Outer amber-orange tapered streak (#ffe066 -> #ffb347 -> #ff7722).
    const outerGrad = ctx.createLinearGradient(len * 0.42, 0, -len * 0.95, 0);
    outerGrad.addColorStop(0, '#ffe066');
    outerGrad.addColorStop(0.4, '#ffb347');
    outerGrad.addColorStop(1, '#ff7722');
    ctx.globalAlpha = fade * 0.64;
    ctx.fillStyle = outerGrad;
    ctx.beginPath();
    ctx.moveTo(len * 0.42, 0);
    ctx.lineTo(0, halfW * 1.45);
    ctx.lineTo(-len * 0.95, 0);
    ctx.lineTo(0, -halfW * 1.45);
    ctx.closePath();
    ctx.fill();

    // Razor-sharp white-gold inner needle (#fffce6 -> #ffe066 -> #ffb347).
    const innerGrad = ctx.createLinearGradient(len * 0.38, 0, -len * 0.72, 0);
    innerGrad.addColorStop(0, '#fffce6');
    innerGrad.addColorStop(0.55, '#ffe066');
    innerGrad.addColorStop(1, '#ffb347');
    ctx.globalAlpha = fade * 0.96;
    ctx.fillStyle = innerGrad;
    ctx.beginPath();
    ctx.moveTo(len * 0.38, 0);
    ctx.lineTo(0, halfW * 0.55);
    ctx.lineTo(-len * 0.72, 0);
    ctx.lineTo(0, -halfW * 0.55);
    ctx.closePath();
    ctx.fill();

    ctx.restore();
  }

  private drawFlame(
    ctx: CanvasRenderingContext2D,
    p: Particle,
    fade: number,
    shrink: number
  ): void {
    const speed = Math.hypot(p.vx, p.vy);
    const angle = speed > 0.15 ? Math.atan2(p.vy, p.vx) : -Math.PI / 2;
    const r = Math.max(1.2, p.size * shrink);

    ctx.save();
    ctx.translate(p.x, p.y);
    ctx.rotate(angle);

    // Outer luminous flare (amber-orange to deep orange teardrop tongue).
    const outerGrad = ctx.createLinearGradient(-r * 0.7, 0, r * 1.85, 0);
    outerGrad.addColorStop(0, '#ffb347');
    outerGrad.addColorStop(0.58, '#ff7722');
    outerGrad.addColorStop(1, 'rgba(255, 119, 34, 0.35)');
    ctx.globalAlpha = fade * 0.54;
    ctx.fillStyle = outerGrad;
    this.traceFlameTongue(ctx, r * 1.28, r * 0.84);
    ctx.fill();

    // Mid bright golden-amber flame layer.
    const midGrad = ctx.createLinearGradient(-r * 0.5, 0, r * 1.3, 0);
    midGrad.addColorStop(0, '#ffe066');
    midGrad.addColorStop(0.62, '#ffb347');
    midGrad.addColorStop(1, '#ff7722');
    ctx.globalAlpha = fade * 0.8;
    ctx.fillStyle = midGrad;
    this.traceFlameTongue(ctx, r * 0.9, r * 0.56);
    ctx.fill();

    // Hot white-yellow inner core.
    const coreGrad = ctx.createLinearGradient(-r * 0.3, 0, r * 0.78, 0);
    coreGrad.addColorStop(0, '#fffce6');
    coreGrad.addColorStop(0.6, '#ffe066');
    coreGrad.addColorStop(1, '#ffb347');
    ctx.globalAlpha = fade * 0.96;
    ctx.fillStyle = coreGrad;
    this.traceFlameTongue(ctx, r * 0.54, r * 0.3);
    ctx.fill();

    ctx.restore();
  }

  private traceFlameTongue(
    ctx: CanvasRenderingContext2D,
    length: number,
    halfWidth: number
  ): void {
    ctx.beginPath();
    ctx.moveTo(-length * 0.55, 0);
    ctx.quadraticCurveTo(-length * 0.1, -halfWidth, length * 1.45, 0);
    ctx.quadraticCurveTo(-length * 0.1, halfWidth, -length * 0.55, 0);
    ctx.closePath();
  }

  clear(): void {
    this.particles.length = 0;
  }

  get count(): number {
    return this.particles.length;
  }
}
