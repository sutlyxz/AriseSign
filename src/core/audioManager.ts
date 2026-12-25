import { Howl, Howler } from 'howler';

export type SoundKey = 'zero-point' | 'operation-x' | 'x-burner-fire';

interface SoundConfig {
  /**
   * Optional path to a custom audio file in `public/sounds/` (e.g. '/sounds/x-burner.mp3').
   * Leave `null` to use the built-in Web Audio API synthesized SFX fallback.
   */
  src: string | null;
  volume: number;
  loop: boolean;
}

/**
 * Sound configuration map pointing to custom `.mp3` files in `public/sounds/`.
 * All sounds are one-shot (`loop: false`) and triggered by state transitions inside each effect.
 * Automatically falls back to the synthesized Web Audio SFX if a file fails to load.
 */
export const SOUND_CONFIG: Record<SoundKey, SoundConfig> = {
  'zero-point': {
    src: '/sounds/zero-point.mp3',
    volume: 0.7,
    loop: false,
  },
  'operation-x': {
    src: '/sounds/operation-x.mp3',
    volume: 0.7,
    loop: false,
  },
  'x-burner-fire': {
    src: '/sounds/x-burner-fire.mp3',
    volume: 0.9,
    loop: false,
  },
};

const SOUND_STORAGE_KEY = 'studio.soundEnabled';

function readStoredSoundEnabled(): boolean {
  if (typeof window === 'undefined') return true;
  try {
    const raw = window.localStorage.getItem(SOUND_STORAGE_KEY);
    if (raw === 'false') return false;
    if (raw === 'true') return true;
  } catch {
    // Ignore storage access errors (e.g., private browsing / disabled storage)
  }
  return true;
}

let globalSoundEnabled = readStoredSoundEnabled();

export function isGlobalSoundEnabled(): boolean {
  return globalSoundEnabled;
}

export function cancelSpeechSynthesis(): void {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.cancel();
  } catch {
    // Ignore unsupported browser TTS errors
  }
}

export function muteAllAudioElements(muted: boolean): void {
  if (typeof document === 'undefined') return;
  try {
    const els = document.querySelectorAll('audio');
    for (const el of els) {
      el.muted = muted;
      if (muted && !el.paused) {
        el.pause();
      }
    }
  } catch {
    // Ignore DOM errors
  }
}

export function setGlobalSoundEnabled(enabled: boolean): void {
  globalSoundEnabled = enabled;
  if (typeof window !== 'undefined') {
    try {
      window.localStorage.setItem(SOUND_STORAGE_KEY, String(enabled));
    } catch {
      // Ignore storage access errors
    }
    Howler.mute(!enabled);
  }
  if (!enabled) {
    cancelSpeechSynthesis();
  }
  muteAllAudioElements(!enabled);
}

export class AudioManager {
  private muted: boolean;
  private audioCtx: AudioContext | null = null;
  private howls: Partial<Record<SoundKey, Howl>> = {};
  private failedHowls: Set<SoundKey> = new Set();
  private pendingPlay: Set<SoundKey> = new Set();
  private activeStoppers: Map<SoundKey, Set<() => void>> = new Map();

  constructor(initialMuted: boolean = !globalSoundEnabled) {
    this.muted = initialMuted;
    if (typeof window !== 'undefined') {
      Howler.mute(initialMuted);
      this.preloadAll();
    }
  }

  get isMuted(): boolean {
    return this.muted || !globalSoundEnabled;
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    if (typeof window !== 'undefined') {
      Howler.mute(muted);
    }
    if (muted) {
      this.stopAll();
    } else {
      this.unlock();
    }
  }

  /**
   * Call from a user gesture (e.g., clicking Camera ON or Sound)
   * so browsers allow Web Audio and Howler playback.
   */
  unlock(): void {
    const howlerCtx = Howler.ctx;
    if (howlerCtx && howlerCtx.state === 'suspended') {
      void howlerCtx.resume().catch(() => {
        // Ignore autoplay resume errors when not invoked from a user gesture.
      });
    }

    const ctx = this.getAudioContext();
    if (ctx && ctx.state === 'suspended') {
      void ctx.resume().catch(() => {
        // Ignore autoplay resume errors when not invoked from a user gesture.
      });
    }
  }

  play(key: SoundKey): void {
    if (this.muted || !globalSoundEnabled) return;

    const config = SOUND_CONFIG[key];
    // Stop any prior active instance of the same sound before re-triggering.
    this.stop(key);

    if (config.src && !this.failedHowls.has(key)) {
      const howl = this.getOrCreateHowl(key, config);
      if (howl.state() === 'loading') {
        this.pendingPlay.add(key);
      }
      howl.play();
      return;
    }

    this.playSynth(key, config.volume);
  }

  stop(key: SoundKey): void {
    this.pendingPlay.delete(key);
    this.howls[key]?.stop();

    const stoppers = this.activeStoppers.get(key);
    if (stoppers) {
      for (const stop of Array.from(stoppers)) {
        stop();
      }
      this.activeStoppers.delete(key);
    }
  }

  stopAll(): void {
    this.pendingPlay.clear();

    for (const key of Object.keys(this.howls) as SoundKey[]) {
      this.howls[key]?.stop();
    }

    for (const stoppers of this.activeStoppers.values()) {
      for (const stop of Array.from(stoppers)) {
        stop();
      }
    }
    this.activeStoppers.clear();
  }

  dispose(): void {
    this.stopAll();

    for (const key of Object.keys(this.howls) as SoundKey[]) {
      this.howls[key]?.unload();
    }
    this.howls = {};

    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {
        // Ignore close errors.
      });
      this.audioCtx = null;
    }
  }

  private preloadAll(): void {
    for (const key of Object.keys(SOUND_CONFIG) as SoundKey[]) {
      const config = SOUND_CONFIG[key];
      if (config.src) {
        this.getOrCreateHowl(key, config);
      }
    }
  }

  private getOrCreateHowl(key: SoundKey, config: SoundConfig): Howl {
    const existing = this.howls[key];
    if (existing) return existing;

    const howl = new Howl({
      src: [config.src!],
      volume: config.volume,
      loop: config.loop,
      preload: true,
      onload: () => {
        this.pendingPlay.delete(key);
      },
      onloaderror: () => {
        this.failedHowls.add(key);
        delete this.howls[key];
        const shouldFallback = this.pendingPlay.delete(key);
        if (shouldFallback && !this.muted) {
          this.playSynth(key, config.volume);
        }
      },
      onplayerror: () => {
        this.pendingPlay.delete(key);
        howl.once('unlock', () => {
          if (!this.muted) {
            howl.play();
          }
        });
      },
    });
    this.howls[key] = howl;
    return howl;
  }

  private getAudioContext(): AudioContext | null {
    if (typeof window === 'undefined') return null;
    if (this.audioCtx) return this.audioCtx;

    const AudioCtxCtor =
      window.AudioContext ??
      (window as unknown as { webkitAudioContext?: typeof AudioContext })
        .webkitAudioContext;
    if (!AudioCtxCtor) return null;

    this.audioCtx = new AudioCtxCtor();
    return this.audioCtx;
  }

  private playSynth(key: SoundKey, volume: number): void {
    const ctx = this.getAudioContext();
    if (!ctx) return;

    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => {});
    }

    switch (key) {
      case 'zero-point':
        this.synthZeroPoint(ctx, volume);
        break;
      case 'operation-x':
        this.synthOperationX(ctx, volume);
        break;
      case 'x-burner-fire':
        this.synthXBurnerBlast(ctx, volume);
        break;
    }
  }

  /**
   * Warm resonant Dying Will energy hum + shimmering harmonic fifth.
   */
  private synthZeroPoint(ctx: AudioContext, volume: number): void {
    const now = ctx.currentTime;
    const duration = 1.85;

    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, now);
    master.gain.exponentialRampToValueAtTime(Math.max(0.01, volume * 0.42), now + 0.25);
    master.gain.setValueAtTime(Math.max(0.01, volume * 0.36), now + 1.15);
    master.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(380, now);
    filter.frequency.exponentialRampToValueAtTime(1150, now + 0.45);
    filter.frequency.exponentialRampToValueAtTime(420, now + duration);
    filter.Q.value = 3.2;

    const osc1 = ctx.createOscillator();
    osc1.type = 'sine';
    osc1.frequency.setValueAtTime(146.83, now); // D3
    osc1.frequency.exponentialRampToValueAtTime(164.81, now + 0.5); // E3

    const osc2 = ctx.createOscillator();
    osc2.type = 'triangle';
    osc2.frequency.setValueAtTime(220.5, now); // A3 (subtle shimmer)
    osc2.frequency.exponentialRampToValueAtTime(247.5, now + 0.5);

    const osc3 = ctx.createOscillator();
    osc3.type = 'sine';
    osc3.frequency.setValueAtTime(440, now);
    osc3.frequency.exponentialRampToValueAtTime(659.25, now + 0.65);

    const g3 = ctx.createGain();
    g3.gain.value = 0.2;

    osc1.connect(filter);
    osc2.connect(filter);
    osc3.connect(g3);
    g3.connect(filter);
    filter.connect(master);
    master.connect(ctx.destination);

    osc1.start(now);
    osc2.start(now);
    osc3.start(now);
    osc1.stop(now + duration + 0.05);
    osc2.stop(now + duration + 0.05);
    osc3.stop(now + duration + 0.05);

    this.registerStopper('zero-point', ctx, master, [osc1, osc2, osc3], duration);
  }

  /**
   * Rising sci-fi lock-on beep-beep + crisp calibration sweep for Operation X.
   */
  private synthOperationX(ctx: AudioContext, volume: number): void {
    const now = ctx.currentTime;
    const duration = 0.95;

    const master = ctx.createGain();
    master.gain.setValueAtTime(Math.max(0.01, volume * 0.35), now);
    master.gain.setValueAtTime(Math.max(0.01, volume * 0.35), now + duration - 0.12);
    master.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    master.connect(ctx.destination);

    // Twin high-tech lock-on beeps.
    const beepTimes = [
      { t: 0, freq: 880, len: 0.075 },
      { t: 0.11, freq: 1174.66, len: 0.09 },
      { t: 0.24, freq: 1567.98, len: 0.12 },
    ];
    const nodes: AudioScheduledSourceNode[] = [];

    for (const b of beepTimes) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(b.freq, now + b.t);
      gain.gain.setValueAtTime(0.0001, now + b.t);
      gain.gain.exponentialRampToValueAtTime(0.55, now + b.t + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + b.t + b.len);
      osc.connect(gain);
      gain.connect(master);
      osc.start(now + b.t);
      osc.stop(now + b.t + b.len + 0.02);
      nodes.push(osc);
    }

    // Smooth rising calibration hum.
    const sweep = ctx.createOscillator();
    const sweepGain = ctx.createGain();
    sweep.type = 'sine';
    sweep.frequency.setValueAtTime(190, now);
    sweep.frequency.exponentialRampToValueAtTime(520, now + duration);
    sweepGain.gain.setValueAtTime(0.0001, now);
    sweepGain.gain.exponentialRampToValueAtTime(0.32, now + 0.25);
    sweepGain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    sweep.connect(sweepGain);
    sweepGain.connect(master);
    sweep.start(now);
    sweep.stop(now + duration + 0.04);
    nodes.push(sweep);

    this.registerStopper('operation-x', ctx, master, nodes, duration);
  }

  /**
   * Deep booming sub-bass drop + filtered flame roar burst for X-Burner firing.
   */
  private synthXBurnerBlast(ctx: AudioContext, volume: number): void {
    const now = ctx.currentTime;
    const duration = 1.25;

    const master = ctx.createGain();
    master.gain.setValueAtTime(Math.max(0.01, volume * 0.72), now);
    master.gain.exponentialRampToValueAtTime(0.0001, now + duration);
    master.connect(ctx.destination);

    // Sub-bass impact drop.
    const sub = ctx.createOscillator();
    const subGain = ctx.createGain();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(165, now);
    sub.frequency.exponentialRampToValueAtTime(34, now + 0.55);
    subGain.gain.setValueAtTime(0.0001, now);
    subGain.gain.exponentialRampToValueAtTime(0.95, now + 0.018);
    subGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.78);
    sub.connect(subGain);
    subGain.connect(master);
    sub.start(now);
    sub.stop(now + 0.85);

    // Filtered white-noise flame roar.
    const sampleCount = Math.floor(ctx.sampleRate * duration);
    const buffer = ctx.createBuffer(1, sampleCount, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < sampleCount; i += 1) {
      data[i] = Math.random() * 2 - 1;
    }

    const noise = ctx.createBufferSource();
    noise.buffer = buffer;

    const noiseFilter = ctx.createBiquadFilter();
    noiseFilter.type = 'lowpass';
    noiseFilter.frequency.setValueAtTime(2800, now);
    noiseFilter.frequency.exponentialRampToValueAtTime(260, now + duration);
    noiseFilter.Q.value = 1.4;

    const noiseGain = ctx.createGain();
    noiseGain.gain.setValueAtTime(0.0001, now);
    noiseGain.gain.exponentialRampToValueAtTime(0.75, now + 0.025);
    noiseGain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    noise.connect(noiseFilter);
    noiseFilter.connect(noiseGain);
    noiseGain.connect(master);
    noise.start(now);
    noise.stop(now + duration + 0.04);

    this.registerStopper('x-burner-fire', ctx, master, [sub, noise], duration);
  }

  private registerStopper(
    key: SoundKey,
    ctx: AudioContext,
    masterGain: GainNode,
    nodes: AudioScheduledSourceNode[],
    duration: number
  ): void {
    let stopped = false;

    const remove = () => {
      const set = this.activeStoppers.get(key);
      if (!set) return;
      set.delete(stop);
      if (set.size === 0) {
        this.activeStoppers.delete(key);
      }
    };

    const stop = () => {
      if (stopped) return;
      stopped = true;
      remove();
      try {
        const t = ctx.currentTime;
        masterGain.gain.cancelScheduledValues(t);
        masterGain.gain.setTargetAtTime(0.0001, t, 0.025);
        for (const node of nodes) {
          try {
            node.stop(t + 0.09);
          } catch {
            // Node already stopped.
          }
        }
      } catch {
        // AudioContext already closed.
      }
    };

    let set = this.activeStoppers.get(key);
    if (!set) {
      set = new Set();
      this.activeStoppers.set(key, set);
    }
    set.add(stop);
    window.setTimeout(() => {
      stopped = true;
      remove();
    }, Math.ceil((duration + 0.12) * 1000));
  }
}
