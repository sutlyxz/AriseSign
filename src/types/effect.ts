import type { NormalizedLandmark } from '@mediapipe/tasks-vision';
import type { AudioManager } from '../core/audioManager';
import type { ParticleSystem } from '../core/particleSystem';

export interface EffectMetadata {
  id: string;
  anime: string;
  name: string;
  gesture: string;
  shortGesture?: string;
  description: string;
  accentColor: string;
}

export interface VisionFrame {
  timestamp: number;
  deltaTime: number;
  width: number;
  height: number;
  landmarks: NormalizedLandmark[][];
}

export interface EffectContext {
  ctx: CanvasRenderingContext2D;
  particles: ParticleSystem;
  audio: AudioManager;
}

export interface AnimeEffect {
  id: string;
  priority?: number;
  detect: (frame: VisionFrame) => boolean;
  isActive?: () => boolean;
  render: (frame: VisionFrame, effectCtx: EffectContext) => void;
  reset?: () => void;
}
