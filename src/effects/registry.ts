import type { AnimeEffect } from '../types/effect';
import { xBurner } from './reborn/xBurner';
import { zeroPointRevised } from './reborn/zeroPointRevised';

export const EFFECT_REGISTRY: Record<string, AnimeEffect> = {
  [zeroPointRevised.id]: zeroPointRevised,
  [xBurner.id]: xBurner,
};

const EFFECTS_BY_PRIORITY: AnimeEffect[] = Object.values(EFFECT_REGISTRY).sort(
  (a, b) => (b.priority ?? 0) - (a.priority ?? 0)
);

export function getEffectById(id: string): AnimeEffect | undefined {
  return EFFECT_REGISTRY[id];
}

export function getEffectsByPriority(): AnimeEffect[] {
  return EFFECTS_BY_PRIORITY;
}
