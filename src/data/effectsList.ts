import type { EffectMetadata } from '../types/effect';

export const EFFECTS_LIST: EffectMetadata[] = [
  {
    id: 'zero-point-revised',
    anime: 'Reborn!',
    name: 'Zero Point Breakthrough: Revised',
    gesture: 'Hold 2 open palms close together in front of your chest',
    shortGesture: '2 open palms at chest',
    description:
      'Absorbs Dying Will Flame energy around the open palms with progressively intensifying golden rays and particles.',
    accentColor: '#ffb347',
  },
  {
    id: 'x-burner',
    anime: 'Reborn!',
    name: 'X-Burner',
    gesture:
      'Aim (Operation X): Front fist + back open palm. Fire (X-Burner): Open the front hand toward the camera.',
    shortGesture: 'Front fist + back palm -> open',
    description:
      'Emits Soft Flame behind for stabilization and fires a high-power Hard Flame beam forward.',
    accentColor: '#ff7722',
  },
];

export const DEFAULT_ACCENT_COLOR = EFFECTS_LIST[0].accentColor;
