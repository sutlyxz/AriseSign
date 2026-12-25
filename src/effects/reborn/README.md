# Katekyo Hitman Reborn! Effects

Real-time *Reborn!* VFX modules implementing `AnimeEffect` (`src/types/effect.ts`) and registered in `src/effects/registry.ts`:

- **`zeroPointRevised.ts`**: *Zero Point Breakthrough: Revised* — detects 2 open hands held close together in front of the chest (vertical/diagonal alignment), draws an intense golden-white core with radiant starburst rays at the midpoint, subtle palm seals, and swirling/bursting Dying Will Flame particles.
- **`xBurner.ts`**: *X-Burner* — manual 2-phase state machine (no auto-fire timer). **Phase 1: Operation X** (back open palm + front fist) displays Tsuna's centered contact-lens HUD with curved segmented Soft/Hard Flame gauges, crosshair grid, central reticle with diagonal needle, and rising FV power readout (`120,000` → `200,000 FV`). **Phase 2: X-Burner!!** triggers when opening the front hand toward the camera, unleashing the impact flash, anime speed lines, jagged radial blast, shockwave rings, sparks, and recoil.
