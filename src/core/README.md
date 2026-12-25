# Core Engine Modules

Runtime modules powering Anime VFX Studio:

- **`useVisionEngine.ts`** *(Phase 2–4)*: Manages the webcam `MediaStream`, MediaPipe `HandLandmarker` (with GPU-to-CPU fallback), `requestAnimationFrame` loop, canvas resolution sync, active effect dispatch from `src/effects/registry.ts`, `ParticleSystem` & `AudioManager` lifecycles, and optional debug landmark rendering via `DrawingUtils`.
- **`particleSystem.ts`** *(Phase 3+)*: Lightweight 2D particle manager supporting `'dot'`, `'spark'`, and `'flame'` shapes, capped at 500 active particles with additive (`lighter`) blending for glowing anime energy at 60fps.
- **`audioManager.ts`** *(Phase 4)*: Plays effect SFX by key (`'zero-point'`, `'operation-x'`, `'x-burner-fire'`) with cooldown protection, mute toggle sync, and `stopAll()` cleanup. Uses a built-in Web Audio API synthesizer fallback out of the box and supports dropping custom `.mp3` files into `public/sounds/` via `SOUND_CONFIG` (backed by `howler`).
