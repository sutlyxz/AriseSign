import { BookOpen, Hand, Sparkles } from 'lucide-react';
import type { EffectMetadata } from '../types/effect';

interface EffectSelectorProps {
  effects: EffectMetadata[];
  activeEffectId: string | null;
}

export function EffectSelector({
  effects,
  activeEffectId,
}: EffectSelectorProps) {
  return (
    <aside
      className="effect-sidebar"
      aria-label="Auto-detect gesture library"
    >
      <section className="sidebar-card">
        <div className="sidebar-card-header">
          <div className="sidebar-heading-row">
            <BookOpen
              size={16}
              className="sidebar-heading-icon"
              aria-hidden="true"
            />
            <h2 className="sidebar-heading">Gesture Library</h2>
          </div>
          <span className="sidebar-mode-pill">
            <Sparkles size={11} aria-hidden="true" />
            <span>Auto-Detect</span>
          </span>
        </div>

        <p className="sidebar-helper-text">
          Perform any supported pose in front of the camera to activate its VFX
          automatically.
        </p>

        <ul className="effect-list" aria-label="Supported anime gestures">
          {effects.map((effect) => {
            const isActive = effect.id === activeEffectId;
            return (
              <li
                key={effect.id}
                className={`effect-card ${isActive ? 'is-active' : ''}`}
                aria-current={isActive ? 'true' : undefined}
              >
                <div className="effect-card-top">
                  <span className="effect-anime-label">{effect.anime}</span>
                  <div className="effect-card-indicators">
                    {isActive && (
                      <span className="effect-active-badge">ACTIVE</span>
                    )}
                    <span className="effect-swatch" aria-hidden="true" />
                  </div>
                </div>

                <h3 className="effect-card-name">{effect.name}</h3>

                <div className="effect-gesture-box">
                  <div className="effect-gesture-label">
                    <Hand size={13} aria-hidden="true" />
                    <span>Gesture</span>
                  </div>
                  <p className="effect-card-gesture effect-gesture-full">
                    {effect.gesture}
                  </p>
                  <p className="effect-card-gesture effect-gesture-short">
                    {effect.shortGesture ?? effect.gesture}
                  </p>
                </div>

                <p className="effect-card-description">{effect.description}</p>
              </li>
            );
          })}
        </ul>
      </section>
    </aside>
  );
}
