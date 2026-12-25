import { Flame, Sparkles } from 'lucide-react';

interface HeaderProps {
  hyperMode: boolean;
  onToggleHyperMode: () => void;
}

export function Header({ hyperMode, onToggleHyperMode }: HeaderProps) {
  return (
    <header className="studio-header">
      <div className="studio-brand">
        <div className="studio-logo" aria-hidden="true">
          <Sparkles size={20} strokeWidth={2.2} />
        </div>
        <div className="studio-title-group">
          <h1 className="studio-title">
            Arise<span className="studio-title-accent">Sign</span>
          </h1>
          <p className="studio-subtitle">Modular Anime Gesture VFX Platform</p>
        </div>
      </div>

      <button
        type="button"
        aria-pressed={hyperMode}
        onClick={onToggleHyperMode}
        className={`status-badge hyper-mode-btn ${hyperMode ? 'is-live is-hyper' : 'is-standby'}`}
        title={
          hyperMode
            ? 'Hyper Mode ON: Anime VFX only (click to switch to TSL-51)'
            : 'Hyper Mode OFF: TSL-51 only (click to activate Anime VFX)'
        }
      >
        <Flame size={13} strokeWidth={2.3} aria-hidden="true" />
        <span>Hyper Mode</span>
      </button>
    </header>
  );
}
