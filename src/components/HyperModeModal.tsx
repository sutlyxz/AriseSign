import { type FormEvent, useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import './HyperModeModal.css';

const HYPER_MODE_PASSCODE = '1412';

interface HyperModeModalProps {
  isOpen: boolean;
  onSuccess: () => void;
  onClose: () => void;
}

export function HyperModeModal({
  isOpen,
  onSuccess,
  onClose,
}: HyperModeModalProps) {
  const [passcode, setPasscode] = useState('');
  const [hasError, setHasError] = useState(false);
  const [shakeKey, setShakeKey] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const errorTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (!isOpen) return;

    setPasscode('');
    setHasError(false);

    const frame = window.requestAnimationFrame(() => {
      inputRef.current?.focus();
    });

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onClose();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener('keydown', handleKeyDown);
      if (errorTimerRef.current !== null) {
        window.clearTimeout(errorTimerRef.current);
        errorTimerRef.current = null;
      }
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();

    if (passcode === HYPER_MODE_PASSCODE) {
      onSuccess();
      return;
    }

    setHasError(true);
    setShakeKey((prev) => prev + 1);
    setPasscode('');
    window.requestAnimationFrame(() => {
      inputRef.current?.focus();
    });

    if (errorTimerRef.current !== null) {
      window.clearTimeout(errorTimerRef.current);
    }
    errorTimerRef.current = window.setTimeout(() => {
      setHasError(false);
      errorTimerRef.current = null;
    }, 1800);
  };

  return (
    <div
      className="sl-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="sl-notification-title"
      onClick={(event) => {
        if (event.target === event.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        key={shakeKey}
        className={`sl-modal-window ${hasError ? 'is-error sl-modal-shake' : ''}`}
      >
        <span className="sl-corner sl-corner--tl" aria-hidden="true" />
        <span className="sl-corner sl-corner--tr" aria-hidden="true" />
        <span className="sl-corner sl-corner--bl" aria-hidden="true" />
        <span className="sl-corner sl-corner--br" aria-hidden="true" />
        <span className="sl-modal-bottom-bar" aria-hidden="true" />

        <button
          type="button"
          className="sl-modal-close"
          onClick={onClose}
          aria-label="Close notification"
        >
          <X size={16} strokeWidth={2.2} />
        </button>

        <div className="sl-modal-content">
          <div className="sl-modal-header">
            <span className="sl-modal-icon" aria-hidden="true">
              !
            </span>
            <h2 id="sl-notification-title" className="sl-modal-title">
              NOTIFICATION
            </h2>
          </div>

          <div className="sl-modal-body">
            <p className="sl-modal-heading">Hyper Mode Access</p>
            <p className="sl-modal-subtitle">
              Enter authorization code to proceed.
            </p>
          </div>

          <form className="sl-modal-form" onSubmit={handleSubmit} noValidate>
            <input
              ref={inputRef}
              type="password"
              inputMode="numeric"
              maxLength={4}
              autoComplete="off"
              aria-label="Authorization code"
              aria-invalid={hasError}
              value={passcode}
              onChange={(event) => {
                const digitsOnly = event.target.value.replace(/\D/g, '');
                setPasscode(digitsOnly);
                if (hasError) {
                  setHasError(false);
                  if (errorTimerRef.current !== null) {
                    window.clearTimeout(errorTimerRef.current);
                    errorTimerRef.current = null;
                  }
                }
              }}
              className={`sl-modal-input ${hasError ? 'is-error' : ''}`}
            />

            <p className="sl-modal-error" role="alert" aria-live="polite">
              {hasError ? 'ACCESS DENIED' : ''}
            </p>
          </form>

          <p className="sl-modal-hint">
            Press Enter to confirm &middot; Esc to cancel
          </p>
        </div>
      </div>
    </div>
  );
}
