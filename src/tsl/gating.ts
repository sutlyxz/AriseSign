import type {
  TslGuardrailSettings,
  TslInferenceResult,
  TslPredictionItem,
} from './types';

export interface GateDecision {
  committed: TslPredictionItem | null;
  reason: string;
  streakCount: number;
  streakClassId: string | null;
  inCooldown: boolean;
}

export class TslPredictionGate {
  private streakClassId: string | null = null;
  private streakCount = 0;
  private lastCommitMs = -Infinity;

  reset(): void {
    this.streakClassId = null;
    this.streakCount = 0;
    this.lastCommitMs = -Infinity;
  }

  evaluate(
    nowMs: number,
    result: TslInferenceResult,
    handPresentRatio: number,
    motionEnergy: number,
    settings: TslGuardrailSettings
  ): GateDecision {
    if (nowMs - this.lastCommitMs < settings.cooldownMs) {
      this.streakClassId = null;
      this.streakCount = 0;
      return {
        committed: null,
        reason: 'cooldown',
        streakCount: 0,
        streakClassId: null,
        inCooldown: true,
      };
    }

    if (handPresentRatio < settings.minHandPresentRatio) {
      this.streakClassId = null;
      this.streakCount = 0;
      return {
        committed: null,
        reason: 'low_hand_presence',
        streakCount: 0,
        streakClassId: null,
        inCooldown: false,
      };
    }

    if (motionEnergy < settings.minMotion) {
      this.streakClassId = null;
      this.streakCount = 0;
      return {
        committed: null,
        reason: 'low_motion',
        streakCount: 0,
        streakClassId: null,
        inCooldown: false,
      };
    }

    if (result.top1.classId === 'null_act') {
      this.streakClassId = null;
      this.streakCount = 0;
      return {
        committed: null,
        reason: 'null_act',
        streakCount: 0,
        streakClassId: null,
        inCooldown: false,
      };
    }

    if (result.pNull > settings.maxNullProb) {
      this.streakClassId = null;
      this.streakCount = 0;
      return {
        committed: null,
        reason: 'high_null_prob',
        streakCount: 0,
        streakClassId: null,
        inCooldown: false,
      };
    }

    if (result.top1.prob < settings.confThreshold) {
      this.streakClassId = null;
      this.streakCount = 0;
      return {
        committed: null,
        reason: 'low_confidence',
        streakCount: 0,
        streakClassId: null,
        inCooldown: false,
      };
    }

    if (result.margin < settings.marginThreshold) {
      this.streakClassId = null;
      this.streakCount = 0;
      return {
        committed: null,
        reason: 'low_margin',
        streakCount: 0,
        streakClassId: null,
        inCooldown: false,
      };
    }

    // Passed all single-tick gates -> accumulate temporal stability vote
    const voteKey = settings.mergeVariants
      ? (result.top1.baseWord ?? result.top1.displayTh)
      : result.top1.classId;
    if (this.streakClassId === voteKey) {
      this.streakCount += 1;
    } else {
      this.streakClassId = voteKey;
      this.streakCount = 1;
    }

    if (this.streakCount >= settings.stabilityVotes) {
      this.lastCommitMs = nowMs;
      const committed = result.top1;
      const finalCount = this.streakCount;
      this.streakClassId = null;
      this.streakCount = 0;
      return {
        committed,
        reason: 'committed',
        streakCount: finalCount,
        streakClassId: voteKey,
        inCooldown: false,
      };
    }

    return {
      committed: null,
      reason: `voting_${this.streakCount}/${settings.stabilityVotes}`,
      streakCount: this.streakCount,
      streakClassId: this.streakClassId,
      inCooldown: false,
    };
  }
}
