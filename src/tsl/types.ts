export type TslEngineStatus = 'idle' | 'loading' | 'ready' | 'error';

export interface TslLabelsFile {
  num_classes: number;
  classes: string[];
  index_to_class: Record<string, string>;
  class_to_index: Record<string, number>;
  class_to_display_th: Record<string, string>;
  class_to_base_word?: Record<string, string>;
  class_to_source_group?: Record<string, string>;
}

export interface TslInferenceConfig {
  primary_model_path: string;
  primary_source_experiment: string;
  labels_path: string;
  input_name: string;
  output_name: string;
  input_shape: [number, number, number];
  dtype: string;
  seq_len: number;
  in_dim: number;
  feature_dim?: number;
  num_classes?: number;
  rnn_type: string;
  use_face: boolean;
  use_face_xy?: boolean;
  face_indices?: number[];
  use_head_center?: boolean;
  face_delta_after_head_center?: boolean;
  use_z?: boolean;
  pose_z_rule?: string;
  hand_z_rule?: string;
  use_handshape?: boolean;
  handshape_scale_ref?: string;
  handshape_eps?: number;
  add_velocity: boolean;
  use_velocity?: boolean;
  no_ar?: boolean;
  unmirrored: boolean;
  aug_recipe?: string;
  ensemble_seeds?: number[];
  output_type?: string;
  feature_order: string[];
}

export interface TslPredictionItem {
  index: number;
  classId: string;
  displayTh: string;
  baseWord?: string;
  prob: number;
}

export interface TslInferenceResult {
  top3: TslPredictionItem[];
  top1: TslPredictionItem;
  pNull: number;
  margin: number;
  latencyMs: number;
}

export interface TslGuardrailSettings {
  windowMs: number;
  confThreshold: number;
  marginThreshold: number;
  maxNullProb: number;
  stabilityVotes: number;
  cooldownMs: number;
  minMotion: number;
  minHandPresentRatio: number;
  mergeVariants: boolean;
}

export const DEFAULT_GUARDRAIL_SETTINGS: TslGuardrailSettings = {
  windowMs: 2600,
  confThreshold: 0.70,
  marginThreshold: 0.25,
  maxNullProb: 0.20,
  stabilityVotes: 2,
  cooldownMs: 1200,
  minMotion: 0.015,
  minHandPresentRatio: 0.20,
  mergeVariants: true,
};

export interface TslFrameDebug {
  lShoulderX: number | null;
  rShoulderX: number | null;
  shoulderDist: number | null;
  lhPresent: number;
  rhPresent: number;
  handPresentRatio: number;
  facePresentRatio: number;
  poseZMed: number | null;
  poseZMin: number | null;
  poseZMax: number | null;
  handZMed: number | null;
  handZMin: number | null;
  handZMax: number | null;
  motionEnergy: number;
  bufferFrames: number;
  usedShoulderFallback: boolean;
  inputFps: number;
  winningWindowMs: number;
}

export interface TslCommittedToken {
  id: string;
  classId: string;
  displayTh: string;
  prob: number;
  timestampMs: number;
}
