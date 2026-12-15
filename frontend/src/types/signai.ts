export interface HandLandmark {
  x: number;
  y: number;
  z: number;
}

export interface PredictionCandidate {
  gloss: string;
  class_index: number;
  confidence: number;
}

export interface LivePredictionPayload {
  gloss: string;
  raw_gloss: string;
  smoothed_gloss?: string;
  smoothing_votes?: number;
  smoothing_window?: number;
  confidence: number;
  accepted: boolean;
  threshold: number;
  latency_ms: number;
  top_candidates: PredictionCandidate[];
}

export interface HistoryItem {
  id: string;
  gloss: string;
  confidence: number;
  hands_detected: number;
  timestamp: string;
}

export interface LiveStreamMessage {
  type: "ready" | "prediction" | "config_ack" | "reset_ack" | "history_cleared" | "error";
  message?: string;
  device?: string;
  sequence_length?: number;
  status?: "no_hands" | "collecting_frames" | "recognized" | "uncertain";
  status_message?: string;
  hands_detected?: number;
  handedness?: string[];
  hands?: HandLandmark[][];
  buffer_count?: number;
  buffer_target?: number;
  window_duration?: number;
  window_seconds?: number;
  buffer_progress?: number;
  confidence_threshold?: number;
  smoothing_window?: number;
  prediction?: LivePredictionPayload | null;
  committed_event?: HistoryItem | null;
  history?: HistoryItem[];
  processing_ms?: number;
  frame_jpeg_b64?: string;
}

export interface HealthResponse {
  status: "ready" | "degraded";
  model_ready: boolean;
  error: string | null;
  device: string | null;
  num_classes: number;
  sequence_length: number;
  input_features: number;
  artifacts: Record<string, { path: string; exists: boolean }>;
}

export interface VocabularyClass {
  output_index: number;
  original_wlasl_index: number;
  gloss: string;
}

export interface ModelInfoResponse {
  model_ready: boolean;
  error: string | null;
  defaults: {
    confidence_threshold: number;
    smoothing_window: number;
    sequence_length: number;
    input_features: number;
  };
  model_architecture: {
    name: string;
    framework: string;
    torch_version: string;
    device: string;
    parameter_count: number | null;
    checkpoint_file: string;
    checkpoint_epoch: number | null;
    checkpoint_val_macro_f1: number | null;
    sequence_length: number;
    features_per_frame: number;
    input_shape: number[];
    num_classes: number;
    layers: Array<{ stage: string; shape?: string; spec?: string }>;
  };
  preprocessing: {
    hand_landmarker_model: string;
    num_hands: number;
    landmarks_per_hand: number;
    coordinates_per_landmark: number;
    presence_indicators: number;
    feature_formula: string;
    spatial_sorting: string;
    coordinate_normalization: string;
    standardization: string;
    missing_hand_handling: string;
    hands_mean: number[] | null;
    hands_std: number[] | null;
    config?: {
      num_videos?: number;
      [key: string]: unknown;
    } | null;
  };
  dataset: {
    name: string;
    subset: string;
    dataset_config: Record<string, unknown> | null;
    quality_report: {
      dataset: string;
      classes: number;
      annotations: number;
      available_videos: number;
      missing_videos: number;
      split_distribution: Record<string, number>;
    } | null;
    training_config_summary: Record<string, unknown> | null;
    top50_split: Record<string, number> | null;
  };
  evaluation: {
    checkpoint_val_macro_f1: number | null;
    best_epoch_metrics: {
      epoch: number;
      train_loss: number;
      train_accuracy: number;
      val_loss: number;
      val_accuracy: number;
      val_macro_f1: number;
    } | null;
    test_metrics: {
      best_epoch?: number;
      test_accuracy?: number;
      macro_precision?: number;
      macro_recall?: number;
      macro_f1?: number;
      weighted_f1?: number;
    } | null;
    training_history: Array<{
      epoch: number;
      train_loss: number;
      train_accuracy: number;
      val_loss: number;
      val_accuracy: number;
      val_macro_f1: number;
    }>;
    source_notebook: string | null;
  };
  vocabulary: string[];
}

export interface VideoPredictionResponse {
  status: "completed" | "no_hands_detected";
  message: string;
  filename: string;
  file_size_bytes: number;
  processing_time_ms?: number;
  video_metadata: {
    total_frames: number;
    reported_frames: number;
    fps: number | null;
    duration_seconds: number | null;
    resolution: string | null;
    sampled_frames: number;
    frames_with_hands: number;
    hand_slot_coverage?: number;
    insufficient_frames: boolean;
  };
  prediction: LivePredictionPayload | null;
  timeline_segments: Array<{
    start_frame: number;
    end_frame: number;
    start_seconds: number | null;
    end_seconds: number | null;
    frames_with_hands: number;
    gloss: string;
    raw_gloss: string;
    confidence: number;
    accepted: boolean;
  }>;
  sampled_frames: Array<{
    sequence_index: number;
    frame_index: number;
    hands_detected: number;
    handedness: string[];
    landmarks: HandLandmark[][];
  }>;
}

export interface AnalyticsResponse {
  runtime_analytics: {
    total_predictions: number;
    average_confidence: number | null;
    average_latency_ms: number | null;
    unique_signs_recognized: number;
    by_source: Record<string, number>;
    top_signs: Array<{ gloss: string; count: number; avg_confidence: number }>;
    confidence_distribution: Array<{ range: string; count: number }>;
    activity_over_time: Array<{
      timestamp: string;
      label: string;
      predictions: number;
      avg_confidence: number;
    }>;
    recent_predictions: Array<{
      id: string;
      timestamp: string;
      gloss: string;
      confidence: number;
      source: string;
      hands_detected: number;
      latency_ms: number | null;
    }>;
  };
  model_evaluation: ModelInfoResponse["evaluation"];
  model_architecture: ModelInfoResponse["model_architecture"];
  dataset: ModelInfoResponse["dataset"];
}
