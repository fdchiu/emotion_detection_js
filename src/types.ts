import type { Config, Emotion, FaceResult, Input, Result } from '@vladmandic/human';

export type { Emotion };

export type EmotionBackend = 'webgl' | 'wasm' | 'webgpu' | 'cpu';

export type DetectionInput = Extract<
  Input,
  HTMLImageElement | HTMLVideoElement | HTMLCanvasElement | ImageData | ImageBitmap | OffscreenCanvas
>;

export interface EmotionDetectionOptions {
  backend?: EmotionBackend;
  modelBasePath?: string;
  maxFaces?: number;
  minFaceConfidence?: number;
  minEmotionConfidence?: number;
  warmup?: boolean;
  debug?: boolean;
  cacheModels?: boolean;
  flipHorizontal?: boolean;
  humanConfig?: Partial<Config>;
}

export interface EmotionScore {
  emotion: Emotion;
  score: number;
}

export interface FaceBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DetectedFace {
  id: number;
  score: number;
  box: FaceBox;
  boxRaw: FaceBox;
  emotions: EmotionScore[];
  topEmotion: EmotionScore | null;
  raw: FaceResult;
}

export interface EmotionDetectionResult {
  faces: DetectedFace[];
  width: number;
  height: number;
  timestamp: number;
  performance: Record<string, number>;
  raw: Result;
}

export interface DetectionLoopOptions {
  fps?: number;
  signal?: AbortSignal;
}

export interface OverlayOptions {
  lineColor?: string;
  textColor?: string;
  textBackground?: string;
  font?: string;
  showScores?: boolean;
}
