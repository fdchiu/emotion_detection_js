import type {
  DetectedFace,
  EmotionDetectionResult,
  EmotionScore,
  FaceBox,
} from './types';
import type { FaceResult, Result } from '@vladmandic/human';

const emptyBox: FaceBox = { x: 0, y: 0, width: 0, height: 0 };

export function toBox(box?: number[]): FaceBox {
  if (!box || box.length < 4) return { ...emptyBox };
  return {
    x: box[0] ?? 0,
    y: box[1] ?? 0,
    width: box[2] ?? 0,
    height: box[3] ?? 0,
  };
}

export function sortEmotions(emotions: FaceResult['emotion'] = []): EmotionScore[] {
  return [...emotions]
    .map((entry) => ({
      emotion: entry.emotion,
      score: clampScore(entry.score),
    }))
    .sort((left, right) => right.score - left.score);
}

export function normalizeFace(face: FaceResult): DetectedFace {
  const emotions = sortEmotions(face.emotion);
  return {
    id: face.id,
    score: clampScore(face.score),
    box: toBox(face.box),
    boxRaw: toBox(face.boxRaw),
    emotions,
    topEmotion: emotions[0] ?? null,
    raw: face,
  };
}

export function normalizeResult(result: Result): EmotionDetectionResult {
  return {
    faces: result.face.map(normalizeFace),
    width: result.width,
    height: result.height,
    timestamp: result.timestamp,
    performance: result.performance,
    raw: result,
  };
}

function clampScore(score: number): number {
  if (Number.isNaN(score)) return 0;
  return Math.max(0, Math.min(1, score));
}
