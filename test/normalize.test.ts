import assert from 'node:assert/strict';
import test from 'node:test';
import type { FaceResult, Result } from '@vladmandic/human';
import { normalizeFace, normalizeResult, sortEmotions, toBox } from '../src/normalize';

test('toBox maps Human box arrays to named fields', () => {
  assert.deepEqual(toBox([10, 20, 30, 40]), {
    x: 10,
    y: 20,
    width: 30,
    height: 40,
  });
});

test('sortEmotions sorts descending and clamps invalid scores', () => {
  assert.deepEqual(
    sortEmotions([
      { emotion: 'sad', score: 0.2 },
      { emotion: 'happy', score: 1.5 },
      { emotion: 'neutral', score: Number.NaN },
    ]),
    [
      { emotion: 'happy', score: 1 },
      { emotion: 'sad', score: 0.2 },
      { emotion: 'neutral', score: 0 },
    ],
  );
});

test('normalizeFace exposes the top emotion', () => {
  const face = makeFace({
    emotion: [
      { emotion: 'angry', score: 0.1 },
      { emotion: 'surprise', score: 0.9 },
    ],
  });

  assert.equal(normalizeFace(face).topEmotion?.emotion, 'surprise');
});

test('normalizeResult keeps raw result attached', () => {
  const raw = makeResult([makeFace({ id: 7 })]);
  const normalized = normalizeResult(raw);

  assert.equal(normalized.faces[0]?.id, 7);
  assert.equal(normalized.raw, raw);
});

function makeFace(overrides: Partial<FaceResult> = {}): FaceResult {
  return {
    id: 1,
    score: 0.8,
    boxScore: 0.8,
    faceScore: 0.8,
    box: [1, 2, 3, 4],
    boxRaw: [0.1, 0.2, 0.3, 0.4],
    size: [3, 4],
    mesh: [],
    meshRaw: [],
    annotations: {},
    ...overrides,
  } as FaceResult;
}

function makeResult(face: FaceResult[]): Result {
  return {
    face,
    body: [],
    hand: [],
    gesture: [],
    object: [],
    performance: {},
    timestamp: 123,
    persons: [],
    error: null,
    width: 640,
    height: 480,
  } as Result;
}
