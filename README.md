# emotion-detection-public_js

This browser SDK for facial emotion detection is built as a comparison to AIHumanity's javascript emotion detection SDK. It wraps
[`@vladmandic/human`](https://github.com/vladmandic/human) with a small API for camera input,
emotion result normalization, and canvas overlays. 

## Install

```bash
npm install
```

## Build and test

```bash
npm run typecheck
npm test
npm run build
npm run audit
```

## Accuracy evaluation

```bash
npm run accuracy
```

The evaluator runs the bundled `@vladmandic/human` emotion graph against local datasets:

- `/Volumes/msd512/project/oss/fer2013`
- `/Volumes/msd512/project/oss/ckplus`
- `/Volumes/msd512/project/oss/jaffe`
- `/Volumes/msd512/project/oss/hf`

For quick checks:

```bash
npm run accuracy -- --max-per-dataset 200
```

By default, FER2013 training rows and HuggingFace train splits are skipped. Pass
`--include-train` to include them. The evaluator uses pure TensorFlow.js, so full local runs can be
slow.

### Current accuracy snapshot

The latest local smoke run used:

```bash
npm run accuracy -- --max-per-dataset 100 --batch-size 64
```

Results:

| Dataset | Accuracy | Correct / Total |
| --- | ---: | ---: |
| FER2013 PublicTest | 67.00% | 67 / 100 |
| FER2013 PrivateTest | 64.00% | 64 / 100 |
| CK+ | 24.00% | 24 / 100 |
| JAFFE | 27.00% | 27 / 100 |
| HuggingFace AffectNet short val | 53.00% | 53 / 100 |
| Overall | 47.00% | 235 / 500 |

This evaluates the bundled emotion classifier directly against labeled expression datasets. It does
not measure browser camera quality, face detection failures, lighting, pose, or end-to-end UX.

## Browser usage

```ts
import { EmotionDetector } from 'emotion-detection-js';

const video = document.querySelector('video')!;
const overlay = document.querySelector('canvas')!;

const detector = new EmotionDetector({
  backend: 'webgl',
  maxFaces: 2,
  flipHorizontal: true,
});

await detector.startCamera(video);
await detector.init();

const stop = detector.runVideoLoop(video, (result) => {
  detector.drawOverlay(overlay, result);
  console.log(result.faces[0]?.topEmotion);
});
```

## Demo

```bash
npm run demo
```

Open `http://localhost:5173/example/`. The demo runs in the browser, asks for camera access,
draws face boxes, and includes a copyable debug log panel.

## Model files

By default, models load from:

```text
https://cdn.jsdelivr.net/npm/@vladmandic/human@3.3.6/models/
```

For production, self-host those model files and pass:

```ts
new EmotionDetector({ modelBasePath: '/models/' });
```

## API

- `new EmotionDetector(options)` creates a detector.
- `init()` loads the face detector and emotion model.
- `detect(input)` accepts an image, video, canvas, image data, bitmap, or offscreen canvas.
- `startCamera(video, constraints?)` attaches a camera stream to a video element.
- `stopCamera()` stops the active stream.
- `runVideoLoop(video, callback, { fps, signal })` runs detection on a video element.
- `drawOverlay(canvas, result, options?)` draws face boxes and the top emotion.

## Notes

All inference runs locally in the browser. Camera frames are not uploaded by this SDK unless the
host application sends them elsewhere.
