# emotion-detection-js

Browser SDK for facial emotion detection. It wraps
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
