import Human from '@vladmandic/human';
import type { Config } from '@vladmandic/human';
import { normalizeResult } from './normalize';
import { drawEmotionOverlay } from './overlay';
import type {
  DetectionInput,
  DetectionLoopOptions,
  EmotionDetectionOptions,
  EmotionDetectionResult,
  OverlayOptions,
} from './types';

export * from './types';
export { drawEmotionOverlay, normalizeResult };

export const DEFAULT_MODEL_BASE_PATH =
  'https://cdn.jsdelivr.net/npm/@vladmandic/human@3.3.6/models/';

export class EmotionDetector {
  readonly human: Human;
  private initialized = false;
  private stream: MediaStream | null = null;
  private readonly options: Required<Omit<EmotionDetectionOptions, 'humanConfig'>> & {
    humanConfig?: Partial<Config>;
  };

  constructor(options: EmotionDetectionOptions = {}) {
    this.options = {
      backend: options.backend ?? 'webgl',
      modelBasePath: options.modelBasePath ?? DEFAULT_MODEL_BASE_PATH,
      maxFaces: options.maxFaces ?? 1,
      minFaceConfidence: options.minFaceConfidence ?? 0.35,
      minEmotionConfidence: options.minEmotionConfidence ?? 0.1,
      warmup: options.warmup ?? false,
      debug: options.debug ?? false,
      cacheModels: options.cacheModels ?? true,
      flipHorizontal: options.flipHorizontal ?? false,
      humanConfig: options.humanConfig,
    };

    this.human = new Human(buildConfig(this.options));
  }

  async init(): Promise<void> {
    if (this.initialized) return;
    await this.human.load();
    if (this.options.warmup) {
      await this.human.warmup();
    }
    this.initialized = true;
  }

  async detect(input: DetectionInput): Promise<EmotionDetectionResult> {
    await this.init();
    const result = await this.human.detect(input);
    return normalizeResult(result);
  }

  async startCamera(
    video: HTMLVideoElement,
    constraints: MediaStreamConstraints = { video: { facingMode: 'user' }, audio: false },
  ): Promise<MediaStream> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('Camera API is not available in this browser.');
    }

    this.stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = this.stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
    return this.stream;
  }

  stopCamera(): void {
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
  }

  runVideoLoop(
    video: HTMLVideoElement,
    onResult: (result: EmotionDetectionResult) => void | Promise<void>,
    options: DetectionLoopOptions = {},
  ): () => void {
    const fps = options.fps ?? 12;
    const frameInterval = 1000 / Math.max(1, fps);
    let stopped = false;
    let pending = false;
    let lastFrame = 0;
    let timer = 0;

    const stop = () => {
      stopped = true;
      if (timer) window.clearTimeout(timer);
    };

    options.signal?.addEventListener('abort', stop, { once: true });

    const tick = async () => {
      if (stopped || options.signal?.aborted) return;
      const now = performance.now();

      if (!pending && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && now - lastFrame >= frameInterval) {
        pending = true;
        lastFrame = now;
        try {
          await onResult(await this.detect(video));
        } finally {
          pending = false;
        }
      }

      timer = window.setTimeout(tick, 0);
    };

    void tick();
    return stop;
  }

  drawOverlay(
    canvas: HTMLCanvasElement,
    result: EmotionDetectionResult,
    options?: OverlayOptions,
  ): void {
    drawEmotionOverlay(canvas, result, options);
  }
}

function buildConfig(
  options: Required<Omit<EmotionDetectionOptions, 'humanConfig'>> & {
    humanConfig?: Partial<Config>;
  },
): Partial<Config> {
  return {
    backend: options.backend,
    modelBasePath: options.modelBasePath,
    debug: options.debug,
    warmup: options.warmup ? 'face' : 'none',
    cacheModels: options.cacheModels,
    filter: {
      enabled: true,
      return: false,
      flip: options.flipHorizontal,
    },
    face: {
      enabled: true,
      detector: {
        maxDetected: options.maxFaces,
        minConfidence: options.minFaceConfidence,
      },
      emotion: {
        enabled: true,
        minConfidence: options.minEmotionConfidence,
      },
      mesh: { enabled: false },
      iris: { enabled: false },
      description: { enabled: false },
      antispoof: { enabled: false },
      liveness: { enabled: false },
    },
    body: { enabled: false },
    hand: { enabled: false },
    object: { enabled: false },
    gesture: { enabled: false },
    segmentation: { enabled: false },
    ...options.humanConfig,
  };
}
