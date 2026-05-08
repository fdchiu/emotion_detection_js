import type { EmotionDetectionResult, OverlayOptions } from './types';

const defaultOverlayOptions: Required<OverlayOptions> = {
  lineColor: '#20d6a3',
  textColor: '#07130f',
  textBackground: '#20d6a3',
  font: '600 14px "Avenir Next", "Segoe UI", sans-serif',
  showScores: true,
};

export function drawEmotionOverlay(
  canvas: HTMLCanvasElement,
  result: EmotionDetectionResult,
  options: OverlayOptions = {},
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const merged = { ...defaultOverlayOptions, ...options };
  const scaleX = canvas.width / Math.max(result.width, 1);
  const scaleY = canvas.height / Math.max(result.height, 1);

  ctx.save();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 3;
  ctx.font = merged.font;
  ctx.textBaseline = 'top';

  for (const face of result.faces) {
    const x = face.box.x * scaleX;
    const y = face.box.y * scaleY;
    const width = face.box.width * scaleX;
    const height = face.box.height * scaleY;
    const label = formatLabel(face.topEmotion, merged.showScores);

    ctx.strokeStyle = merged.lineColor;
    ctx.strokeRect(x, y, width, height);

    if (label) {
      const paddingX = 8;
      const paddingY = 5;
      const metrics = ctx.measureText(label);
      const labelWidth = metrics.width + paddingX * 2;
      const labelHeight = 24;
      const labelY = Math.max(0, y - labelHeight - 4);

      ctx.fillStyle = merged.textBackground;
      ctx.fillRect(x, labelY, labelWidth, labelHeight);
      ctx.fillStyle = merged.textColor;
      ctx.fillText(label, x + paddingX, labelY + paddingY);
    }
  }

  ctx.restore();
}

function formatLabel(
  emotion: EmotionDetectionResult['faces'][number]['topEmotion'],
  showScore: boolean,
): string {
  if (!emotion) return '';
  if (!showScore) return emotion.emotion;
  return `${emotion.emotion} ${Math.round(emotion.score * 100)}%`;
}
