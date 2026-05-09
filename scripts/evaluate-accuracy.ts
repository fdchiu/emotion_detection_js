import { execFileSync } from 'node:child_process';
import { createReadStream, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import * as tf from '@tensorflow/tfjs';
import { tableFromIPC } from 'apache-arrow';
import jpeg from 'jpeg-js';
import { PNG } from 'pngjs';

type Emotion = 'angry' | 'disgust' | 'fear' | 'happy' | 'sad' | 'surprise' | 'neutral';

interface Sample {
  dataset: string;
  id: string;
  expected: Emotion;
  pixels: Float32Array;
  width: number;
  height: number;
}

interface Options {
  batchSize: number;
  includeTrain: boolean;
  maxPerDataset: number;
  output?: string;
  roots: {
    ckplus: string;
    fer2013: string;
    hf: string;
    jaffe: string;
  };
}

interface DatasetStats {
  total: number;
  correct: number;
  byLabel: Record<string, { total: number; correct: number }>;
  confusion: Record<string, Record<string, number>>;
}

const labels: Emotion[] = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'];
const ferLabels: Record<string, Emotion> = { '0': 'angry', '1': 'disgust', '2': 'fear', '3': 'happy', '4': 'sad', '5': 'surprise', '6': 'neutral' };
const ckLabels: Record<string, Emotion | null> = { anger: 'angry', contempt: null, disgust: 'disgust', fear: 'fear', happy: 'happy', sadness: 'sad', surprise: 'surprise' };
const jaffeLabels: Record<string, Emotion> = { AN: 'angry', DI: 'disgust', FE: 'fear', HA: 'happy', NE: 'neutral', SA: 'sad', SU: 'surprise' };
const hfAffectNetLabels: Record<number, Emotion | null> = {
  0: 'angry',
  1: 'surprise',
  2: null,
  3: 'happy',
  4: 'neutral',
  5: 'fear',
  6: 'sad',
  7: 'disgust',
};

const options = parseArgs(process.argv.slice(2));
const skippedReasons = new Map<string, number>();

const model = await loadEmotionModel(path.resolve('node_modules/@vladmandic/human/models'));
const datasets = [
  samplesFromFer2013(options.roots.fer2013, options),
  samplesFromCkplus(options.roots.ckplus, options),
  samplesFromJaffe(options.roots.jaffe, options),
  samplesFromHf(options.roots.hf, options),
];

const stats = new Map<string, DatasetStats>();
for (const dataset of datasets) {
  await evaluate(dataset, model, stats, options);
}

const report = buildReport(stats);
console.log(formatReport(report));
if (options.output) {
  writeFileSync(options.output, `${JSON.stringify(report, null, 2)}\n`);
}

model.dispose();

async function loadEmotionModel(modelDir: string): Promise<tf.GraphModel> {
  await tf.setBackend('cpu');
  await tf.ready();

  const modelJson = JSON.parse(readFileSync(path.join(modelDir, 'emotion.json'), 'utf8'));
  const weightSpecs = modelJson.weightsManifest.flatMap((group: { weights: unknown[] }) => group.weights);
  const weightBuffers = modelJson.weightsManifest.flatMap((group: { paths: string[] }) =>
    group.paths.map((file) => readFileSync(path.join(modelDir, file))),
  );
  const weightData = concatArrayBuffers(weightBuffers);

  return tf.loadGraphModel({
    load: async () => ({
      modelTopology: modelJson.modelTopology,
      weightSpecs,
      weightData,
    }),
  });
}

async function evaluate(
  samples: AsyncGenerator<Sample>,
  graphModel: tf.GraphModel,
  stats: Map<string, DatasetStats>,
  opts: Options,
) {
  let batch: Sample[] = [];
  const flush = async () => {
    if (batch.length === 0) return;
    const predictions = await predictBatch(graphModel, batch);
    for (let i = 0; i < batch.length; i++) {
      addResult(stats, batch[i], predictions[i]);
    }
    batch = [];
  };

  for await (const sample of samples) {
    if (batch.length > 0 && (batch[0].width !== sample.width || batch[0].height !== sample.height)) {
      await flush();
    }
    batch.push(sample);
    if (batch.length >= opts.batchSize) await flush();
  }
  await flush();
}

async function predictBatch(graphModel: tf.GraphModel, batch: Sample[]): Promise<Emotion[]> {
  const { width, height } = batch[0];
  const size = width * height;
  const data = new Float32Array(batch.length * size);
  for (let i = 0; i < batch.length; i++) {
    for (let j = 0; j < size; j++) data[i * size + j] = batch[i].pixels[j] / 255;
  }

  const output = tf.tidy(() => {
    const input = tf.tensor4d(data, [batch.length, height, width, 1]);
    const resized = width === 64 && height === 64 ? input : tf.image.resizeBilinear(input, [64, 64], false);
    const normalized = resized.sub(0.5).mul(2);
    return graphModel.execute(normalized) as tf.Tensor;
  });

  const rows = (await output.array()) as number[][];
  output.dispose();
  return rows.map((scores) => labels[argmax(scores)]);
}

async function* samplesFromFer2013(root: string, opts: Options): AsyncGenerator<Sample> {
  const csv = path.join(root, 'fer2013.csv');
  if (!existsSync(csv)) {
    skip('fer2013 missing');
    return;
  }

  const rl = readline.createInterface({ input: createReadStream(csv), crlfDelay: Infinity });
  let isHeader = true;
  let index = 0;
  const emitted = new Map<string, number>();
  for await (const line of rl) {
    if (isHeader) {
      isHeader = false;
      continue;
    }
    const firstComma = line.indexOf(',');
    const lastComma = line.lastIndexOf(',');
    if (firstComma < 0 || lastComma <= firstComma) {
      skip('fer2013 malformed row');
      continue;
    }

    const expected = ferLabels[line.slice(0, firstComma)];
    if (!expected) {
      skip('fer2013 unsupported label');
      continue;
    }
    const usage = line.slice(lastComma + 1);
    if (!opts.includeTrain && usage === 'Training') continue;
    const dataset = `fer2013-${usage}`;
    if (!canEmit(emitted, dataset, opts.maxPerDataset)) continue;
    const pixels = line
      .slice(firstComma + 1, lastComma)
      .split(' ')
      .map(Number);
    if (pixels.length !== 48 * 48) {
      skip('fer2013 bad pixel count');
      continue;
    }
    yield {
      dataset,
      id: `row-${index++}`,
      expected,
      pixels: Float32Array.from(pixels),
      width: 48,
      height: 48,
    };
  }
}

async function* samplesFromCkplus(root: string, opts: Options): AsyncGenerator<Sample> {
  const base = path.join(root, 'extracted/Dataset CK+48');
  if (!existsSync(base)) {
    skip('ckplus missing');
    return;
  }

  const emitted = new Map<string, number>();
  for (const dir of await readdir(base, { withFileTypes: true })) {
    if (!dir.isDirectory() || dir.name.startsWith('._')) continue;
    const expected = ckLabels[dir.name];
    if (!expected) {
      skip(`ckplus unsupported ${dir.name}`);
      continue;
    }
    const files = await readdir(path.join(base, dir.name));
    for (const file of files) {
      if (!file.endsWith('.png') || file.startsWith('._')) continue;
      if (!canEmit(emitted, 'ckplus', opts.maxPerDataset)) return;
      const image = decodePng(readFileSync(path.join(base, dir.name, file)));
      yield {
        dataset: 'ckplus',
        id: file,
        expected,
        ...image,
      };
    }
  }
}

async function* samplesFromJaffe(root: string, opts: Options): AsyncGenerator<Sample> {
  const base = path.join(root, 'extracted/jaffe');
  if (!existsSync(base)) {
    skip('jaffe missing');
    return;
  }

  const emitted = new Map<string, number>();
  for (const file of await readdir(base)) {
    if (!file.endsWith('.tiff') || file.startsWith('._')) continue;
    const match = /^[^.]+\.([A-Z]{2})\d+\./.exec(file);
    const expected = match ? jaffeLabels[match[1]] : undefined;
    if (!expected) {
      skip('jaffe unsupported label');
      continue;
    }
    if (!canEmit(emitted, 'jaffe', opts.maxPerDataset)) return;
    const image = decodeWithSips(path.join(base, file));
    yield {
      dataset: 'jaffe',
      id: file,
      expected,
      ...image,
    };
  }
}

async function* samplesFromHf(root: string, opts: Options): AsyncGenerator<Sample> {
  const base = path.join(
    root,
    'datasets/Mauregato___affectnet_short/default/0.0.0/3b3e5e999f9e921d765f1375b617902df07c8edb',
  );
  if (!existsSync(base)) {
    skip('hf affectnet_short missing');
    return;
  }

  for (const split of opts.includeTrain ? ['val', 'train'] : ['val']) {
    const file = path.join(base, `affectnet_short-${split}.arrow`);
    if (!existsSync(file)) continue;
    const table = tableFromIPC(readFileSync(file));
    const dataset = `hf-affectnet_short-${split}`;
    const emitted = new Map<string, number>();
    for (let i = 0; i < table.numRows; i++) {
      const row = table.get(i) as { image?: { bytes?: Uint8Array }; label?: bigint | number };
      const label = Number(row.label);
      const expected = hfAffectNetLabels[label];
      if (!expected) {
        skip(`hf unsupported label ${label}`);
        continue;
      }
      const bytes = row.image?.bytes;
      if (!bytes) {
        skip('hf missing image bytes');
        continue;
      }
      if (!canEmit(emitted, dataset, opts.maxPerDataset)) break;
      const image = decodeImageBuffer(Buffer.from(bytes));
      yield {
        dataset,
        id: `${split}-${i}`,
        expected,
        ...image,
      };
    }
  }
}

function decodeImageBuffer(buffer: Buffer): { pixels: Float32Array; width: number; height: number } {
  if (buffer[0] === 0x89 && buffer[1] === 0x50) return decodePng(buffer);
  if (buffer[0] === 0xff && buffer[1] === 0xd8) return decodeJpeg(buffer);
  throw new Error('Unsupported HF image format');
}

function decodePng(buffer: Buffer): { pixels: Float32Array; width: number; height: number } {
  const png = PNG.sync.read(buffer);
  return rgbaToGray(png.data, png.width, png.height);
}

function decodeJpeg(buffer: Buffer): { pixels: Float32Array; width: number; height: number } {
  const image = jpeg.decode(buffer, { useTArray: true });
  return rgbaToGray(image.data, image.width, image.height);
}

function decodeWithSips(file: string): { pixels: Float32Array; width: number; height: number } {
  const dir = mkdtempSync(path.join(tmpdir(), 'emotion-accuracy-'));
  const out = path.join(dir, 'image.png');
  try {
    execFileSync('sips', ['-s', 'format', 'png', '-z', '64', '64', file, '--out', out], {
      stdio: 'ignore',
    });
    return decodePng(readFileSync(out));
  } finally {
    rmSync(dir, { force: true, recursive: true });
  }
}

function rgbaToGray(data: Uint8Array, width: number, height: number): { pixels: Float32Array; width: number; height: number } {
  const channels = data.length / (width * height);
  const pixels = new Float32Array(width * height);
  for (let i = 0; i < pixels.length; i++) {
    const offset = i * channels;
    if (channels === 1 || channels === 2) {
      pixels[i] = data[offset];
    } else {
      pixels[i] = 0.299 * data[offset] + 0.587 * data[offset + 1] + 0.114 * data[offset + 2];
    }
  }
  return { pixels, width, height };
}

function addResult(stats: Map<string, DatasetStats>, sample: Sample, predicted: Emotion) {
  const stat = stats.get(sample.dataset) ?? {
    total: 0,
    correct: 0,
    byLabel: {},
    confusion: {},
  };
  const correct = sample.expected === predicted;
  stat.total++;
  if (correct) stat.correct++;
  stat.byLabel[sample.expected] ??= { total: 0, correct: 0 };
  stat.byLabel[sample.expected].total++;
  if (correct) stat.byLabel[sample.expected].correct++;
  stat.confusion[sample.expected] ??= {};
  stat.confusion[sample.expected][predicted] = (stat.confusion[sample.expected][predicted] ?? 0) + 1;
  stats.set(sample.dataset, stat);
}

function buildReport(stats: Map<string, DatasetStats>) {
  const datasets = [...stats.entries()].map(([name, stat]) => ({
    name,
    total: stat.total,
    correct: stat.correct,
    accuracy: stat.total ? stat.correct / stat.total : 0,
    byLabel: stat.byLabel,
    confusion: stat.confusion,
  }));
  const total = datasets.reduce((sum, dataset) => sum + dataset.total, 0);
  const correct = datasets.reduce((sum, dataset) => sum + dataset.correct, 0);
  return {
    model: {
      name: '@vladmandic/human emotion.json',
      labels,
      input: '64x64 grayscale normalized to [-1, 1]',
    },
    total,
    correct,
    accuracy: total ? correct / total : 0,
    datasets,
    skipped: Object.fromEntries(skippedReasons),
  };
}

function formatReport(report: ReturnType<typeof buildReport>): string {
  const lines = [
    'Emotion model accuracy',
    `model: ${report.model.name}`,
    `overall: ${pct(report.accuracy)} (${report.correct}/${report.total})`,
    '',
  ];
  for (const dataset of report.datasets) {
    lines.push(`${dataset.name}: ${pct(dataset.accuracy)} (${dataset.correct}/${dataset.total})`);
    for (const [label, stat] of Object.entries(dataset.byLabel)) {
      lines.push(`  ${label}: ${pct(stat.correct / stat.total)} (${stat.correct}/${stat.total})`);
    }
  }
  const skipped = Object.entries(report.skipped);
  if (skipped.length) {
    lines.push('', 'skipped:');
    for (const [reason, count] of skipped) lines.push(`  ${reason}: ${count}`);
  }
  return lines.join('\n');
}

function parseArgs(args: string[]): Options {
  const opts: Options = {
    batchSize: 128,
    includeTrain: false,
    maxPerDataset: 0,
    roots: {
      ckplus: '/Volumes/msd512/project/oss/ckplus',
      fer2013: '/Volumes/msd512/project/oss/fer2013',
      hf: '/Volumes/msd512/project/oss/hf',
      jaffe: '/Volumes/msd512/project/oss/jaffe',
    },
  };

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--batch-size') opts.batchSize = Number(args[++i]);
    else if (arg === '--include-train') opts.includeTrain = true;
    else if (arg === '--max-per-dataset') opts.maxPerDataset = Number(args[++i]);
    else if (arg === '--output') opts.output = args[++i];
    else if (arg === '--ckplus') opts.roots.ckplus = args[++i];
    else if (arg === '--fer2013') opts.roots.fer2013 = args[++i];
    else if (arg === '--hf') opts.roots.hf = args[++i];
    else if (arg === '--jaffe') opts.roots.jaffe = args[++i];
    else if (arg === '--help') {
      console.log(
        [
          'Usage: npm run accuracy -- [options]',
          '',
          '--max-per-dataset N  limit samples per dataset split',
          '--batch-size N        inference batch size, default 128',
          '--include-train      include FER2013 Training and HF train splits',
          '--output FILE        write JSON report',
          '--fer2013 PATH       FER2013 root',
          '--ckplus PATH        CK+ root',
          '--jaffe PATH         JAFFE root',
          '--hf PATH            HuggingFace cache root',
        ].join('\n'),
      );
      process.exit(0);
    }
  }

  return opts;
}

function concatArrayBuffers(buffers: Buffer[]): ArrayBuffer {
  const size = buffers.reduce((sum, buffer) => sum + buffer.byteLength, 0);
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const buffer of buffers) {
    bytes.set(buffer, offset);
    offset += buffer.byteLength;
  }
  return bytes.buffer;
}

function argmax(values: number[]): number {
  let index = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[index]) index = i;
  }
  return index;
}

function skip(reason: string) {
  skippedReasons.set(reason, (skippedReasons.get(reason) ?? 0) + 1);
}

function canEmit(emitted: Map<string, number>, dataset: string, limit: number): boolean {
  const count = emitted.get(dataset) ?? 0;
  if (limit > 0 && count >= limit) return false;
  emitted.set(dataset, count + 1);
  return true;
}

function pct(value: number): string {
  return `${(value * 100).toFixed(2)}%`;
}
