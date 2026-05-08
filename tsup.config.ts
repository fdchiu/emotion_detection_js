import { defineConfig } from 'tsup';

export default defineConfig({
  entry: ['src/index.ts'],
  format: ['esm', 'iife'],
  globalName: 'EmotionDetection',
  clean: true,
  dts: true,
  sourcemap: true,
  minify: false,
  splitting: false,
  target: 'es2020',
  platform: 'browser',
});
