const { EmotionDetector } = window.EmotionDetection;
const video = document.querySelector('#video');
const overlay = document.querySelector('#overlay');
const status = document.querySelector('#status');
const topEmotion = document.querySelector('#topEmotion');
const faceCount = document.querySelector('#faceCount');
const latency = document.querySelector('#latency');
const startButton = document.querySelector('#startButton');
const stopButton = document.querySelector('#stopButton');
const backend = document.querySelector('#backend');
const debug = document.querySelector('#debug');
const logs = document.querySelector('#logs');
const copyLogsButton = document.querySelector('#copyLogsButton');

let detector = null;
let stopLoop = null;
const logLines = [];

startButton.addEventListener('click', start);
stopButton.addEventListener('click', stop);
copyLogsButton.addEventListener('click', () => navigator.clipboard.writeText(logLines.join('\n')));

async function start() {
  stop();
  setBusy(true);
  writeLog(`start backend=${backend.value} debug=${debug.checked}`);

  try {
    detector = new EmotionDetector({
      backend: backend.value,
      debug: debug.checked,
      flipHorizontal: true,
      maxFaces: 4,
    });

    await detector.startCamera(video);
    await detector.init();
    resizeOverlay();

    stopLoop = detector.runVideoLoop(
      video,
      (result) => {
        resizeOverlay();
        detector.drawOverlay(overlay, result);
        renderResult(result);
      },
      { fps: 10 },
    );

    status.textContent = 'Running';
    stopButton.disabled = false;
  } catch (error) {
    status.textContent = 'Error';
    writeLog(error instanceof Error ? error.stack || error.message : String(error));
    stop();
  } finally {
    startButton.disabled = false;
  }
}

function stop() {
  stopLoop?.();
  stopLoop = null;
  detector?.stopCamera();
  detector = null;
  startButton.disabled = false;
  stopButton.disabled = true;
  status.textContent = 'Idle';
}

function renderResult(result) {
  const face = result.faces[0];
  faceCount.textContent = String(result.faces.length);
  latency.textContent = `${Math.round(result.performance.total || 0)} ms`;
  topEmotion.textContent = face?.topEmotion
    ? `${face.topEmotion.emotion} ${Math.round(face.topEmotion.score * 100)}%`
    : 'No face';

  if (debug.checked) {
    writeLog(
      `faces=${result.faces.length} top=${face?.topEmotion?.emotion || 'none'} total=${
        result.performance.total || 0
      }`,
    );
  }
}

function resizeOverlay() {
  const width = video.videoWidth || video.clientWidth;
  const height = video.videoHeight || video.clientHeight;
  if (width && height && (overlay.width !== width || overlay.height !== height)) {
    overlay.width = width;
    overlay.height = height;
  }
}

function setBusy(isBusy) {
  startButton.disabled = isBusy;
  stopButton.disabled = isBusy;
  status.textContent = isBusy ? 'Loading models' : 'Idle';
}

function writeLog(message) {
  const line = `${new Date().toISOString()} ${message}`;
  logLines.push(line);
  if (logLines.length > 80) logLines.shift();
  logs.textContent = logLines.join('\n');
  logs.scrollTop = logs.scrollHeight;
}
