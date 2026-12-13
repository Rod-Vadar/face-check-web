import * as ort from './ort.wasm.min.mjs';

// All inference and image handling runs locally in this page.
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = './';
const $ = (id) => document.getElementById(id);
const video = $('video');
const personCanvas = $('personCanvas');
const idCanvas = $('idCanvas');
const status = $('status');
const work = document.createElement('canvas');
work.width = work.height = 320;
const workCtx = work.getContext('2d', {willReadFrequently: true});
const liveWork = document.createElement('canvas');
liveWork.width = liveWork.height = 320;
const liveCtx = liveWork.getContext('2d', {willReadFrequently: true});
const aligned = document.createElement('canvas');
aligned.width = aligned.height = 112;
const alignCtx = aligned.getContext('2d', {willReadFrequently: true});
let detector, recognizer, stream, firstFeatures, stage = 'person', busy = false;
let liveTimer, liveCheck, generation = 0;

function message(text) { status.textContent = text; }
function setButtons() {
  $('personButton').disabled = busy || !stream || stage !== 'person';
  $('idButton').disabled = busy || !stream || stage !== 'id';
  $('camera').disabled = busy;
  $('reset').disabled = busy;
}
async function loadModels() {
  if (detector && recognizer) return;
  message('Loading the face models on your device. The first load may take a moment…');
  const options = {executionProviders: ['wasm']};
  const modelBytes = (async () => {
    const response = await fetch('https://raw.githubusercontent.com/Rod-Vadar/id-face-check/4ccce17167fdb1d8bae80b6173c25a1d8b69711f/face_recognition_sface_2021dec.onnx');
    if (!response.ok) throw new Error('Could not download the recognition model.');
    const bytes = new Uint8Array(await response.arrayBuffer());
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    const hash = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
    if (hash !== '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79') throw new Error('Recognition model integrity check failed.');
    return bytes;
  })();
  [detector, recognizer] = await Promise.all([
    ort.InferenceSession.create('./face_detection_yunet_2026may.onnx', options),
    modelBytes.then(bytes => ort.InferenceSession.create(bytes, options)),
  ]);
}
function tensorPixels(ctx, width, height, bgr) {
  const pixels = ctx.getImageData(0, 0, width, height).data;
  const size = width * height, data = new Float32Array(size * 3);
  for (let i = 0; i < size; i++) {
    data[i] = pixels[i * 4 + (bgr ? 2 : 0)];
    data[size + i] = pixels[i * 4 + 1];
    data[size * 2 + i] = pixels[i * 4 + (bgr ? 0 : 2)];
  }
  return new ort.Tensor('float32', data, [1, 3, height, width]);
}
function overlap(a, b) {
  const x = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const y = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  return x * y / (a.w * a.h + b.w * b.h - x * y);
}
async function detect(ctx = workCtx) {
  const outputs = await detector.run({[detector.inputNames[0]]: tensorPixels(ctx, 320, 320, true)});
  const faces = [];
  for (const stride of [8, 16, 32]) {
    const cols = 320 / stride;
    const cls = outputs[`cls_${stride}`].data, obj = outputs[`obj_${stride}`].data;
    const box = outputs[`bbox_${stride}`].data, kps = outputs[`kps_${stride}`].data;
    for (let i = 0; i < cols * cols; i++) {
      const score = Math.sqrt(Math.max(0, Math.min(1, cls[i])) * Math.max(0, Math.min(1, obj[i])));
      if (score < 0.9) continue;
      const col = i % cols, row = Math.floor(i / cols);
      const w = Math.exp(box[i * 4 + 2]) * stride, h = Math.exp(box[i * 4 + 3]) * stride;
      const cx = (col + box[i * 4]) * stride, cy = (row + box[i * 4 + 1]) * stride;
      const points = Array.from({length: 5}, (_, p) => [(kps[i * 10 + p * 2] + col) * stride, (kps[i * 10 + p * 2 + 1] + row) * stride]);
      faces.push({x: cx - w / 2, y: cy - h / 2, w, h, points, score});
    }
  }
  faces.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const face of faces) if (kept.every(other => overlap(face, other) <= 0.3)) kept.push(face);
  return kept;
}
function drawFrame(ctx) {
  const scale = Math.min(320 / video.videoWidth, 320 / video.videoHeight);
  const width = video.videoWidth * scale, height = video.videoHeight * scale;
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, 320, 320);
  ctx.drawImage(video, (320 - width) / 2, (320 - height) / 2, width, height);
}
function clearReady() {
  document.querySelectorAll('.view').forEach(view => view.classList.remove('face-ready'));
}
function startLiveCheck() {
  const thisGeneration = ++generation;
  const check = async () => {
    if (!stream || stage === 'done' || thisGeneration !== generation) return;
    if (!busy && video.videoWidth) {
      try {
        drawFrame(liveCtx);
        liveCheck = detect(liveCtx);
        const faces = await liveCheck;
        if (!busy && stream && thisGeneration === generation) {
          const view = video.parentElement;
          view.classList.toggle('face-ready', faces.length === 1);
        }
      } catch (error) { clearReady(); console.error(error); }
      finally { liveCheck = null; }
    }
    if (stream && thisGeneration === generation) liveTimer = setTimeout(check, 800);
  };
  check();
}
function align(points) {
  // Least-squares similarity transform to OpenCV SFace's five landmarks.
  const target = [[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]];
  const mean = arr => arr.reduce((a, v) => [a[0] + v[0] / 5, a[1] + v[1] / 5], [0, 0]);
  const src = mean(points), dst = mean(target);
  let denom = 0, real = 0, imag = 0;
  for (let i = 0; i < 5; i++) {
    const x = points[i][0] - src[0], y = points[i][1] - src[1];
    const u = target[i][0] - dst[0], v = target[i][1] - dst[1];
    denom += x*x + y*y; real += x*u + y*v; imag += x*v - y*u;
  }
  if (denom < 1e-8) throw new Error('Could not align the face. Please try again.');
  const a = real / denom, b = imag / denom;
  alignCtx.setTransform(1, 0, 0, 1, 0, 0); alignCtx.clearRect(0, 0, 112, 112);
  alignCtx.setTransform(a, b, -b, a, dst[0] - a*src[0] + b*src[1], dst[1] - b*src[0] - a*src[1]);
  alignCtx.drawImage(work, 0, 0); alignCtx.setTransform(1, 0, 0, 1, 0, 0);
}
function cosine(a, b) {
  let dot = 0, x = 0, y = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i]*b[i]; x += a[i]*a[i]; y += b[i]*b[i]; }
  if (!x || !y) throw new Error('Could not compare these captures. Please try again.');
  return dot / Math.sqrt(x*y);
}
async function capture() {
  if (!stream || busy || !video.videoWidth) return;
  busy = true; setButtons(); clearReady();
  const activeButton = stage === 'person' ? $('personButton') : $('idButton');
  const previousText = activeButton.textContent;
  activeButton.textContent = 'Checking capture…';
  message('Capture received. Checking the image on your device…');
  try {
    // Let the browser paint the button and status before running inference.
    await new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 0)));
    if (liveCheck) await liveCheck;
    drawFrame(workCtx);
    const faces = await detect();
    if (faces.length !== 1) throw new Error(faces.length ? 'More than one face detected. Show one face and try again.' : 'No clear face detected. Adjust the camera and try again.');
    align(faces[0].points);
    const output = await recognizer.run({[recognizer.inputNames[0]]: tensorPixels(alignCtx, 112, 112, false)});
    const features = output[recognizer.outputNames[0]].data;
    const target = stage === 'person' ? personCanvas : idCanvas;
    target.width = 320; target.height = 320; target.getContext('2d').drawImage(work, 0, 0); target.hidden = false;
    if (stage === 'person') {
      firstFeatures = features.slice(); stage = 'id'; $('personPill').textContent = 'CAPTURED'; $('stepCount').innerHTML = 'STEP 02 <span>/ 03</span>';
      activeButton.textContent = '✓  Person captured';
      $('cameraPlaceholder').hidden = true; $('idPlaceholder').hidden = true; $('idCanvas').parentElement.prepend(video); $('idCanvas').parentElement.append($('liveLabel')); message('Now hold the ID photograph up to the camera.');
    } else {
      const score = cosine(firstFeatures, features); stage = 'done'; $('idPill').textContent = 'CAPTURED'; $('stepCount').innerHTML = 'STEP 03 <span>/ 03</span>';
      activeButton.textContent = '✓  ID captured';
      $('score').textContent = score.toFixed(3); $('resultTitle').textContent = score >= 0.363 ? 'Good match' : 'Low similarity';
      $('resultDetail').textContent = score >= 0.363 ? 'The faces are similar at the demo threshold.' : 'The faces did not reach the demo threshold.';
      $('result').hidden = false; stopCamera(); message('Comparison complete. Reset to try another.');
    }
  } catch (error) { activeButton.textContent = previousText; console.error(error); message(error.message || 'Something went wrong. Please try again.'); }
  finally { busy = false; setButtons(); }
}
function stopCamera() {
  generation++; clearTimeout(liveTimer); clearReady();
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null; video.srcObject = null; video.hidden = true; $('liveLabel').hidden = true;
  $('camera').innerHTML = '<span>◉</span> Start camera'; setButtons();
}
function reset() {
  stopCamera(); firstFeatures = null; stage = 'person';
  personCanvas.hidden = idCanvas.hidden = true; $('result').hidden = true;
  $('personPill').textContent = $('idPill').textContent = 'WAITING'; $('stepCount').innerHTML = 'STEP 01 <span>/ 03</span>';
  $('personButton').textContent = 'Capture person'; $('idButton').textContent = 'Capture ID photo';
  personCanvas.parentElement.prepend(video); personCanvas.parentElement.append($('liveLabel'));
  $('cameraPlaceholder').hidden = $('idPlaceholder').hidden = false; message('Start your camera to begin.'); setButtons();
}
$('camera').addEventListener('click', async () => {
  if (stream) { stopCamera(); message('Camera stopped. Start it again when ready.'); return; }
  if (stage === 'done') { reset(); }
  busy = true; setButtons();
  try {
    await loadModels();
    stream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
    video.srcObject = stream; await video.play(); video.hidden = false; $('cameraPlaceholder').hidden = true; $('idPlaceholder').hidden = stage === 'id'; $('liveLabel').hidden = false;
    $('camera').innerHTML = '<span>◉</span> Stop camera'; message(stage === 'person' ? 'Position one face in view, then capture.' : 'Hold the ID photograph up to the camera.'); startLiveCheck();
  } catch (error) { console.error(error); stopCamera(); message('Could not start the camera or load the models. Check your connection and camera permissions.'); }
  finally { busy = false; setButtons(); }
});
$('personButton').addEventListener('click', capture); $('idButton').addEventListener('click', capture); $('reset').addEventListener('click', reset);
window.addEventListener('pagehide', stopCamera);
video.hidden = true;
