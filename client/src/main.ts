import './styles.css';
import { CAMERA_PRESETS, isCamId } from './protocol';
import type { CamId, ClientMessage, FaceStateFrame, Mode, ServerMessage } from './protocol';
import { ClockSync, StateInterpolator } from './sync/ClockSync';
import type { SampledState } from './sync/ClockSync';
import { ParametricHeadRenderer } from './render/ParametricHeadRenderer';
import type { AvatarRenderer, AvatarState } from './render/AvatarRenderer';
import { MediaPipeTracker, SyntheticSpeechGenerator } from './tracking/MediaPipeTracker';
import type { TrackingSample } from './tracking/MediaPipeTracker';

// ------------------------------------------------------------------ config
const params = new URLSearchParams(location.search);
const isViewer = params.get('mode') === 'viewer';
const camParam = params.get('cam');
const camId: CamId = isCamId(camParam) ? camParam : 'front';
const numParam = (k: string): number | null => {
  const v = params.get(k);
  if (v === null || v.trim() === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
};
const serverUrl = params.get('server') ?? `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.hostname || 'localhost'}:8790/ws`;
const CAM_DISTANCE = 0.95;
const PING_MS = 1500;
const TRACK_MS = 1000 / 30;
const RECONNECT_MS = 2000;

const NEUTRAL: AvatarState = {
  head_pose: { pitch_deg: 0, yaw_deg: 0, roll_deg: 0 },
  eye_gaze: { x: 0, y: 0 },
  blendshapes: {},
};

const MODE_BUTTONS: { key: string; mode: Mode; label: string }[] = [
  { key: '1', mode: 'EYE_CONTACT', label: 'Eye Contact' },
  { key: '2', mode: 'LOOK_DOWN', label: 'Look Down' },
  { key: '3', mode: 'LOOK_UP', label: 'Look Up' },
  { key: '4', mode: 'LOOK_LEFT', label: 'Look Left' },
  { key: '5', mode: 'LOOK_RIGHT', label: 'Look Right' },
  { key: '6', mode: 'SCRIPT', label: 'Script' },
  { key: '7', mode: 'LIVE_PASSTHROUGH', label: 'Live' },
];

// ------------------------------------------------------------------ helpers
const app = document.getElementById('app') as HTMLElement;
const q = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;

interface View {
  canvas: HTMLCanvasElement;
  renderer: AvatarRenderer;
  wrap: HTMLElement;
  ro: ResizeObserver;
}

function makeView(canvas: HTMLCanvasElement, yaw: number, pitch: number): View {
  const renderer = new ParametricHeadRenderer(canvas);
  renderer.setCameraOrbit(yaw, pitch, CAM_DISTANCE);
  const wrap = canvas.parentElement as HTMLElement;
  const fit = () => renderer.resize(wrap.clientWidth, wrap.clientHeight);
  const ro = new ResizeObserver(fit);
  ro.observe(wrap);
  fit();
  return { canvas, renderer, wrap, ro };
}

// ------------------------------------------------------------------ layout
const views: View[] = [];

if (isViewer) {
  const preset = CAMERA_PRESETS[camId];
  const yaw = numParam('yaw') ?? preset.yawDeg;
  const pitch = numParam('pitch') ?? preset.pitchDeg;
  app.innerHTML = `
    <div class="viewer">
      <div class="vp vp-full"><canvas id="cv0"></canvas></div>
      <div id="hud" class="hud-pill"><span id="t-dot" class="dot"></span><span id="t-text">connecting…</span></div>
    </div>`;
  views.push(makeView(q<HTMLCanvasElement>('cv0'), yaw, pitch));
  q('cv0').addEventListener('click', () => q('hud').classList.toggle('hidden'));
} else {
  const lan = (cam: CamId) => {
    const u = new URL(location.href);
    u.search = '';
    u.searchParams.set('mode', 'viewer');
    u.searchParams.set('cam', cam);
    if (params.get('server')) u.searchParams.set('server', params.get('server') as string);
    return u.toString();
  };
  app.innerHTML = `
    <div class="director">
      <div class="views">
        <div class="vp"><canvas id="cv0"></canvas><span class="vp-label">Camera 1 · Front 0°</span></div>
        <div class="vp"><canvas id="cv1"></canvas><span class="vp-label">Camera 2 · Side 45°</span></div>
      </div>
      <div class="bar controls">
        <div class="group" id="modes">
          ${MODE_BUTTONS.map((m) => `<button data-mode="${m.mode}" title="${m.label}"><kbd>${m.key}</kbd> ${m.label}</button>`).join('')}
          <button id="b-pause" title="Pause / resume"><kbd>Space</kbd> Pause</button>
        </div>
        <div class="group">
          <button id="b-cam">Camera: OFF</button>
          <button id="b-speech">Demo Speech: OFF</button>
        </div>
        <div class="group urls">
          <span>2nd device:</span>
          <button class="url" data-url="${lan('front')}" title="Copy front viewer URL">Copy Front URL</button>
          <button class="url" data-url="${lan('side45')}" title="Copy side45 viewer URL">Copy Side45 URL</button>
        </div>
      </div>
      <div class="bar telemetry">
        <span><span id="t-dot" class="dot"></span><span id="t-ws">WS: …</span></span>
        <span id="t-fps">FPS: –</span>
        <span id="t-rtt">RTT: –</span>
        <span id="t-off">Offset: –</span>
        <span id="t-mode">Mode: –</span>
        <span id="t-viewers">Viewers: 0</span>
        <span id="t-msg" class="msg"></span>
      </div>
    </div>`;
  const p0 = CAMERA_PRESETS.front;
  const p1 = CAMERA_PRESETS.side45;
  views.push(makeView(q<HTMLCanvasElement>('cv0'), p0.yawDeg, p0.pitchDeg));
  views.push(makeView(q<HTMLCanvasElement>('cv1'), p1.yawDeg, p1.pitchDeg));
}

// ------------------------------------------------------------------ state
const clock = new ClockSync();
const interp = new StateInterpolator(45);
const tracker = new MediaPipeTracker();
const speech = new SyntheticSpeechGenerator(true);
let ws: WebSocket | null = null;
let wsOpen = false;
let reconnectTimer: number | undefined;
let pingTimer: number | undefined;
let trackTimer: number | undefined;
let rafId = 0;
let disposed = false;
let camOn = false;
let speechOn = false;
let lastSampled: SampledState | null = null;
let frames = 0;
let fps = 0;
let fpsT = performance.now();
const clientId = `${isViewer ? 'viewer' : 'director'}-${Math.random().toString(36).slice(2, 8)}`;

function send(msg: ClientMessage): void {
  if (ws && wsOpen) ws.send(JSON.stringify(msg));
}

function connect(): void {
  if (disposed) return;
  const sock = new WebSocket(serverUrl);
  ws = sock;
  sock.onopen = () => {
    wsOpen = true;
    clock.reset();
    interp.clear();
    send({ type: 'hello', role: isViewer ? 'viewer' : 'director', cam_id: isViewer ? camId : 'director', client_id: clientId });
    send({ type: 'clock_ping', client_ts_ms: performance.now() });
  };
  sock.onmessage = (ev: MessageEvent) => {
    let msg: ServerMessage;
    try {
      msg = JSON.parse(String(ev.data)) as ServerMessage;
    } catch {
      return;
    }
    if (msg.type === 'clock_pong') {
      clock.addSample(msg.client_ts_ms, msg.server_rx_ms, msg.server_tx_ms, performance.now());
    } else if (msg.type === 'state_frame') {
      interp.push(msg as FaceStateFrame);
    }
  };
  sock.onclose = () => {
    if (ws === sock) {
      wsOpen = false;
      ws = null;
    }
    if (!disposed) reconnectTimer = window.setTimeout(connect, RECONNECT_MS);
  };
  sock.onerror = () => sock.close();
}

// ------------------------------------------------------------------ controls (director)
function setMode(mode: Mode): void {
  send({ type: 'set_mode', mode });
}

function togglePause(): void {
  send({ type: 'set_paused', paused: !(lastSampled?.paused ?? false) });
}

function notify(text: string): void {
  const el = document.getElementById('t-msg');
  if (el) el.textContent = text;
}

async function toggleCamera(): Promise<void> {
  const btn = q<HTMLButtonElement>('b-cam');
  btn.disabled = true;
  try {
    if (camOn) {
      tracker.stop();
      camOn = false;
    } else {
      notify('Starting camera…');
      await tracker.start();
      camOn = true;
      notify('');
    }
  } catch (e) {
    camOn = false;
    notify(`Camera error: ${e instanceof Error ? e.message : String(e)}`);
  }
  btn.textContent = `Camera: ${camOn ? 'ON' : 'OFF'}`;
  btn.classList.toggle('on', camOn);
  btn.disabled = false;
}

function toggleSpeech(): void {
  speechOn = !speechOn;
  const btn = q<HTMLButtonElement>('b-speech');
  btn.textContent = `Demo Speech: ${speechOn ? 'ON' : 'OFF'}`;
  btn.classList.toggle('on', speechOn);
}

function sendTracking(): void {
  if (!wsOpen) return;
  let sample: TrackingSample | null = null;
  if (camOn) sample = tracker.poll();
  if (!sample && speechOn) sample = speech.sample(performance.now());
  if (!sample) return;
  send({
    type: 'tracking_input',
    client_ts_ms: performance.now(),
    head_pose: sample.head_pose,
    eye_gaze: sample.eye_gaze,
    blendshapes: sample.blendshapes,
  });
}

const onKey = (e: KeyboardEvent): void => {
  if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.code === 'Space') {
    e.preventDefault();
    togglePause();
    return;
  }
  const hit = MODE_BUTTONS.find((m) => m.key === e.key);
  if (hit) setMode(hit.mode);
};

const onClick = (e: MouseEvent): void => {
  const t = (e.target as HTMLElement).closest('button');
  if (!t) return;
  if (t.dataset.mode) setMode(t.dataset.mode as Mode);
  else if (t.id === 'b-pause') togglePause();
  else if (t.id === 'b-cam') void toggleCamera();
  else if (t.id === 'b-speech') toggleSpeech();
  else if (t.dataset.url) {
    const url = t.dataset.url;
    navigator.clipboard.writeText(url).then(
      () => notify(`Copied: ${url}`),
      () => notify(url),
    );
  }
};

if (!isViewer) {
  window.addEventListener('keydown', onKey);
  app.addEventListener('click', onClick);
  trackTimer = window.setInterval(sendTracking, TRACK_MS);
}

// ------------------------------------------------------------------ telemetry
function updateTelemetry(): void {
  const stats = clock.getStats();
  const status = wsOpen ? 'connected' : 'reconnecting';
  const dot = document.getElementById('t-dot');
  dot?.classList.toggle('ok', wsOpen);
  const mode = lastSampled?.mode ?? '–';
  if (isViewer) {
    const t = document.getElementById('t-text');
    if (t) t.textContent = `${camId} · ${status} · ${fps} fps · ${stats.rttMs.toFixed(0)} ms`;
    return;
  }
  const set = (id: string, text: string) => {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  };
  set('t-ws', `WS: ${status}`);
  set('t-fps', `FPS: ${fps}`);
  set('t-rtt', `RTT: ${stats.rttMs.toFixed(1)} ms`);
  set('t-off', `Offset: ${stats.offsetMs.toFixed(1)} ms`);
  set('t-mode', `Mode: ${mode}${lastSampled?.paused ? ' (paused)' : ''}`);
  set('t-viewers', `Viewers: ${lastSampled?.viewers?.length ?? 0}`);
  document.querySelectorAll<HTMLButtonElement>('#modes button[data-mode]').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === mode);
  });
}
const telemetryTimer = window.setInterval(updateTelemetry, 250);

// ------------------------------------------------------------------ render loop
function loop(now: number): void {
  if (disposed) return;
  rafId = requestAnimationFrame(loop);
  // StateInterpolator subtracts its own renderDelayMs (45 ms).
  const s = interp.sample(clock.toServerTime(now));
  lastSampled = s;
  const state: AvatarState = s ?? NEUTRAL;
  for (const v of views) {
    v.renderer.setState(state);
    v.renderer.render();
  }
  frames++;
  if (now - fpsT >= 1000) {
    fps = Math.round((frames * 1000) / (now - fpsT));
    frames = 0;
    fpsT = now;
  }
}

// ------------------------------------------------------------------ lifecycle
function dispose(): void {
  if (disposed) return;
  disposed = true;
  cancelAnimationFrame(rafId);
  window.clearTimeout(reconnectTimer);
  window.clearInterval(pingTimer);
  window.clearInterval(trackTimer);
  window.clearInterval(telemetryTimer);
  window.removeEventListener('keydown', onKey);
  app.removeEventListener('click', onClick);
  window.removeEventListener('beforeunload', dispose);
  tracker.stop();
  if (ws) {
    ws.onclose = null;
    ws.close();
  }
  for (const v of views) {
    v.ro.disconnect();
    v.renderer.dispose();
  }
}
window.addEventListener('beforeunload', dispose);

pingTimer = window.setInterval(() => send({ type: 'clock_ping', client_ts_ms: performance.now() }), PING_MS);
connect();
rafId = requestAnimationFrame(loop);
