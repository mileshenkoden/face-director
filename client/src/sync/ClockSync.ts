import type { Blendshapes, FaceStateFrame } from '../protocol';

export interface ClockStats {
  offsetMs: number;
  rttMs: number;
  sampleCount: number;
}

interface Sample {
  offset: number;
  rtt: number;
}

/**
 * NTP 4-timestamp estimator.
 * t0 = client send, t1 = server rx, t2 = server tx, t3 = client rx.
 */
export class ClockSync {
  private samples: Sample[] = [];
  private offsetMs = 0;
  private rttMs = 0;

  constructor(private readonly windowSize = 11) {}

  addSample(t0: number, t1: number, t2: number, t3: number): Sample {
    const offset = (t1 - t0 + (t2 - t3)) / 2;
    const rtt = t3 - t0 - (t2 - t1);
    const s = { offset, rtt };
    this.samples.push(s);
    if (this.samples.length > this.windowSize) this.samples.shift();
    this.recompute();
    return s;
  }

  /** Lowest-RTT half of the window, median offset among them. */
  private recompute(): void {
    const sorted = [...this.samples].sort((a, b) => a.rtt - b.rtt);
    const keep = sorted.slice(0, Math.max(1, Math.ceil(sorted.length / 2)));
    const offsets = keep.map((s) => s.offset).sort((a, b) => a - b);
    const mid = Math.floor(offsets.length / 2);
    this.offsetMs = offsets.length % 2 ? offsets[mid] : (offsets[mid - 1] + offsets[mid]) / 2;
    this.rttMs = sorted[0].rtt;
  }

  reset(): void {
    this.samples = [];
    this.offsetMs = 0;
    this.rttMs = 0;
  }

  toServerTime(localMs: number): number {
    return localMs + this.offsetMs;
  }

  getStats(): ClockStats {
    return { offsetMs: this.offsetMs, rttMs: this.rttMs, sampleCount: this.samples.length };
  }
}

export interface SampledState {
  head_pose: FaceStateFrame['head_pose'];
  eye_gaze: FaceStateFrame['eye_gaze'];
  blendshapes: Blendshapes;
  mode: string;
  paused: boolean;
  viewers: FaceStateFrame['viewers'];
  seq: number;
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

function lerpBlend(a: Blendshapes, b: Blendshapes, t: number): Blendshapes {
  const out: Blendshapes = {};
  for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
    out[k] = lerp(a[k] ?? 0, b[k] ?? 0, t);
  }
  return out;
}

/** Ring buffer of frames sorted by server_ts_ms with delayed, interpolated sampling. */
export class StateInterpolator {
  private frames: FaceStateFrame[] = [];

  constructor(
    public renderDelayMs = 45,
    private readonly capacity = 128,
    /** Max extrapolation beyond the newest frame, in ms (hold-last beyond this). */
    private readonly maxExtrapolationMs = 50,
  ) {}

  get length(): number {
    return this.frames.length;
  }

  clear(): void {
    this.frames = [];
  }

  latest(): FaceStateFrame | undefined {
    return this.frames[this.frames.length - 1];
  }

  push(frame: FaceStateFrame): void {
    const f = this.frames;
    let i = f.length;
    while (i > 0 && f[i - 1].server_ts_ms > frame.server_ts_ms) i--;
    if (i > 0 && f[i - 1].server_ts_ms === frame.server_ts_ms) {
      f[i - 1] = frame; // replace duplicate timestamp
    } else {
      f.splice(i, 0, frame);
    }
    while (f.length > this.capacity) f.shift();
  }

  /** @param serverNowMs current estimated server time; renderDelayMs is subtracted. */
  sample(serverNowMs: number): SampledState | null {
    const f = this.frames;
    if (f.length === 0) return null;
    const target = serverNowMs - this.renderDelayMs;
    const first = f[0];
    const last = f[f.length - 1];
    if (target <= first.server_ts_ms) return this.pack(first, first, 0);
    if (target >= last.server_ts_ms) {
      if (f.length >= 2) {
        const prev = f[f.length - 2];
        const span = last.server_ts_ms - prev.server_ts_ms;
        const over = Math.min(target - last.server_ts_ms, this.maxExtrapolationMs);
        if (span > 0 && over > 0) return this.pack(prev, last, 1 + over / span, true);
      }
      return this.pack(last, last, 0);
    }
    let i = 1;
    while (f[i].server_ts_ms < target) i++;
    const a = f[i - 1];
    const b = f[i];
    const span = b.server_ts_ms - a.server_ts_ms;
    return this.pack(a, b, span > 0 ? (target - a.server_ts_ms) / span : 0);
  }

  private pack(a: FaceStateFrame, b: FaceStateFrame, t: number, extrap = false): SampledState {
    // Extrapolation: clamp blendshapes to [0,1]
    const bs = lerpBlend(a.blendshapes, b.blendshapes, t);
    if (extrap) for (const k of Object.keys(bs)) bs[k] = Math.min(1, Math.max(0, bs[k]));
    const src = t >= 0.5 ? b : a;
    return {
      head_pose: {
        pitch_deg: lerp(a.head_pose.pitch_deg, b.head_pose.pitch_deg, t),
        yaw_deg: lerp(a.head_pose.yaw_deg, b.head_pose.yaw_deg, t),
        roll_deg: lerp(a.head_pose.roll_deg, b.head_pose.roll_deg, t),
      },
      eye_gaze: { x: lerp(a.eye_gaze.x, b.eye_gaze.x, t), y: lerp(a.eye_gaze.y, b.eye_gaze.y, t) },
      blendshapes: bs,
      mode: b.mode,
      paused: b.paused,
      viewers: b.viewers ?? src.viewers,
      seq: b.seq,
    };
  }
}
