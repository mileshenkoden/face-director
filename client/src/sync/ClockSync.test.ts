import { describe, expect, it } from 'vitest';
import { ClockSync, StateInterpolator } from './ClockSync';
import type { FaceStateFrame } from '../protocol';

function frame(ts: number, yaw: number, jaw = 0, seq = ts): FaceStateFrame {
  return {
    seq,
    server_ts_ms: ts,
    mode: 'EYE_CONTACT',
    paused: false,
    head_pose: { pitch_deg: 0, yaw_deg: yaw, roll_deg: 0 },
    eye_gaze: { x: yaw / 10, y: 0 },
    blendshapes: { jawOpen: jaw },
    viewers: [],
  };
}

describe('ClockSync', () => {
  it('computes exact offset on symmetric path', () => {
    const c = new ClockSync();
    // true offset +1000, one-way 10ms each, 1ms server processing
    c.addSample(0, 1010, 1011, 21);
    const s = c.getStats();
    expect(s.offsetMs).toBeCloseTo(1000);
    expect(s.rttMs).toBeCloseTo(20);
    expect(s.sampleCount).toBe(1);
  });

  it('asymmetric delay yields bounded error of half the asymmetry', () => {
    const c = new ClockSync();
    // out 30ms, back 10ms, true offset 500 -> error (30-10)/2 = 10
    c.addSample(0, 530, 530, 40);
    expect(c.getStats().offsetMs).toBeCloseTo(510);
    expect(c.getStats().rttMs).toBeCloseTo(40);
  });

  it('prefers low-RTT samples over jittery ones', () => {
    const c = new ClockSync();
    // good samples: offset 100, rtt 10
    for (let i = 0; i < 4; i++) c.addSample(i * 100, i * 100 + 105, i * 100 + 105, i * 100 + 10);
    // jittery samples: heavy asymmetry -> offset way off, rtt 200
    for (let i = 0; i < 4; i++) c.addSample(1000 + i * 100, 1000 + i * 100 + 190, 1000 + i * 100 + 190, 1000 + i * 100 + 200);
    const s = c.getStats();
    expect(s.offsetMs).toBeCloseTo(100);
    expect(s.rttMs).toBeCloseTo(10);
  });

  it('keeps a rolling window of 11 and converts to server time', () => {
    const c = new ClockSync();
    for (let i = 0; i < 20; i++) c.addSample(i, i + 55, i + 55, i + 10);
    expect(c.getStats().sampleCount).toBe(11);
    expect(c.toServerTime(1000)).toBeCloseTo(1050);
  });
});

describe('StateInterpolator', () => {
  it('returns null when empty', () => {
    expect(new StateInterpolator().sample(100)).toBeNull();
  });

  it('interpolates midpoint with render delay', () => {
    const si = new StateInterpolator(45);
    si.push(frame(1000, 0, 0));
    si.push(frame(1100, 20, 1));
    const s = si.sample(1095)!; // target = 1050
    expect(s.head_pose.yaw_deg).toBeCloseTo(10);
    expect(s.eye_gaze.x).toBeCloseTo(1);
    expect(s.blendshapes.jawOpen).toBeCloseTo(0.5);
  });

  it('sorts out-of-order frames', () => {
    const si = new StateInterpolator(0);
    si.push(frame(1100, 20));
    si.push(frame(1000, 0));
    expect(si.sample(1050)!.head_pose.yaw_deg).toBeCloseTo(10);
  });

  it('clamps before the oldest frame', () => {
    const si = new StateInterpolator(0);
    si.push(frame(1000, 5));
    si.push(frame(1100, 15));
    expect(si.sample(500)!.head_pose.yaw_deg).toBe(5);
  });

  it('extrapolates a bounded amount past the newest frame', () => {
    const si = new StateInterpolator(0, 128, 50);
    si.push(frame(1000, 0));
    si.push(frame(1100, 10));
    expect(si.sample(1130)!.head_pose.yaw_deg).toBeCloseTo(13);
    // beyond max extrapolation (50ms) it holds at 1150 -> 15
    expect(si.sample(5000)!.head_pose.yaw_deg).toBeCloseTo(15);
  });

  it('clamps extrapolated blendshapes into [0,1]', () => {
    const si = new StateInterpolator(0, 128, 50);
    si.push(frame(1000, 0, 0.5));
    si.push(frame(1100, 0, 1));
    expect(si.sample(1150)!.blendshapes.jawOpen).toBe(1);
  });

  it('holds a single frame and caps ring capacity', () => {
    const si = new StateInterpolator(0, 4);
    si.push(frame(1000, 7));
    expect(si.sample(2000)!.head_pose.yaw_deg).toBe(7);
    for (let i = 1; i <= 10; i++) si.push(frame(1000 + i, i));
    expect(si.length).toBe(4);
  });

  it('two interpolators fed the same frames agree at the same server time', () => {
    const a = new StateInterpolator(45);
    const b = new StateInterpolator(45);
    for (const f of [frame(0, 0), frame(33, 3), frame(66, 9)]) {
      a.push(f);
      b.push(f);
    }
    expect(a.sample(100)).toEqual(b.sample(100));
  });
});
