import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import type { Blendshapes, EyeGaze, HeadPose } from '../protocol';

export interface TrackingSample {
  head_pose: HeadPose;
  eye_gaze: EyeGaze;
  blendshapes: Blendshapes;
}

export const ARKIT_BLENDSHAPES = [
  'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
  'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight',
  'eyeBlinkLeft', 'eyeBlinkRight',
  'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight',
  'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight',
  'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight',
  'jawForward', 'jawLeft', 'jawOpen', 'jawRight',
  'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight',
  'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight',
  'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight',
  'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper',
  'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight',
  'mouthUpperUpLeft', 'mouthUpperUpRight',
  'noseSneerLeft', 'noseSneerRight', 'tongueOut',
] as const;

const RAD = 180 / Math.PI;
/** Selfie-mirror sign conventions; flip here if the avatar moves the wrong way. */
const SIGN = { pitch: -1, yaw: -1, roll: -1 };

const MP_VERSION = '0.10.21';
const WASM_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`;
const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

/** Head Euler angles (deg) from a column-major 4x4 transform (YXZ decomposition). */
export function matrixToHeadPose(d: ArrayLike<number>): HeadPose {
  const r02 = d[8];
  const r12 = d[9];
  const r22 = d[10];
  const r10 = d[1];
  const r11 = d[5];
  const x = Math.asin(Math.max(-1, Math.min(1, -r12)));
  const y = Math.atan2(r02, r22);
  const z = Math.atan2(r10, r11);
  return {
    pitch_deg: SIGN.pitch * x * RAD,
    yaw_deg: SIGN.yaw * y * RAD,
    roll_deg: SIGN.roll * z * RAD,
  };
}

export class MediaPipeTracker {
  private landmarker: FaceLandmarker | null = null;
  private video: HTMLVideoElement | null = null;
  private stream: MediaStream | null = null;
  private lastVideoTime = -1;
  private last: TrackingSample | null = null;

  get active(): boolean {
    return this.landmarker !== null && this.video !== null;
  }

  async start(): Promise<void> {
    if (this.active) return;
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' },
      audio: false,
    });
    try {
      const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
      const landmarker = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });
      const video = document.createElement('video');
      video.playsInline = true;
      video.muted = true;
      video.srcObject = stream;
      await video.play();
      this.stream = stream;
      this.video = video;
      this.landmarker = landmarker;
    } catch (e) {
      stream.getTracks().forEach((t) => t.stop());
      throw e;
    }
  }

  stop(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.landmarker?.close();
    this.stream = null;
    this.video = null;
    this.landmarker = null;
    this.last = null;
    this.lastVideoTime = -1;
  }

  /** Call once per animation frame; returns the latest sample (or null before first detection). */
  poll(): TrackingSample | null {
    const lm = this.landmarker;
    const video = this.video;
    if (!lm || !video || video.readyState < 2) return this.last;
    if (video.currentTime === this.lastVideoTime) return this.last;
    this.lastVideoTime = video.currentTime;
    const res = lm.detectForVideo(video, performance.now());
    const cats = res.faceBlendshapes?.[0]?.categories;
    const mat = res.facialTransformationMatrixes?.[0];
    if (!cats) return this.last;

    const bs: Blendshapes = {};
    for (const c of cats) bs[c.categoryName] = c.score;
    const v = (k: string) => bs[k] ?? 0;
    const eyeGaze: EyeGaze = {
      // Left eye: out = +x, in = -x. Right eye: in = +x, out = -x.
      x: (v('eyeLookOutLeft') - v('eyeLookInLeft') + v('eyeLookInRight') - v('eyeLookOutRight')) / 2,
      y: (v('eyeLookUpLeft') + v('eyeLookUpRight') - v('eyeLookDownLeft') - v('eyeLookDownRight')) / 2,
    };
    const pose = mat ? matrixToHeadPose(mat.data) : (this.last?.head_pose ?? { pitch_deg: 0, yaw_deg: 0, roll_deg: 0 });
    this.last = { head_pose: pose, eye_gaze: eyeGaze, blendshapes: bs };
    return this.last;
  }
}

/** Deterministic pseudo-random in [0,1) from an integer seed. */
function hash01(n: number): number {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return s - Math.floor(s);
}

/** Webcam-free fallback: syllable-driven jaw/lips, periodic blinks, gentle head sway. */
export class SyntheticSpeechGenerator {
  constructor(public speaking = true) {}

  sample(tMs: number): TrackingSample {
    const t = tMs / 1000;
    const bs: Blendshapes = {};
    for (const k of ARKIT_BLENDSHAPES) bs[k] = 0;

    // Blinks: one every ~2.5-5.5 s, 160 ms long
    const slot = Math.floor(t / 3);
    const blinkAt = slot * 3 + 0.3 + hash01(slot) * 2.2;
    const bt = (t - blinkAt) / 0.16;
    const blink = bt >= 0 && bt <= 1 ? Math.sin(bt * Math.PI) : 0;
    bs.eyeBlinkLeft = blink;
    bs.eyeBlinkRight = blink;

    if (this.speaking) {
      // Phrases of ~2.4 s speech + 0.9 s pause; ~5 syllables/s inside a phrase
      const phase = t % 3.3;
      const talking = phase < 2.4 ? Math.min(1, phase / 0.1, (2.4 - phase) / 0.15) : 0;
      const syl = Math.floor(t * 5);
      const amp = 0.25 + hash01(syl) * 0.55;
      const env = Math.pow(Math.abs(Math.sin(t * 5 * Math.PI)), 0.8);
      bs.jawOpen = talking * amp * env;
      const vowelO = hash01(syl + 99) > 0.6 ? 1 : 0;
      bs.mouthFunnel = talking * vowelO * 0.6 * env;
      bs.mouthPucker = talking * vowelO * 0.35 * env;
      const smile = 0.15 + 0.15 * Math.sin(t * 0.7);
      bs.mouthSmileLeft = smile * (1 - vowelO * talking);
      bs.mouthSmileRight = smile * (1 - vowelO * talking);
    } else {
      bs.mouthSmileLeft = 0.12;
      bs.mouthSmileRight = 0.12;
    }
    bs.browInnerUp = 0.1 + 0.15 * Math.max(0, Math.sin(t * 0.9));

    return {
      head_pose: {
        pitch_deg: 2.5 * Math.sin(t * 0.8),
        yaw_deg: 6 * Math.sin(t * 0.45),
        roll_deg: 1.5 * Math.sin(t * 0.6 + 1),
      },
      eye_gaze: { x: 0.25 * Math.sin(t * 0.5), y: 0.12 * Math.sin(t * 0.7 + 2) },
      blendshapes: bs,
    };
  }
}
