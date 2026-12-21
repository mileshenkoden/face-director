import type { FaceStateFrame } from '../protocol';

/** Renderable subset of a frame (interpolated states satisfy this). */
export type AvatarState = Pick<FaceStateFrame, 'head_pose' | 'eye_gaze' | 'blendshapes'>;

/**
 * Backend-agnostic avatar renderer. ParametricHeadRenderer (Three.js) is the
 * default; Wave-3 `sparkjsdev/spark` 3DGS or an S1 WebRTC fallback implements
 * the same interface.
 */
export interface AvatarRenderer {
  setState(state: AvatarState): void;
  setCameraOrbit(yawDeg: number, pitchDeg: number, distance: number): void;
  loadGlbAvatar?(url: string): Promise<void>;
  resize(width: number, height: number): void;
  render(): void;
  dispose(): void;
}
