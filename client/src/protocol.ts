/** Wire protocol shared with core/ (ws://<host>:8790/ws). */

export type Mode =
  | 'EYE_CONTACT'
  | 'LOOK_DOWN'
  | 'LOOK_UP'
  | 'LOOK_LEFT'
  | 'LOOK_RIGHT'
  | 'SCRIPT'
  | 'LIVE_PASSTHROUGH';

export interface HeadPose {
  pitch_deg: number;
  yaw_deg: number;
  roll_deg: number;
}

export interface EyeGaze {
  x: number;
  y: number;
}

export type Blendshapes = Record<string, number>;

export interface ViewerInfo {
  client_id: string;
  cam_id: string;
  role: string;
}

// ---- Client -> Server ----
export interface HelloMsg {
  type: 'hello';
  role: 'director' | 'viewer';
  cam_id: string;
  client_id?: string;
}
export interface ClockPingMsg {
  type: 'clock_ping';
  client_ts_ms: number;
}
export interface TrackingInputMsg {
  type: 'tracking_input';
  client_ts_ms: number;
  head_pose: HeadPose;
  eye_gaze: EyeGaze;
  blendshapes: Blendshapes;
}
export interface SetModeMsg {
  type: 'set_mode';
  mode: Mode;
  custom_pose?: HeadPose;
  custom_gaze?: EyeGaze;
}
export interface SetScriptMsg {
  type: 'set_script';
  script: unknown;
}
export interface SetPausedMsg {
  type: 'set_paused';
  paused: boolean;
}
export type ClientMessage =
  | HelloMsg
  | ClockPingMsg
  | TrackingInputMsg
  | SetModeMsg
  | SetScriptMsg
  | SetPausedMsg;

// ---- Server -> Client ----
export interface ClockPongMsg {
  type: 'clock_pong';
  client_ts_ms: number;
  server_rx_ms: number;
  server_tx_ms: number;
}
export interface FaceStateFrame {
  type?: 'state_frame';
  seq: number;
  server_ts_ms: number;
  mode: Mode | string;
  paused: boolean;
  head_pose: HeadPose;
  eye_gaze: EyeGaze;
  blendshapes: Blendshapes;
  viewers: ViewerInfo[];
}
export type ServerMessage = ({ type: 'clock_pong' } & ClockPongMsg) | ({ type: 'state_frame' } & FaceStateFrame);

// ---- Camera presets ----
export type CamId = 'front' | 'side45' | 'sideLeft45' | 'top20';
export interface CameraPreset {
  yawDeg: number;
  pitchDeg: number;
}
export const CAMERA_PRESETS: Record<CamId, CameraPreset> = {
  front: { yawDeg: 0, pitchDeg: 0 },
  side45: { yawDeg: 45, pitchDeg: -3 },
  sideLeft45: { yawDeg: -45, pitchDeg: -3 },
  top20: { yawDeg: 0, pitchDeg: 20 },
};

export function isCamId(v: string | null): v is CamId {
  return v !== null && v in CAMERA_PRESETS;
}
