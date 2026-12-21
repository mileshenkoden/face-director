import * as THREE from 'three';
import type { AvatarRenderer, AvatarState } from './AvatarRenderer';

const DEG = Math.PI / 180;
const SKIN = 0xd9a98f;
const HAIR = 0x2a1d16;

/**
 * Conventions (head-local, subject faces +Z toward the front camera):
 *  - pitch_deg > 0 = look up, yaw_deg > 0 = turn toward +X (screen-right of front cam),
 *    roll_deg > 0 = tilt toward +X shoulder (clockwise on screen).
 *  - eye_gaze.x > 0 = toward +X, eye_gaze.y > 0 = up (both in [-1, 1]).
 *  - ARKit "Left" parts live on the +X side (subject's left as seen by the front camera).
 */
interface EyeRig {
  side: 1 | -1;
  ball: THREE.Group;
  upper: THREE.Mesh;
  lower: THREE.Mesh;
  brow: THREE.Group;
  browPivot: THREE.Group;
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

export class ParametricHeadRenderer implements AvatarRenderer {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.PerspectiveCamera(28, 1, 0.05, 30);
  private readonly target = new THREE.Vector3(0, 0.13, 0);
  private orbit = { yaw: 0, pitch: 0, dist: 0.95 };

  private readonly neck = new THREE.Group();
  private readonly headPivot = new THREE.Group();
  private readonly headParts = new THREE.Group();
  private readonly jaw = new THREE.Group();
  private readonly jawHinge = new THREE.Vector3(0, -0.02, -0.02);
  private readonly eyes: EyeRig[] = [];
  private readonly cavity: THREE.Mesh;
  private readonly teeth: THREE.Mesh;
  private readonly upperLip: THREE.Mesh;
  private readonly lowerLip: THREE.Mesh;
  private readonly corners: { side: 1 | -1; mesh: THREE.Mesh }[] = [];

  private readonly sphere = new THREE.SphereGeometry(1, 40, 28);
  private readonly disposables: { dispose(): void }[] = [];
  private state: AvatarState | null = null;
  private glb: THREE.Object3D | null = null;
  private morphMeshes: THREE.Mesh[] = [];

  private readonly skin = this.mat(SKIN, 0.62);
  private readonly lipMat = this.mat(0xb9655f, 0.5);

  constructor(canvas: HTMLCanvasElement) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene.background = new THREE.Color(0x0d1117);

    this.buildRoom();
    this.buildLights();
    this.buildBody();

    // ---- Head hierarchy ----
    this.neck.add(this.headPivot);
    this.headPivot.position.set(0, 0.09, 0);
    this.headParts.position.set(0, 0.09, 0); // head centre above neck pivot
    this.headPivot.add(this.headParts);
    this.scene.add(this.neck);

    this.buildSkull();
    this.jaw.position.copy(this.jawHinge);
    this.headParts.add(this.jaw);
    this.buildJaw();
    ({ cavity: this.cavity, teeth: this.teeth, upperLip: this.upperLip, lowerLip: this.lowerLip } = this.buildMouth());
    this.buildEyesAndBrows();
    this.setCameraOrbit(0, 0, 0.95);
  }

  // ---------------------------------------------------------------- helpers
  private mat(color: number, roughness = 0.7, metalness = 0): THREE.MeshStandardMaterial {
    const m = new THREE.MeshStandardMaterial({ color, roughness, metalness });
    this.disposables.push(m);
    return m;
  }

  private ellipsoid(
    material: THREE.Material,
    rx: number,
    ry: number,
    rz: number,
    x: number,
    y: number,
    z: number,
    parent?: THREE.Object3D,
  ): THREE.Mesh {
    const m = new THREE.Mesh(this.sphere, material);
    m.scale.set(rx, ry, rz);
    m.position.set(x, y, z);
    parent?.add(m);
    return m;
  }

  private geo<T extends THREE.BufferGeometry>(g: T): T {
    this.disposables.push(g);
    return g;
  }

  // ---------------------------------------------------------------- scene
  private buildRoom(): void {
    const floorY = -0.45;
    const floor = new THREE.GridHelper(4, 40, 0x4a6a8a, 0x26333f);
    floor.position.y = floorY;
    const back = new THREE.GridHelper(4, 40, 0x4a6a8a, 0x26333f);
    back.rotation.x = Math.PI / 2;
    back.position.set(0, floorY + 2, -1.3);
    const left = new THREE.GridHelper(4, 40, 0x4a6a8a, 0x26333f);
    left.rotation.z = Math.PI / 2;
    left.position.set(-1.6, floorY + 2, 0);
    const right = left.clone();
    right.position.x = 1.6;
    this.scene.add(floor, back, left, right);

    // Parallax reference poles
    const poles: [number, number, number][] = [
      [-0.38, -0.55, 0xd9534f],
      [0.38, -0.55, 0x4cae4c],
      [0, -1.0, 0x4a90e2],
    ];
    for (const [x, z, c] of poles) {
      const g = this.geo(new THREE.BoxGeometry(0.05, 0.9, 0.05));
      const m = new THREE.Mesh(g, this.mat(c, 0.5));
      m.position.set(x, floorY + 0.45, z);
      this.scene.add(m);
    }
  }

  private buildLights(): void {
    this.scene.add(new THREE.HemisphereLight(0xbcd0ff, 0x1b1410, 0.55));
    const key = new THREE.DirectionalLight(0xfff0dc, 2.4);
    key.position.set(-1.2, 1.4, 1.6);
    const fill = new THREE.DirectionalLight(0x9fb8ff, 0.8);
    fill.position.set(1.6, 0.4, 1.2);
    const rim = new THREE.DirectionalLight(0xffffff, 1.4);
    rim.position.set(0.2, 1.2, -1.6);
    this.scene.add(key, fill, rim);
  }

  private buildBody(): void {
    const cloth = this.mat(0x2b3440, 0.9);
    const shoulders = this.ellipsoid(cloth, 0.21, 0.085, 0.115, 0, -0.05, 0, this.scene);
    shoulders.name = 'shoulders';
    const torsoGeo = this.geo(new THREE.CylinderGeometry(0.15, 0.17, 0.42, 40));
    const torso = new THREE.Mesh(torsoGeo, cloth);
    torso.scale.z = 0.62;
    torso.position.y = -0.25;
    this.scene.add(torso);

    const neckGeo = this.geo(new THREE.CylinderGeometry(0.042, 0.05, 0.11, 28));
    const neckMesh = new THREE.Mesh(neckGeo, this.skin);
    neckMesh.position.y = 0.04;
    this.neck.add(neckMesh);
    const collar = new THREE.Mesh(this.geo(new THREE.TorusGeometry(0.056, 0.014, 12, 36)), cloth);
    collar.rotation.x = Math.PI / 2;
    collar.position.y = -0.005;
    this.neck.add(collar);
  }

  private buildSkull(): void {
    const hp = this.headParts;
    const cranium = this.ellipsoid(this.skin, 0.088, 0.108, 0.1, 0, 0, 0, hp);
    cranium.name = 'cranium';

    // Hair cap tilted back to expose forehead
    const hairGeo = this.geo(new THREE.SphereGeometry(1, 40, 24, 0, Math.PI * 2, 0, 1.15));
    const hair = new THREE.Mesh(hairGeo, this.mat(HAIR, 0.85));
    hair.scale.set(0.088 * 1.04, 0.108 * 1.04, 0.1 * 1.04);
    hair.rotation.x = -0.35;
    hp.add(hair);

    // Cheekbones, nose, ears
    for (const s of [1, -1]) {
      this.ellipsoid(this.skin, 0.02, 0.016, 0.016, s * 0.05, -0.025, 0.07, hp);
      this.ellipsoid(this.skin, 0.007, 0.007, 0.008, s * 0.012, -0.035, 0.103, hp); // nostril wing
      const ear = this.ellipsoid(this.skin, 0.011, 0.028, 0.019, s * 0.088, -0.012, -0.012, hp);
      ear.rotation.y = s * 0.3;
      const inner = this.ellipsoid(this.mat(0xb98770, 0.8), 0.006, 0.018, 0.011, s * 0.094, -0.012, -0.008, hp);
      inner.rotation.y = s * 0.3;
    }
    const bridge = this.ellipsoid(this.skin, 0.009, 0.03, 0.012, 0, 0.0, 0.097, hp);
    bridge.rotation.x = -0.35;
    this.ellipsoid(this.skin, 0.013, 0.012, 0.014, 0, -0.032, 0.112, hp); // tip
  }

  private buildJaw(): void {
    const h = this.jawHinge;
    const bowlGeo = this.geo(new THREE.SphereGeometry(1, 36, 18, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2));
    const outer = new THREE.Mesh(bowlGeo, this.skin);
    outer.scale.set(0.07, 0.07, 0.082);
    outer.position.set(0 - h.x, -0.05 - h.y, 0.01 - h.z);
    const innerMat = this.mat(0x2a0f0f, 0.9);
    innerMat.side = THREE.BackSide;
    const inner = new THREE.Mesh(bowlGeo, innerMat);
    inner.scale.set(0.066, 0.066, 0.078);
    inner.position.copy(outer.position);
    const chin = this.ellipsoid(this.skin, 0.018, 0.014, 0.012, 0 - h.x, -0.105 - h.y, 0.07 - h.z);
    this.jaw.add(outer, inner, chin);
  }

  private buildMouth() {
    const h = this.jawHinge;
    const cavityMat = this.mat(0x1a0707, 0.9);
    const cavity = this.ellipsoid(cavityMat, 0.026, 0.003, 0.006, 0, -0.065, 0.088, this.headParts);
    const teeth = this.ellipsoid(this.mat(0xf2efe6, 0.4), 0.018, 0.004, 0.004, 0, -0.0655, 0.089, this.headParts);
    const upperLip = this.ellipsoid(this.lipMat, 0.022, 0.0055, 0.0075, 0, -0.0585, 0.0915, this.headParts);
    const lowerLip = this.ellipsoid(this.lipMat, 0.02, 0.0065, 0.0085, 0 - h.x, -0.0715 - h.y, 0.0905 - h.z, this.jaw);
    for (const side of [1, -1] as const) {
      const c = this.ellipsoid(this.lipMat, 0.005, 0.005, 0.005, side * 0.026, -0.0645, 0.087, this.headParts);
      this.corners.push({ side, mesh: c });
    }
    return { cavity, teeth, upperLip, lowerLip };
  }

  private buildEyesAndBrows(): void {
    const r = 0.0125;
    const scleraMat = this.mat(0xf4f1ea, 0.35);
    const irisMat = this.mat(0x3d7a9a, 0.3);
    const pupilMat = this.mat(0x050505, 0.2);
    const irisGeo = this.geo(new THREE.SphereGeometry(r * 1.01, 32, 16, 0, Math.PI * 2, 0, 0.62).rotateX(Math.PI / 2));
    const pupilGeo = this.geo(new THREE.SphereGeometry(r * 1.02, 24, 12, 0, Math.PI * 2, 0, 0.27).rotateX(Math.PI / 2));
    const upperGeo = this.geo(new THREE.SphereGeometry(r * 1.12, 32, 16, 0, Math.PI * 2, 0, Math.PI / 2));
    const lowerGeo = this.geo(new THREE.SphereGeometry(r * 1.12, 32, 16, 0, Math.PI * 2, Math.PI / 2, Math.PI / 2));
    const browMat = this.mat(HAIR, 0.9);
    const browGeo = this.geo(new THREE.CapsuleGeometry(0.0045, 0.03, 4, 8).rotateZ(Math.PI / 2));

    for (const side of [1, -1] as const) {
      const socket = new THREE.Group();
      socket.position.set(side * 0.034, 0.018, 0.083);
      const ball = new THREE.Group();
      ball.rotation.order = 'YXZ';
      ball.add(
        this.scaled(new THREE.Mesh(this.sphere, scleraMat), r),
        new THREE.Mesh(irisGeo, irisMat),
        new THREE.Mesh(pupilGeo, pupilMat),
      );
      const upper = new THREE.Mesh(upperGeo, this.skin);
      const lower = new THREE.Mesh(lowerGeo, this.skin);
      socket.add(ball, upper, lower);
      this.headParts.add(socket);

      const brow = new THREE.Group();
      brow.position.set(side * 0.036, 0.052, 0.079);
      brow.rotation.y = side * 0.7;
      const browPivot = new THREE.Group();
      const browMesh = new THREE.Mesh(browGeo, browMat);
      browMesh.scale.z = 1.2;
      browPivot.add(browMesh);
      brow.add(browPivot);
      this.headParts.add(brow);

      this.eyes.push({ side, ball, upper, lower, brow, browPivot });
    }
  }

  private scaled(m: THREE.Mesh, s: number): THREE.Mesh {
    m.scale.setScalar(s);
    return m;
  }

  // ---------------------------------------------------------------- API
  setState(state: AvatarState): void {
    this.state = state;
  }

  setCameraOrbit(yawDeg: number, pitchDeg: number, distance: number): void {
    this.orbit = { yaw: yawDeg * DEG, pitch: pitchDeg * DEG, dist: distance };
    const { yaw, pitch, dist } = this.orbit;
    this.camera.position.set(
      this.target.x + dist * Math.sin(yaw) * Math.cos(pitch),
      this.target.y + dist * Math.sin(pitch),
      this.target.z + dist * Math.cos(yaw) * Math.cos(pitch),
    );
    this.camera.lookAt(this.target);
  }

  async loadGlbAvatar(url: string): Promise<void> {
    const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
    const gltf = await new GLTFLoader().loadAsync(url);
    if (this.glb) this.headParts.remove(this.glb);
    this.glb = gltf.scene;
    this.morphMeshes = [];
    this.glb.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh && m.morphTargetDictionary && m.morphTargetInfluences) this.morphMeshes.push(m);
    });
    this.headParts.children.forEach((c) => (c.visible = false));
    this.headParts.add(this.glb);
    this.glb.visible = true;
  }

  resize(width: number, height: number): void {
    const w = Math.max(1, Math.floor(width));
    const h = Math.max(1, Math.floor(height));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  render(): void {
    if (this.state) this.apply(this.state);
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.disposables.forEach((d) => d.dispose());
    this.sphere.dispose();
    this.renderer.dispose();
  }

  // ---------------------------------------------------------------- animation
  private apply(s: AvatarState): void {
    const b = s.blendshapes;
    const g = (k: string) => clamp01(b[k] ?? 0);

    // Head + neck articulation (neck follows 30%, head 70%)
    const p = s.head_pose;
    this.neck.rotation.set(-p.pitch_deg * 0.3 * DEG, p.yaw_deg * 0.3 * DEG, -p.roll_deg * 0.3 * DEG, 'YXZ');
    this.headPivot.rotation.set(-p.pitch_deg * 0.7 * DEG, p.yaw_deg * 0.7 * DEG, -p.roll_deg * 0.7 * DEG, 'YXZ');

    if (this.glb) {
      for (const m of this.morphMeshes) {
        const dict = m.morphTargetDictionary!;
        for (const k in dict) m.morphTargetInfluences![dict[k]] = g(k);
      }
    }

    // Eyes, lids, brows
    const gx = Math.max(-1, Math.min(1, s.eye_gaze.x));
    const gy = Math.max(-1, Math.min(1, s.eye_gaze.y));
    const inner = g('browInnerUp');
    for (const e of this.eyes) {
      const L = e.side === 1 ? 'Left' : 'Right';
      e.ball.rotation.set(-gy * 22 * DEG, gx * 28 * DEG, 0);
      const blink = g(`eyeBlink${L}`);
      const open = 1 - blink;
      e.upper.rotation.x = -open * 65 * DEG;
      e.lower.rotation.x = open * 20 * DEG;
      const down = g(`browDown${L}`);
      const outer = g(`browOuterUp${L}`);
      e.brow.position.y = 0.052 + ((inner + outer) * 0.5 - down) * 0.009;
      e.browPivot.rotation.z = -e.side * (inner - outer) * 0.4 + e.side * down * 0.25;
    }

    // Jaw + mouth
    const jawOpen = g('jawOpen') * (1 - 0.6 * g('mouthClose'));
    const theta = jawOpen * 0.42;
    this.jaw.rotation.set(theta, (g('jawLeft') - g('jawRight')) * 0.12, 0);
    const drop = 0.108 * Math.sin(theta);
    const smileL = g('mouthSmileLeft');
    const smileR = g('mouthSmileRight');
    const smile = (smileL + smileR) / 2;
    const pucker = g('mouthPucker');
    const funnel = g('mouthFunnel');
    const narrow = Math.max(0.25, 1 + smile * 0.2 - pucker * 0.5 - funnel * 0.35);
    const fwd = (pucker + funnel) * 0.012;

    this.upperLip.scale.set(0.022 * narrow, 0.0055 * (1 + funnel * 0.6), 0.0075);
    this.upperLip.position.z = 0.0915 + fwd;
    this.lowerLip.scale.set(0.02 * narrow, 0.0065 * (1 + funnel * 0.6), 0.0085);
    this.lowerLip.position.z = 0.0905 - this.jawHinge.z + fwd;

    const holeH = drop + 0.002 + funnel * 0.01;
    this.cavity.scale.set(0.026 * narrow, holeH / 2, 0.006);
    this.cavity.position.y = -0.064 - holeH / 2 + 0.0005;
    this.teeth.scale.x = 0.018 * narrow;
    this.teeth.visible = drop > 0.004;

    for (const c of this.corners) {
      const sm = c.side === 1 ? smileL : smileR;
      const fr = g(c.side === 1 ? 'mouthFrownLeft' : 'mouthFrownRight');
      c.mesh.position.set(
        c.side * (0.026 * (1 + sm * 0.25) - pucker * 0.012 - funnel * 0.008),
        -0.0645 + sm * 0.01 - fr * 0.008,
        0.087 + (pucker + funnel) * 0.008,
      );
    }
  }
}
