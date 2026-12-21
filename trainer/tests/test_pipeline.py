from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from face_director_trainer.pipeline import (
    SpzCloud,
    TrainConfig,
    export_avatar_bundle,
    generate_synthetic_capture_dataset,
    read_rig_bin,
    read_spz_v3,
    render_gsplat,
    train_avatar,
    write_spz_v3,
)


def _rand_quats(rng: np.random.Generator, n: int) -> np.ndarray:
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(np.sum(a * b, axis=1)).clip(0, 1)
    return np.degrees(2 * np.arccos(d))


@pytest.mark.parametrize("deg,k", [(0, 0), (1, 3)])
def test_spz_roundtrip(tmp_path: Path, deg: int, k: int) -> None:
    rng = np.random.default_rng(0)
    n = 200
    pos = rng.uniform(-1.5, 1.5, size=(n, 3)).astype(np.float32)
    pos[0] = [-0.1, -1.0, 0.0001]
    cloud = SpzCloud(
        positions=pos,
        log_scales=rng.uniform(-6, -2, size=(n, 3)).astype(np.float32),
        quats_wxyz=_rand_quats(rng, n).astype(np.float32),
        logit_alpha=rng.uniform(-3, 3, size=n).astype(np.float32),
        sh_dc=rng.uniform(-1.5, 1.5, size=(n, 3)).astype(np.float32),
        sh_rest=rng.uniform(-0.9, 0.9, size=(n, k, 3)).astype(np.float32) if k else None,
        sh_degree=deg,
    )
    p = write_spz_v3(tmp_path / "a.spz", cloud)
    out = read_spz_v3(p)
    assert out.num_points == n and out.sh_degree == deg
    assert np.abs(out.positions - pos).max() <= 0.5 / 4096 + 1e-6
    assert np.abs(out.log_scales - cloud.log_scales).max() <= 0.5 / 16 + 1e-5
    a0 = 1 / (1 + np.exp(-cloud.logit_alpha))
    a1 = 1 / (1 + np.exp(-out.logit_alpha))
    assert np.abs(a0 - a1).max() <= 0.5 / 255 + 1e-4
    assert np.abs(out.sh_dc - cloud.sh_dc).max() <= 0.5 / (255 * 0.15) + 1e-4
    assert _angle_deg(out.quats_wxyz, cloud.quats_wxyz).max() < 1.0
    if k:
        assert np.abs(out.sh_rest - cloud.sh_rest).max() <= 0.5 / 128 + 1e-5
    else:
        assert out.sh_rest is None


def test_spz_header_and_edge_quats(tmp_path: Path) -> None:
    import gzip
    import struct

    q = np.array([[1, 0, 0, 0], [0, 0, 0, -1], [-0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
    n = 3
    cloud = SpzCloud(
        np.array([[-8.0, 0, 8.0]] * n, dtype=np.float32), np.full((n, 3), -4.0, np.float32), q,
        np.zeros(n, np.float32), np.zeros((n, 3), np.float32),
    )
    p = write_spz_v3(tmp_path / "e.spz", cloud, antialiased=True)
    raw = gzip.open(p).read()
    assert struct.unpack("<IIIBBBB", raw[:16]) == (0x5053474E, 3, 3, 0, 12, 1, 0)
    assert len(raw) == 16 + n * (9 + 1 + 3 + 3 + 4)
    out = read_spz_v3(p)
    assert _angle_deg(out.quats_wxyz, q / np.linalg.norm(q, axis=1, keepdims=True)).max() < 1.0
    assert np.allclose(out.positions[:, 0], -8.0) and np.allclose(out.positions[:, 2], 8.0)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory):
    from face_director_trainer.rig import create_synthetic_head_mesh

    root = tmp_path_factory.mktemp("train")
    mesh = create_synthetic_head_mesh()
    ds = generate_synthetic_capture_dataset(root / "ds", num_frames=3, mesh=mesh)
    res = train_avatar(mesh, ds, root / "ds", root / "out", TrainConfig(steps=6, backend="cpu_soft"))
    return mesh, ds, res, root


def test_dataset(trained) -> None:
    _, ds, _, root = trained
    assert set(ds.cameras) == {"front", "side45"}
    assert len(ds.frames) == 6
    assert (root / "ds" / "dataset.json").exists()
    assert (root / "ds" / ds.frames[0].image_relpath).exists()


def test_train_and_bundle(trained) -> None:
    mesh, _, res, root = trained
    assert all(np.isfinite(res.losses))
    assert res.final_loss < res.initial_loss
    assert res.first_grad_norm > 0
    out = root / "out"
    for name in ("avatar.spz", "rig.bin", "manifest.json"):
        assert (out / name).exists()
    man = json.loads((out / "manifest.json").read_text())
    rig = read_rig_bin(out / "rig.bin")
    assert np.allclose(rig["neutral_vertices"], mesh.neutral_vertices, atol=1e-6)
    assert np.array_equal(rig["faces"], mesh.faces)
    assert rig["expression_deltas"].dtype == np.float16
    assert man["expression_names"] == list(mesh.expression_names)
    assert man["counts"]["gaussians"] == len(rig["tri_idx"])
    raw = (out / "rig.bin").read_bytes()
    assert raw[:4] == b"FDRG"
    assert man["files"]["rig.bin"]["sha256"] == hashlib.sha256(raw).hexdigest()
    spz_bytes = (out / "avatar.spz").read_bytes()
    assert man["files"]["avatar.spz"]["sha256"] == hashlib.sha256(spz_bytes).hexdigest()
    for name, sec in man["files"]["rig.bin"]["sections"].items():
        a = np.frombuffer(raw, dtype=sec["dtype"], count=int(np.prod(sec["shape"])), offset=sec["offset"])
        assert np.array_equal(a.reshape(sec["shape"]), rig[name]), name
    cloud = read_spz_v3(out / "avatar.spz")
    assert cloud.num_points == man["counts"]["gaussians"]


def test_render_gsplat_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict = {}

    def fake_rasterization(**kw):
        seen.update(kw)
        c = kw["viewmats"].shape[0]
        return torch.zeros(c, kw["height"], kw["width"], 3), torch.zeros(c, kw["height"], kw["width"], 1), {}

    monkeypatch.setitem(sys.modules, "gsplat", types.SimpleNamespace(rasterization=fake_rasterization))
    n = 5
    g = {
        "means": torch.zeros(n, 3), "quats": torch.ones(n, 4), "scales": torch.ones(n, 3),
        "opacities": torch.ones(n), "sh_dc": torch.zeros(n, 3), "sh_rest": None,
    }
    rgb, alpha, _ = render_gsplat(g, torch.eye(4).repeat(2, 1, 1), torch.eye(3).repeat(2, 1, 1), 16, 12, 0)
    assert set(seen) == {
        "means", "quats", "scales", "opacities", "colors", "viewmats", "Ks", "width", "height", "sh_degree",
    }
    assert seen["colors"].shape == (n, 1, 3) and seen["sh_degree"] == 0
    assert rgb.shape == (2, 12, 16, 3) and alpha.shape == (2, 12, 16, 1)


def test_mismatched_resolutions_and_translation(tmp_path: Path) -> None:
    from face_director_trainer.rig import create_synthetic_head_mesh

    mesh = create_synthetic_head_mesh()
    ds_dir = tmp_path / "ds"
    ds = generate_synthetic_capture_dataset(
        ds_dir,
        num_frames=2,
        mesh=mesh,
        camera_resolutions={"front": (48, 48), "side45": (64, 36)},
    )
    assert ds.cameras["front"].intrinsics.width == 48 and ds.cameras["front"].intrinsics.height == 48
    assert ds.cameras["side45"].intrinsics.width == 64 and ds.cameras["side45"].intrinsics.height == 36
    for fr in ds.frames:
        fr.head_translation = (0.01, -0.005, 0.02)
    res = train_avatar(mesh, ds, ds_dir, tmp_path / "out", TrainConfig(steps=4, backend="cpu_soft"))
    assert all(np.isfinite(res.losses))
    assert res.first_grad_norm > 0
    assert res.final_loss < res.initial_loss


def test_export_normalizes_local_rot_and_manifest_rig_math(tmp_path: Path) -> None:
    from face_director_trainer.rig import TriangleBoundGaussians, create_synthetic_head_mesh

    mesh = create_synthetic_head_mesh()
    model = TriangleBoundGaussians.init_from_mesh(
        torch.as_tensor(mesh.neutral_vertices), torch.as_tensor(mesh.faces)
    )
    with torch.no_grad():
        model.local_rot_wxyz.mul_(3.7)
    paths = export_avatar_bundle(model, mesh, tmp_path)
    rig = read_rig_bin(paths["rig.bin"])
    norms = np.linalg.norm(rig["local_rot_wxyz"], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    man = json.loads(paths["manifest.json"].read_text())
    assert man["rig_math"] == {
        "tbn_columns": ["T", "B", "N"],
        "tri_scale": "sqrt(2 * area)",
        "scale_ratio_clamp": [0.1, 10.0],
        "pose_convention": "world_space_yxz_deg_no_selfie_flip",
        "quaternion_order_rig_bin": "wxyz",
        "quaternion_order_spz_v3": "xyzw_smallest_three",
    }
    assert man["mediapipe_to_ict_map"]["jawOpen"] == ["jawOpen"]
    assert man["mediapipe_to_ict_map"]["browInnerUp"] == ["browInnerUp_L", "browInnerUp_R"]


def test_gaze_x_sign_matches_mediapipe_tracker() -> None:
    from face_director_trainer.pipeline.capture_ingest import _gaze_from_blendshapes

    assert _gaze_from_blendshapes({"eyeLookOutLeft": 1.0}) == pytest.approx((0.5, 0.0))
    assert _gaze_from_blendshapes({"eyeLookInLeft": 1.0}) == pytest.approx((-0.5, 0.0))
    assert _gaze_from_blendshapes({"eyeLookInRight": 1.0}) == pytest.approx((0.5, 0.0))
    assert _gaze_from_blendshapes({"eyeLookOutRight": 1.0}) == pytest.approx((-0.5, 0.0))
    assert _gaze_from_blendshapes({"eyeLookUpLeft": 1.0, "eyeLookUpRight": 1.0}) == pytest.approx((0.0, 1.0))
    assert _gaze_from_blendshapes({"eyeLookDownLeft": 1.0, "eyeLookDownRight": 1.0}) == pytest.approx((0.0, -1.0))


def test_pipeline_lazy_imports_no_eager_submodules() -> None:
    # Importing the package must not eagerly import train_avatar into sys.modules (avoids runpy RuntimeWarning).
    code = (
        "import sys, face_director_trainer.pipeline as p; "
        "assert 'face_director_trainer.pipeline.train_avatar' not in sys.modules; "
        "assert 'train_avatar' in p.__all__"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_mediapipe_matrix_to_world_pose_multi_camera() -> None:
    from face_director_trainer.pipeline import look_at_viewmat, mediapipe_matrix_to_world_pose
    from face_director_trainer.rig.ict_mapping import _euler_yxz_matrix

    f_cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0])
    v_front = look_at_viewmat(0.0, distance=0.6)
    v_side = look_at_viewmat(45.0, distance=0.6)

    # Neutral face at world origin must yield zero pose and zero translation from both cameras.
    for vm in (v_front, v_side):
        m_gl_cm = f_cv_to_gl @ vm
        m_gl_cm[:3, 3] *= 100.0
        pose, trans = mediapipe_matrix_to_world_pose(m_gl_cm, vm)
        assert pose == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)
        assert trans == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)

    # Arbitrary world pose (R_w, t_w) projected into both cameras recovers the exact same world pose.
    target_pose = (12.5, -18.0, 7.25)
    target_trans = (0.03, -0.02, 0.04)
    m_world = np.eye(4, dtype=np.float64)
    m_world[:3, :3] = _euler_yxz_matrix(*target_pose)
    m_world[:3, 3] = target_trans

    m_gl_front = f_cv_to_gl @ v_front @ m_world
    m_gl_front[:3, 3] *= 100.0
    m_gl_side = f_cv_to_gl @ v_side @ m_world
    m_gl_side[:3, 3] *= 100.0

    pose_f, trans_f = mediapipe_matrix_to_world_pose(m_gl_front, v_front)
    pose_s, trans_s = mediapipe_matrix_to_world_pose(m_gl_side, v_side)

    assert pose_f == pytest.approx(target_pose, abs=1e-3)
    assert trans_f == pytest.approx(target_trans, abs=1e-3)
    assert pose_s == pytest.approx(target_pose, abs=1e-3)
    assert trans_s == pytest.approx(target_trans, abs=1e-3)
    assert pose_f == pytest.approx(pose_s, abs=1e-5)
    assert trans_f == pytest.approx(trans_s, abs=1e-5)
