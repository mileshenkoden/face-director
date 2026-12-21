import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from face_director_trainer.rig import (
    ICT_EXPRESSION_53,
    MEDIAPIPE_ARKIT_52,
    MEDIAPIPE_TO_ICT_MAP,
    TriangleBoundGaussians,
    compute_triangle_frames,
    create_synthetic_head_mesh,
    deform_mesh,
    load_ict_facekit_mesh,
    map_mediapipe_to_ict,
    map_mediapipe_to_ict_vector,
    quat_mul_wxyz,
    rotmat_to_quat_wxyz,
    solve_eye_gaze_rotations,
)

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "ict_facekit"


def rot_axis_angle(axis, deg):
    a = torch.tensor(axis, dtype=torch.float32)
    a = a / a.norm()
    th = math.radians(deg)
    K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float32)
    return torch.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def q_equal(a, b, atol=1e-5):
    return torch.allclose(a, b, atol=atol) or torch.allclose(a, -b, atol=atol)


# ---------------- mapping ----------------
def test_name_tables():
    assert len(MEDIAPIPE_ARKIT_52) == 52 and len(set(MEDIAPIPE_ARKIT_52)) == 52
    assert len(ICT_EXPRESSION_53) == 53 and len(set(ICT_EXPRESSION_53)) == 53
    if (ASSETS / "vertex_indices.json").is_file():
        data = json.loads((ASSETS / "vertex_indices.json").read_text())
        assert tuple(data["expressions"]) == ICT_EXPRESSION_53


def test_mapping_all_keys():
    bs = {n: 0.5 for n in MEDIAPIPE_ARKIT_52}
    out = map_mediapipe_to_ict(bs)
    assert set(out) == set(ICT_EXPRESSION_53)
    assert all(v == 0.5 for v in out.values())
    for mp, targets in MEDIAPIPE_TO_ICT_MAP.items():
        assert all(t in ICT_EXPRESSION_53 for t in targets)


def test_mapping_special_cases_and_clamp():
    out = map_mediapipe_to_ict(
        {"browInnerUp": 0.3, "cheekPuff": 0.7, "tongueOut": 1.0, "_neutral": 1.0, "jawOpen": 2.0, "eyeBlinkLeft": -1.0, "mouthSmileRight": 0.4}
    )
    assert out["browInnerUp_L"] == out["browInnerUp_R"] == pytest.approx(0.3)
    assert out["cheekPuff_L"] == out["cheekPuff_R"] == pytest.approx(0.7)
    assert out["jawOpen"] == 1.0 and out["eyeBlink_L"] == 0.0
    assert out["mouthSmile_R"] == pytest.approx(0.4) and out["mouthSmile_L"] == 0.0
    assert "tongueOut" not in out and "_neutral" not in out


def test_mapping_vector():
    v = map_mediapipe_to_ict_vector({"jawOpen": 0.6})
    assert v.dtype == np.float32 and v.shape == (53,)
    assert v[ICT_EXPRESSION_53.index("jawOpen")] == pytest.approx(0.6)
    assert v.sum() == pytest.approx(0.6)


# ---------------- eye gaze ----------------
def test_eye_gaze():
    Rl, Rr = solve_eye_gaze_rotations(0.0, 0.0)
    assert np.allclose(Rl, np.eye(3), atol=1e-6) and np.allclose(Rr, np.eye(3), atol=1e-6)
    Rl, Rr = solve_eye_gaze_rotations(0.5, -0.3)
    for R in (Rl, Rr):
        assert R.shape == (3, 3)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-5)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-5)
    f = Rl @ np.array([0, 0, 1.0])
    assert f[0] > 0 and f[1] < 0 and f[2] > 0
    up = solve_eye_gaze_rotations(0.0, 1.0)[0] @ np.array([0, 0, 1.0])
    assert up[1] == pytest.approx(math.sin(math.radians(20.0)), abs=1e-5)
    # clamping
    a, _ = solve_eye_gaze_rotations(5.0, 0.0)
    b, _ = solve_eye_gaze_rotations(1.0, 0.0)
    assert np.allclose(a, b)


# ---------------- triangle frames / quats ----------------
def test_tbn_det_and_degenerate():
    torch.manual_seed(0)
    mesh = create_synthetic_head_mesh()
    v = torch.from_numpy(mesh.neutral_vertices)
    f = torch.from_numpy(mesh.faces)
    R, c, s = compute_triangle_frames(v, f)
    assert torch.allclose(torch.linalg.det(R), torch.ones(R.shape[0]), atol=1e-4)
    assert torch.allclose(R.transpose(-1, -2) @ R, torch.eye(3).expand_as(R), atol=1e-4)
    assert (s > 0).all() and c.shape == (f.shape[0], 3)

    dv = torch.tensor([[0.0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]])
    df = torch.tensor([[0, 1, 2], [0, 3, 4]])  # zero-area and collinear
    R, _, s = compute_triangle_frames(dv, df)
    assert torch.isfinite(R).all() and torch.allclose(torch.linalg.det(R), torch.ones(2), atol=1e-5)
    assert (s > 0).all()


def test_tri_scale_value():
    v = torch.tensor([[0.0, 0, 0], [2, 0, 0], [0, 2, 0]])
    R, c, s = compute_triangle_frames(v, torch.tensor([[0, 1, 2]]))
    assert s.item() == pytest.approx(2.0)  # sqrt(2*area=4)
    assert torch.allclose(R[0], torch.eye(3), atol=1e-6)


def test_rotmat_to_quat_roundtrip_and_known():
    assert q_equal(rotmat_to_quat_wxyz(torch.eye(3)), torch.tensor([1.0, 0, 0, 0]))
    R = rot_axis_angle([0, 1, 0], 90.0)
    s = math.sqrt(0.5)
    assert q_equal(rotmat_to_quat_wxyz(R), torch.tensor([s, 0, s, 0]))
    # 180 deg rotations exercise non-trace branches
    for axis in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 2, 3]):
        for deg in (180.0, 170.0, 30.0, -75.0):
            Rm = rot_axis_angle(axis, deg)
            q = rotmat_to_quat_wxyz(Rm)
            assert q.norm().item() == pytest.approx(1.0, abs=1e-5)
            w, x, y, z = q.tolist()
            Rq = torch.tensor(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ]
            )
            assert torch.allclose(Rq, Rm, atol=1e-5)


def test_rotmat_to_quat_batch_and_grad():
    Rb = torch.stack([rot_axis_angle([1, 2, 3], d) for d in (10, 100, 179, -120)]).reshape(2, 2, 3, 3)
    Rb.requires_grad_(True)
    q = rotmat_to_quat_wxyz(Rb)
    assert q.shape == (2, 2, 4)
    q.sum().backward()
    assert torch.isfinite(Rb.grad).all()


def test_quat_mul():
    s = math.sqrt(0.5)
    qy90 = torch.tensor([s, 0, s, 0])
    assert q_equal(quat_mul_wxyz(qy90, qy90), torch.tensor([0.0, 0, 1, 0]))
    ident = torch.tensor([1.0, 0, 0, 0])
    assert torch.allclose(quat_mul_wxyz(ident, qy90), qy90)
    # i * j = k
    assert torch.allclose(quat_mul_wxyz(torch.tensor([0.0, 1, 0, 0]), torch.tensor([0.0, 0, 1, 0])), torch.tensor([0.0, 0, 0, 1]))
    # composition matches matrix product
    A, B = rot_axis_angle([1, 0, 0], 40), rot_axis_angle([0, 0.3, 1], -65)
    assert q_equal(quat_mul_wxyz(rotmat_to_quat_wxyz(A), rotmat_to_quat_wxyz(B)), rotmat_to_quat_wxyz(A @ B))


# ---------------- binding ----------------
def _setup(sh_degree=0, gpt=2):
    mesh = create_synthetic_head_mesh()
    v = torch.from_numpy(mesh.neutral_vertices)
    f = torch.from_numpy(mesh.faces)
    g = TriangleBoundGaussians.init_from_mesh(v, f, gaussians_per_triangle=gpt, sh_degree=sh_degree)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(1)
        g.local_offset.copy_(torch.randn(g.local_offset.shape, generator=gen) * 0.005)
        g.local_rot_wxyz.copy_(torch.randn(g.local_rot_wxyz.shape, generator=gen))
    return g, v, f


def test_init_shapes():
    g, v, f = _setup(sh_degree=2, gpt=3)
    N = f.shape[0] * 3
    assert g.tri_idx.shape == (N,) and g.tri_idx.dtype == torch.int64
    assert g.bary_weights.shape == (N, 3) and torch.allclose(g.bary_weights.sum(-1), torch.ones(N), atol=1e-5)
    assert g.rest_tri_scale.shape == (f.shape[0],)
    assert g.sh_rest.shape == (N, 8, 3)
    out = g(v, f)
    assert out["means"].shape == (N, 3) and out["quats"].shape == (N, 4) and out["scales"].shape == (N, 3)
    assert out["opacities"].shape == (N,) and out["sh_rest"].shape == (N, 8, 3) and out["scale_ratio"].shape == (N,)
    assert (out["scales"] > 0).all() and ((out["opacities"] > 0) & (out["opacities"] < 1)).all()
    assert torch.allclose(out["quats"].norm(dim=-1), torch.ones(N), atol=1e-5)
    g0, v0, f0 = _setup(sh_degree=0)
    assert g0.sh_rest is None and g0(v0, f0)["sh_rest"] is None


def test_face_indices_subset():
    mesh = create_synthetic_head_mesh()
    v, f = torch.from_numpy(mesh.neutral_vertices), torch.from_numpy(mesh.faces)
    g = TriangleBoundGaussians.init_from_mesh(v, f, face_indices=torch.tensor([3, 5, 7]))
    assert g.tri_idx.tolist() == [3, 5, 7]


def test_rigid_invariance():
    g, v, f = _setup()
    base = g(v, f)
    R = rot_axis_angle([0.3, 1.0, -0.4], 67.0)
    t = torch.tensor([0.1, -0.2, 0.3])
    out = g(v @ R.T + t, f)
    assert torch.allclose(out["means"], base["means"] @ R.T + t, atol=1e-5)
    assert torch.allclose(out["scales"], base["scales"], atol=1e-6)
    qa = quat_mul_wxyz(rotmat_to_quat_wxyz(R).expand_as(base["quats"]), base["quats"])
    dots = (qa * out["quats"]).sum(-1).abs()
    assert torch.allclose(dots, torch.ones_like(dots), atol=1e-4)


def test_isotropic_scale_equivariance():
    g, v, f = _setup()
    base = g(v, f)
    s = 2.0
    out = g(v * s, f)
    assert torch.allclose(out["means"], base["means"] * s, atol=1e-5)
    assert torch.allclose(out["scales"], base["scales"] * s, atol=1e-5)
    assert torch.allclose(out["scale_ratio"], torch.full_like(out["scale_ratio"], s), atol=1e-4)
    assert torch.allclose(out["quats"].abs(), base["quats"].abs(), atol=1e-4)


def test_deformed_expression_changes_means():
    g, v, f = _setup()
    mesh = create_synthetic_head_mesh()
    base = g(v, f)["means"]
    dv = deform_mesh(mesh, {"jawOpen": 1.0})
    assert not torch.allclose(g(dv, f)["means"], base)


def test_regularization():
    g, v, f = _setup()
    with torch.no_grad():
        g.local_offset.zero_()
        g.local_log_scale.fill_(math.log(0.001))
    assert g.regularization_loss().item() == pytest.approx(0.0, abs=1e-12)
    with torch.no_grad():
        g.local_offset[0, 0] = 0.1
    assert g.regularization_loss().item() > 0
    with torch.no_grad():
        g.local_offset.zero_()
        g.local_log_scale[:, 0] += math.log(100.0)
    loss = g.regularization_loss()
    assert loss.item() > 0
    loss.backward()
    assert g.local_log_scale.grad.abs().sum() > 0


def test_gradient_flow():
    g, v, f = _setup(sh_degree=1)
    out = g(v, f)
    loss = out["means"].sum() + out["quats"].sum() + out["scales"].sum() + out["opacities"].sum() + out["sh_dc"].sum() + out["sh_rest"].sum()
    loss.backward()
    for name, p in g.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_degenerate_triangle_finite_vertex_grad():
    coords = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],  # collapsed
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],  # collinear
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],  # zero e1
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],  # non-degenerate
    ]
    faces = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], dtype=torch.int64)

    vertices = torch.tensor(coords, dtype=torch.float32, requires_grad=True)
    R, centroids, tri_scale = compute_triangle_frames(vertices, faces)
    (R.sum() + centroids.sum() + tri_scale.sum()).backward()
    assert vertices.grad is not None and torch.isfinite(vertices.grad).all()

    g = TriangleBoundGaussians.init_from_mesh(vertices.detach(), faces, gaussians_per_triangle=1, sh_degree=0)
    v2 = torch.tensor(coords, dtype=torch.float32, requires_grad=True)
    out = g(v2, faces)
    (out["means"].sum() + out["quats"].sum() + out["scales"].sum()).backward()
    assert v2.grad is not None and torch.isfinite(v2.grad).all()


# ---------------- deform / synthetic ----------------
def test_synthetic_mesh_and_deform():
    m = create_synthetic_head_mesh()
    assert m.neutral_vertices.dtype == np.float32 and m.faces.dtype == np.int64
    assert m.expression_names == ["jawOpen", "eyeBlink_L", "eyeBlink_R", "mouthSmile_L", "mouthSmile_R"]
    assert m.expression_deltas.shape == (5, m.neutral_vertices.shape[0], 3)
    assert all(np.abs(d).sum() > 0 for d in m.expression_deltas)
    assert m.faces.max() == m.neutral_vertices.shape[0] - 1
    m2 = create_synthetic_head_mesh()
    assert np.array_equal(m.neutral_vertices, m2.neutral_vertices)

    d0 = deform_mesh(m)
    assert d0.dtype == torch.float32 and torch.allclose(d0, torch.from_numpy(m.neutral_vertices))
    d1 = deform_mesh(m, {"jawOpen": 1.0})
    assert torch.allclose(d1 - d0, torch.from_numpy(m.expression_deltas[0]), atol=1e-7)
    # 53-vector in ICT order
    vec = map_mediapipe_to_ict_vector({"jawOpen": 1.0})
    assert torch.allclose(deform_mesh(m, vec), d1)
    assert torch.allclose(deform_mesh(m, torch.from_numpy(vec)), d1)
    # yaw +90: +Z -> +X ; translation
    dy = deform_mesh(m, None, head_pose_deg=(0, 90, 0), translation=(1, 2, 3))
    ref = torch.from_numpy(m.neutral_vertices)
    # R_y(90) maps (x,y,z) -> (z, y, -x)
    exp = torch.stack([ref[:, 2], ref[:, 1], -ref[:, 0]], dim=-1) + torch.tensor([1.0, 2, 3])
    assert torch.allclose(dy, exp, atol=1e-5)
    # pitch +90 about X: (x,y,z) -> (x, -z, y)
    dp = deform_mesh(m, None, head_pose_deg=(90, 0, 0))
    assert torch.allclose(dp, torch.stack([ref[:, 0], -ref[:, 2], ref[:, 1]], dim=-1), atol=1e-5)


# ---------------- real ICT mesh ----------------
@pytest.mark.skipif(not (ASSETS / "generic_neutral_mesh.obj").is_file(), reason="ICT assets missing")
def test_real_ict_mesh():
    m = load_ict_facekit_mesh(ASSETS)
    assert m.neutral_vertices.shape == (26719, 3) and m.neutral_vertices.dtype == np.float32
    assert m.faces.shape == (52220, 3) and m.faces.dtype == np.int64
    assert m.faces.min() == 0 and m.faces.max() == 26718
    assert "jawOpen" in m.expression_names and "eyeBlink_L" in m.expression_names
    assert m.expression_deltas.shape == (len(m.expression_names), 26719, 3)
    jaw = m.expression_deltas[m.expression_names.index("jawOpen")]
    assert np.abs(jaw).max() > 1e-3
    # meters: head height of a real face is ~0.2-0.3 m
    ext = m.neutral_vertices.max(0) - m.neutral_vertices.min(0)
    assert 0.1 < ext.max() < 0.6
    # deterministic fan triangulation: first quad -> (v0,v1,v2),(v0,v2,v3)
    assert m.faces[0, 0] == m.faces[1, 0] and m.faces[0, 2] == m.faces[1, 1]

    dv = deform_mesh(m, {"jawOpen": 1.0, "eyeBlink_L": 1.0})
    assert dv.shape == (26719, 3) and torch.isfinite(dv).all()
    assert not torch.allclose(dv, torch.from_numpy(m.neutral_vertices))
    R, c, s = compute_triangle_frames(dv, torch.from_numpy(m.faces))
    assert torch.allclose(torch.linalg.det(R), torch.ones(R.shape[0]), atol=1e-3)
