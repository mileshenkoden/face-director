"""Triangle-frame 3D Gaussian binding. Right-handed, Y-up, +Z forward; quaternions are wxyz."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_triangle_frames(
    vertices: torch.Tensor, faces: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (R_tri [F,3,3], centroids [F,3], tri_scale [F]); columns of R_tri are (t, b, n)."""
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    cr = torch.cross(e1, e2, dim=-1)
    min_sq = torch.finfo(vertices.dtype).tiny
    cr_len = torch.sqrt((cr * cr).sum(dim=-1, keepdim=True).clamp_min(min_sq))
    e1_len = torch.sqrt((e1 * e1).sum(dim=-1, keepdim=True).clamp_min(min_sq))
    degenerate = (cr_len <= eps) | (e1_len <= eps)

    t = e1 / e1_len.clamp(min=eps)
    n = cr / cr_len.clamp(min=eps)
    b = torch.cross(n, t, dim=-1)
    b_len = torch.sqrt((b * b).sum(dim=-1, keepdim=True).clamp_min(min_sq))
    b = b / b_len.clamp(min=eps)

    eye = torch.eye(3, dtype=vertices.dtype, device=vertices.device)
    t = torch.where(degenerate, eye[0].expand_as(t), t)
    b = torch.where(degenerate, eye[1].expand_as(b), b)
    n = torch.where(degenerate, eye[2].expand_as(n), n)

    R = torch.stack([t, b, n], dim=-1)
    centroids = (v0 + v1 + v2) / 3.0
    area = 0.5 * cr_len.squeeze(-1)
    tri_scale = torch.sqrt((2.0 * area).clamp_min(eps * eps))
    return R, centroids, tri_scale


def rotmat_to_quat_wxyz(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Shepperd-style stable conversion [..., 3, 3] -> [..., 4] wxyz (unit, w-sign not canonicalised)."""
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    sq = torch.stack(
        [1 + r00 + r11 + r22, 1 + r00 - r11 - r22, 1 - r00 + r11 - r22, 1 - r00 - r11 + r22], dim=-1
    ).clamp(min=0.0)
    # Candidates equal 4 * q_k * q (q_k = k-th component), one per row.
    cands = torch.stack(
        [
            torch.stack([sq[..., 0], r21 - r12, r02 - r20, r10 - r01], dim=-1),
            torch.stack([r21 - r12, sq[..., 1], r10 + r01, r02 + r20], dim=-1),
            torch.stack([r02 - r20, r10 + r01, sq[..., 2], r21 + r12], dim=-1),
            torch.stack([r10 - r01, r02 + r20, r21 + r12, sq[..., 3]], dim=-1),
        ],
        dim=-2,
    )  # [..., 4, 4]
    best = sq.argmax(dim=-1)
    onehot = F.one_hot(best, 4).to(R.dtype)
    chosen = (cands * onehot[..., None]).sum(dim=-2)  # [..., 4]
    denom = (sq * onehot).sum(dim=-1, keepdim=True).clamp(min=eps).sqrt() * 2.0  # = 4*q_k
    q = chosen / denom
    return q / q.norm(dim=-1, keepdim=True).clamp(min=eps)


def quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product q1 * q2, wxyz."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


class TriangleBoundGaussians(nn.Module):
    """Gaussians rigidly attached to mesh triangles via barycentric position + local frame offsets."""

    def __init__(
        self,
        tri_idx: torch.Tensor,
        bary_weights: torch.Tensor,
        rest_tri_scale: torch.Tensor,
        local_offset: torch.Tensor,
        local_rot_wxyz: torch.Tensor,
        local_log_scale: torch.Tensor,
        logit_opacity: torch.Tensor,
        sh_dc: torch.Tensor,
        sh_rest: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("tri_idx", tri_idx.long())
        self.register_buffer("bary_weights", bary_weights.float())
        self.register_buffer("rest_tri_scale", rest_tri_scale.float())
        self.local_offset = nn.Parameter(local_offset.float())
        self.local_rot_wxyz = nn.Parameter(local_rot_wxyz.float())
        self.local_log_scale = nn.Parameter(local_log_scale.float())
        self.logit_opacity = nn.Parameter(logit_opacity.float())
        self.sh_dc = nn.Parameter(sh_dc.float())
        self.sh_rest = nn.Parameter(sh_rest.float()) if sh_rest is not None else None

    @property
    def num_gaussians(self) -> int:
        return int(self.tri_idx.shape[0])

    @classmethod
    def init_from_mesh(
        cls,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        gaussians_per_triangle: int = 1,
        sh_degree: int = 0,
        face_indices: torch.Tensor | None = None,
    ) -> "TriangleBoundGaussians":
        device = vertices.device
        faces = faces.long()
        _, _, tri_scale = compute_triangle_frames(vertices, faces)
        fi = torch.arange(faces.shape[0], device=device) if face_indices is None else face_indices.long().to(device)
        G = int(gaussians_per_triangle)
        tri_idx = fi.repeat_interleave(G)
        N = tri_idx.shape[0]
        if G == 1:
            bary = torch.full((N, 3), 1.0 / 3.0, device=device)
        else:
            gen = torch.Generator().manual_seed(0)
            u = torch.rand(N, 2, generator=gen)
            flip = u.sum(-1) > 1.0
            u = torch.where(flip[:, None], 1.0 - u, u)
            bary = torch.cat([1.0 - u.sum(-1, keepdim=True), u], dim=-1).to(device)
        # Gaussian extent ~ half the triangle size, shared among G gaussians.
        init_scale = (0.5 * tri_scale[tri_idx] / (G ** 0.5)).clamp(min=1e-6)
        log_scale = init_scale.log()[:, None].repeat(1, 3)
        rot = torch.zeros(N, 4, device=device)
        rot[:, 0] = 1.0
        K = (sh_degree + 1) ** 2 - 1
        sh_rest = torch.zeros(N, K, 3, device=device) if sh_degree > 0 else None
        return cls(
            tri_idx=tri_idx,
            bary_weights=bary,
            rest_tri_scale=tri_scale.detach().clone(),
            local_offset=torch.zeros(N, 3, device=device),
            local_rot_wxyz=rot,
            local_log_scale=log_scale,
            logit_opacity=torch.zeros(N, device=device),
            sh_dc=torch.full((N, 3), 0.5, device=device),
            sh_rest=sh_rest,
        )

    def forward(self, deformed_vertices: torch.Tensor, faces: torch.Tensor) -> dict[str, torch.Tensor]:
        faces = faces.long()
        R_tri, _, tri_scale = compute_triangle_frames(deformed_vertices, faces)
        f = faces[self.tri_idx]  # [N, 3]
        w = self.bary_weights
        p_bary = (
            w[:, 0:1] * deformed_vertices[f[:, 0]]
            + w[:, 1:2] * deformed_vertices[f[:, 1]]
            + w[:, 2:3] * deformed_vertices[f[:, 2]]
        )
        ratio = (tri_scale[self.tri_idx] / self.rest_tri_scale[self.tri_idx].clamp(min=1e-8)).clamp(0.1, 10.0)
        R = R_tri[self.tri_idx]
        means = p_bary + (R @ (self.local_offset * ratio[:, None]).unsqueeze(-1)).squeeze(-1)
        q_tri = rotmat_to_quat_wxyz(R)
        q_loc = F.normalize(self.local_rot_wxyz, dim=-1, eps=1e-8)
        quats = F.normalize(quat_mul_wxyz(q_tri, q_loc), dim=-1, eps=1e-8)
        scales = torch.exp(self.local_log_scale) * ratio[:, None]
        return {
            "means": means,
            "quats": quats,
            "scales": scales,
            "opacities": torch.sigmoid(self.logit_opacity),
            "sh_dc": self.sh_dc,
            "sh_rest": self.sh_rest,
            "scale_ratio": ratio,
        }

    def regularization_loss(self, max_offset: float = 0.015, max_anisotropy: float = 3.0) -> torch.Tensor:
        off = self.local_offset.norm(dim=-1)
        off_pen = F.relu(off - max_offset).pow(2).mean()
        ls = self.local_log_scale
        aniso = torch.exp(ls.max(dim=-1).values - ls.min(dim=-1).values)
        aniso_pen = F.relu(aniso - max_anisotropy).pow(2).mean()
        return off_pen + aniso_pen
