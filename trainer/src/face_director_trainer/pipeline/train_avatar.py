"""Differentiable avatar training over Triangle-Bound Gaussians (gsplat on CUDA, soft CPU fallback)."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel

from .capture_ingest import CaptureDatasetMetadata, generate_synthetic_capture_dataset
from .export_bundle import export_avatar_bundle

SH_C0 = 0.28209479177387814


class TrainConfig(BaseModel):
    steps: int = 20
    lr_offset: float = 1e-3
    lr_rot: float = 5e-3
    lr_scale: float = 5e-3
    lr_color: float = 1e-2
    lr_opacity: float = 2e-2
    lambda_ssim: float = 0.2
    lambda_reg: float = 0.05
    sh_degree: int = 0
    backend: Literal["auto", "gsplat", "cpu_soft"] = "auto"
    seed: int = 42
    gaussians_per_triangle: int = 1


class TrainResult(BaseModel):
    initial_loss: float
    final_loss: float
    losses: list[float]
    first_grad_norm: float
    backend: str
    paths: dict[str, str]


# ----------------------------------------------------------------------------- renderers


def render_gsplat(
    gaussians: dict[str, Any],
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    sh_degree: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    try:
        import gsplat  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("gsplat is required for this backend: uv sync --extra cuda") from exc
    sh_dc = gaussians["sh_dc"]
    sh_rest = gaussians.get("sh_rest")
    colors = sh_dc[:, None, :]
    if sh_degree > 0 and sh_rest is not None:
        colors = torch.cat([colors, sh_rest], dim=1)
    rgb, alpha, meta = gsplat.rasterization(
        means=gaussians["means"],
        quats=gaussians["quats"],
        scales=gaussians["scales"],
        opacities=gaussians["opacities"],
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=sh_degree,
    )
    return rgb, alpha, meta


def render_cpu_soft(
    gaussians: dict[str, Any],
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Differentiable isotropic-projected Gaussian splatting with depth-sorted alpha compositing.

    Returns rgb [C,H,W,3] (black background), alpha [C,H,W,1], meta.
    """
    means = gaussians["means"]
    scales = gaussians["scales"]
    opac = gaussians["opacities"]
    color = (gaussians["sh_dc"] * SH_C0 + 0.5).clamp(0.0, 1.0)
    dev = means.device
    ys, xs = torch.meshgrid(
        torch.arange(height, device=dev, dtype=means.dtype) + 0.5,
        torch.arange(width, device=dev, dtype=means.dtype) + 0.5,
        indexing="ij",
    )
    rgbs, alphas = [], []
    for c in range(viewmats.shape[0]):
        vm, k = viewmats[c], Ks[c]
        cam = means @ vm[:3, :3].T + vm[:3, 3]
        z = cam[:, 2].clamp_min(1e-3)
        valid = (cam[:, 2] > 1e-3).to(means.dtype)
        u = cam[:, 0] / z * k[0, 0] + k[0, 2]
        v = cam[:, 1] / z * k[1, 1] + k[1, 2]
        sigma = (scales.mean(dim=-1) * k[0, 0] / z).clamp_min(0.7)
        order = torch.argsort(z)
        u, v, sigma, zs = u[order], v[order], sigma[order], z[order]
        o, col, val = opac[order], color[order], valid[order]
        d2 = (xs[..., None] - u) ** 2 + (ys[..., None] - v) ** 2  # [H,W,N]
        a = (o * val * torch.exp(-0.5 * d2 / sigma**2)).clamp(max=0.99)
        trans = torch.cumprod(1.0 - a, dim=-1)
        trans = torch.cat([torch.ones_like(trans[..., :1]), trans[..., :-1]], dim=-1)
        w = a * trans
        rgbs.append(w @ col)
        alphas.append(w.sum(dim=-1, keepdim=True))
    return torch.stack(rgbs), torch.stack(alphas), {"backend": "cpu_soft"}


# ----------------------------------------------------------------------------- losses


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """(1 - SSIM) / 2 with a 5x5 box window. Inputs [B,H,W,3] or [B,3,H,W] in [0,1]."""
    if pred.shape[-1] == 3:
        pred, target = pred.permute(0, 3, 1, 2), target.permute(0, 3, 1, 2)
    c1, c2 = 0.01**2, 0.03**2
    pool = lambda x: F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)  # noqa: E731
    mu_p, mu_t = pool(pred), pool(target)
    var_p = pool(pred * pred) - mu_p**2
    var_t = pool(target * target) - mu_t**2
    cov = pool(pred * target) - mu_p * mu_t
    s = ((2 * mu_p * mu_t + c1) * (2 * cov + c2)) / ((mu_p**2 + mu_t**2 + c1) * (var_p + var_t + c2))
    return ((1.0 - s) / 2.0).mean()


# ----------------------------------------------------------------------------- training


def _load_views(
    dataset: CaptureDatasetMetadata, dataset_dir: Path, device: torch.device
) -> list[dict[str, Any]]:
    by_group: dict[tuple[Any, ...], list[tuple[Any, Any, torch.Tensor]]] = defaultdict(list)
    for fr in dataset.frames:
        cam = dataset.cameras[fr.camera_id]
        arr = (
            np.asarray(Image.open(Path(dataset_dir) / fr.image_relpath).convert("RGB"), dtype=np.float32)
            / 255.0
        )
        h, w = arr.shape[:2]
        if (w, h) != (cam.intrinsics.width, cam.intrinsics.height):
            raise ValueError(
                f"{fr.image_relpath} size {(w, h)} != camera {fr.camera_id} intrinsics {(cam.intrinsics.width, cam.intrinsics.height)}"
            )
        key = (
            fr.frame_idx,
            w,
            h,
            tuple(fr.head_pose_deg),
            tuple(fr.head_translation),
            tuple(sorted(fr.blendshapes.items())),
        )
        by_group[key].append((fr, cam, torch.from_numpy(arr)))
    views = []
    for key in sorted(by_group, key=lambda k: (k[0], k[1], k[2])):
        items = sorted(by_group[key], key=lambda it: it[0].camera_id)
        frs = [it[0] for it in items]
        cams = [it[1] for it in items]
        imgs = [it[2] for it in items]
        views.append(
            {
                "frame_idx": frs[0].frame_idx,
                "frame": frs[0],
                "target": torch.stack(imgs).to(device),
                "viewmats": torch.from_numpy(np.stack([c.to_viewmat() for c in cams])).to(device),
                "Ks": torch.from_numpy(np.stack([c.intrinsics.to_matrix() for c in cams])).to(device),
                "w": cams[0].intrinsics.width,
                "h": cams[0].intrinsics.height,
            }
        )
    return views


def train_avatar(
    mesh: Any,
    dataset: CaptureDatasetMetadata,
    dataset_dir: Path,
    output_dir: Path,
    config: TrainConfig,
) -> TrainResult:
    from ..rig import TriangleBoundGaussians, deform_mesh, map_mediapipe_to_ict

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    backend = config.backend
    if backend == "auto":
        backend = "cpu_soft"
        if torch.cuda.is_available():
            try:
                import gsplat  # type: ignore[import-not-found]  # noqa: F401

                backend = "gsplat"
            except ImportError:
                pass
    device = torch.device("cuda" if backend == "gsplat" else "cpu")

    neutral = torch.as_tensor(np.asarray(mesh.neutral_vertices), dtype=torch.float32)
    faces = torch.as_tensor(np.asarray(mesh.faces), dtype=torch.long)
    model = TriangleBoundGaussians.init_from_mesh(
        neutral,
        faces,
        gaussians_per_triangle=config.gaussians_per_triangle,
        sh_degree=config.sh_degree,
    ).to(device)
    faces_d = faces.to(device)

    groups = [
        ([model.local_offset], config.lr_offset),
        ([model.local_rot_wxyz], config.lr_rot),
        ([model.local_log_scale], config.lr_scale),
        ([model.sh_dc] + ([model.sh_rest] if model.sh_rest is not None else []), config.lr_color),
        ([model.logit_opacity], config.lr_opacity),
    ]
    opt = torch.optim.Adam([{"params": p, "lr": lr} for p, lr in groups])
    views = _load_views(dataset, dataset_dir, device)
    if not views:
        raise ValueError("dataset contains no frames")

    def render(g: dict[str, Any], view: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        if backend == "gsplat":
            rgb, alpha, _ = render_gsplat(
                g, view["viewmats"], view["Ks"], view["w"], view["h"], config.sh_degree
            )
        else:
            rgb, alpha, _ = render_cpu_soft(g, view["viewmats"], view["Ks"], view["w"], view["h"])
        return rgb, alpha

    def deformed(view: dict[str, Any]) -> torch.Tensor:
        fr = view["frame"]
        with torch.no_grad():
            verts = deform_mesh(
                mesh,
                ict_weights=map_mediapipe_to_ict(fr.blendshapes),
                head_pose_deg=fr.head_pose_deg,
                translation=fr.head_translation,
                device=str(device),
            )
        return verts.detach().to(device)

    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for v in views:
        v["verts"] = deformed(v)
        by_frame[v["frame_idx"]].append(v)
    frame_groups = [by_frame[idx] for idx in sorted(by_frame)]

    def frame_loss(group: list[dict[str, Any]]) -> torch.Tensor:
        total_cams = sum(v["target"].shape[0] for v in group)
        img_loss = torch.zeros((), device=device)
        for v in group:
            g = model(v["verts"], faces_d)
            rgb, _ = render(g, v)
            l1 = (rgb - v["target"]).abs().mean()
            view_loss = (1.0 - config.lambda_ssim) * l1 + config.lambda_ssim * ssim_loss(rgb, v["target"])
            img_loss = img_loss + (v["target"].shape[0] / total_cams) * view_loss
        return img_loss + config.lambda_reg * model.regularization_loss()

    def evaluate() -> float:
        with torch.no_grad():
            return float(np.mean([frame_loss(grp).item() for grp in frame_groups]))

    initial = evaluate()
    losses = [initial]
    first_grad = 0.0
    for step in range(config.steps):
        grp = frame_groups[step % len(frame_groups)]
        opt.zero_grad(set_to_none=True)
        loss = frame_loss(grp)
        loss.backward()
        if step == 0:
            first_grad = math.sqrt(
                sum(float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None)
            )
        opt.step()
        losses.append(float(loss.item()))
    final = evaluate()
    losses.append(final)
    print(f"[train_avatar] backend={backend} initial_loss={initial:.5f} final_loss={final:.5f}")

    model.eval()
    paths = export_avatar_bundle(model.cpu(), mesh, Path(output_dir), sh_degree=config.sh_degree)
    return TrainResult(
        initial_loss=initial,
        final_loss=final,
        losses=losses,
        first_grad_norm=first_grad,
        backend=backend,
        paths={k: str(p) for k, p in paths.items()},
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a Triangle-Bound Gaussian avatar")
    ap.add_argument("--synthetic-test", action="store_true")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--backend", choices=["auto", "gsplat", "cpu_soft"], default="auto")
    args = ap.parse_args()
    if not args.synthetic_test:
        ap.error("only --synthetic-test is supported from the CLI at present")
    from ..rig import create_synthetic_head_mesh

    mesh = create_synthetic_head_mesh()
    ds_dir = args.output_dir / "dataset"
    ds = generate_synthetic_capture_dataset(ds_dir, mesh=mesh)
    res = train_avatar(
        mesh, ds, ds_dir, args.output_dir / "bundle", TrainConfig(steps=args.steps, backend=args.backend)
    )
    print(res.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
