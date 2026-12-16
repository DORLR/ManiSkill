"""DreamIn v2 training offset sampler `DiskErrorSampler` (area-uniform lateral disk of radius `EPS_LAT_RADIUS_MM`,
4-quadrant balanced; uniform axial `+-EPS_AX_MM`; isotropic 3D rotation vector with uniform magnitude in
`[0, EPS_ROT_MM]` at `ROT_LEVER_MM`, i.e., `<= ~2.53 deg` total tilt).
"""
from __future__ import annotations

import math
import operator

import numpy as np
import torch

from blindins.core import EPS_AX_MM, EPS_LAT_LAW, EPS_LAT_RADIUS_MM, EPS_LAT_SIGMA_MM, EPS_ROT_MM, ROT_LEVER_MM

_QUAD_SIGN = ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0))   # quadrant q covers angles [q, q + 1] x 90 deg


class DiskErrorSampler:
    """Training-time offset sampler `eps` (H* relative to the policy frame g), all units mm.

    eps[0]   ~ U(-EPS_AX_MM, EPS_AX_MM)
    eps[1:3] ~ area-uniform disk of radius EPS_LAT_RADIUS_MM with balanced quadrant assignment
    eps[3:6] ~ isotropic 3D direction on S^2 with magnitude U(0, EPS_ROT_MM) (rotvec x ROT_LEVER_MM)
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        lat_radius_mm: float = EPS_LAT_RADIUS_MM,
        ax_mm: float = EPS_AX_MM,
        rot_mm: float = EPS_ROT_MM,
        lat_law: str | None = None,
    ):
        # HANDOFF 17-Q: lateral law "disk" (area-uniform, radius lat_radius_mm) or "gauss" (N(0, EPS_LAT_SIGMA_MM^2)
        # per axis, redrawn beyond lat_radius_mm); None = the PIPER_EPS17 default (core.EPS_LAT_LAW)
        self.lat_law = EPS_LAT_LAW if lat_law is None else str(lat_law)
        if self.lat_law not in ("disk", "gauss"):
            raise ValueError(f"lat_law must be 'disk' or 'gauss', got {lat_law!r}")
        self.lat_sigma_mm = float(EPS_LAT_SIGMA_MM)
        for name, v in (("lat_radius_mm", lat_radius_mm), ("ax_mm", ax_mm), ("rot_mm", rot_mm)):
            if not (math.isfinite(float(v)) and float(v) >= 0.0):
                raise ValueError(f"{name} must be finite >= 0, got {v}")
        self.device = torch.device(device)
        self.lat_radius_mm = float(lat_radius_mm)
        self.ax_mm = float(ax_mm)
        self.rot_mm = float(rot_mm)

    def describe(self) -> dict:
        lat = ({"kind": "area_uniform_lateral_disk_4quad", "lat_radius_mm": self.lat_radius_mm}
               if self.lat_law == "disk" else
               {"kind": "gauss_lateral_capped_4quad", "lat_sigma_mm": self.lat_sigma_mm,
                "lat_cap_mm": self.lat_radius_mm, "source": "HANDOFF 17-Q wrist-camera measurement"})
        return {
            **lat,
            "ax_half_range_mm": self.ax_mm,
            "rot_kind": "uniform_radius_sphere_3d",
            "rot_max_norm_mm_at_lever": self.rot_mm,
            "rot_max_deg_at_lever": round(math.degrees(self.rot_mm / float(ROT_LEVER_MM)), 2),
            "rot_lever_mm": float(ROT_LEVER_MM),
        }

    def sample_torch(self, port_assign: torch.Tensor, quad_assign: torch.Tensor | None = None) -> torch.Tensor:
        """Return `(B, 6)` float32 eps. `port_assign` only sets the batch size (distribution is port-agnostic)."""
        if port_assign.ndim != 1:
            raise ValueError(f"port_assign must be 1D, got shape={tuple(port_assign.shape)}")
        B = int(port_assign.shape[0])
        if B == 0:
            return torch.empty((0, 6), dtype=torch.float32, device=self.device)
        if quad_assign is not None:
            if quad_assign.ndim != 1 or int(quad_assign.shape[0]) != B or quad_assign.is_floating_point():
                raise ValueError("quad_assign must be a 1D integer tensor of length B")
            q = torch.remainder(quad_assign.to(self.device), 4).to(torch.float32)
        else:
            q0 = int(torch.randint(0, 4, (), device=self.device).item())
            q = torch.remainder(torch.randperm(B, device=self.device) + q0, 4).to(torch.float32)
        if self.lat_law == "disk":
            r = self.lat_radius_mm * torch.sqrt(torch.rand((B,), device=self.device))
            th = (q + torch.rand((B,), device=self.device)) * (0.5 * math.pi)
        else:
            lat = self._gauss_lat_torch(B)
            sgn = torch.tensor(_QUAD_SIGN, dtype=torch.float32, device=self.device)[q.long()]
            lat = lat * sgn
        # Isotropic 3D rotation vector with uniform magnitude in [0, rot_mm] (never exceeds 4 deg strict limit)
        u_dir = torch.randn((B, 3), device=self.device)
        u_norm = torch.linalg.norm(u_dir, dim=-1, keepdim=True)
        fallback = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)
        u_unit = torch.where(u_norm > 1e-8, u_dir / u_norm.clamp(min=1e-8), fallback)
        r_rot = torch.rand((B, 1), device=self.device) * self.rot_mm
        out = torch.empty((B, 6), dtype=torch.float32, device=self.device)
        out[:, 0] = (torch.rand((B,), device=self.device) * 2.0 - 1.0) * self.ax_mm
        if self.lat_law == "disk":
            out[:, 1] = r * torch.cos(th)
            out[:, 2] = r * torch.sin(th)
        else:
            out[:, 1:3] = lat
        out[:, 3:] = u_unit * r_rot
        return out

    def _gauss_lat_torch(self, B: int) -> torch.Tensor:
        """|N(0, sigma^2)| per lateral axis (signs set by the quadrant), redrawn while the norm exceeds the cap."""
        lat = torch.randn((B, 2), device=self.device).abs() * self.lat_sigma_mm
        bad = torch.linalg.norm(lat, dim=-1) > self.lat_radius_mm
        while bool(bad.any()):
            n = int(bad.sum())
            lat[bad] = torch.randn((n, 2), device=self.device).abs() * self.lat_sigma_mm
            bad = torch.linalg.norm(lat, dim=-1) > self.lat_radius_mm
        return lat

    def sample_np(self, port_id: int, rng: np.random.Generator, quad_id: int | None = None) -> np.ndarray:
        """Return one `(6,)` float64 eps for real PhysX collection workers (port-agnostic distribution)."""
        if isinstance(port_id, bool):
            raise ValueError("port_id must be an integer, not bool")
        operator.index(port_id)
        if quad_id is None:
            q = int(rng.integers(0, 4))
        else:
            if isinstance(quad_id, bool):
                raise ValueError("quad_id must be an integer, not bool")
            q = operator.index(quad_id) % 4
        if self.lat_law == "disk":
            r = self.lat_radius_mm * math.sqrt(float(rng.random()))
            th = (q + float(rng.random())) * (0.5 * math.pi)
        else:   # HANDOFF 17-Q
            while True:
                ly, lz = abs(float(rng.standard_normal())) * self.lat_sigma_mm, abs(float(rng.standard_normal())) * self.lat_sigma_mm
                if math.hypot(ly, lz) <= self.lat_radius_mm:
                    break
            sy, sz = _QUAD_SIGN[q]
        u_dir = rng.standard_normal(3)
        u_norm = float(np.linalg.norm(u_dir))
        u_unit = (u_dir / u_norm) if u_norm > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        r_rot = float(rng.random()) * self.rot_mm
        eps = np.empty(6, dtype=np.float64)
        eps[0] = float(rng.uniform(-1.0, 1.0)) * self.ax_mm
        if self.lat_law == "disk":
            eps[1] = r * math.cos(th)
            eps[2] = r * math.sin(th)
        else:
            eps[1], eps[2] = sy * ly, sz * lz
        eps[3:] = u_unit * r_rot
        return eps
