"""
diffusion/vp.py  —  Variance-Preserving (VP) SDE
=================================================
Part 5 of EE/CS 148B HW4.

Reference: Song et al. (2021) "Score-Based Generative Modeling through
Stochastic Differential Equations" (Song21), Appendix B & D.

Students implement every method marked TODO.  Methods marked PROVIDED
are complete and should not be modified.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class VPSDE:
    """Variance-Preserving SDE forward process and samplers.

    The VP-SDE is:
        dx = -½ β(t) x dt + √β(t) dB_t

    with β(t) = β_min + (β_max - β_min) * t  (linear schedule).

    Args:
        beta_min: Minimum noise schedule value β_min.
        beta_max: Maximum noise schedule value β_max.
        T:        Number of discrete time steps (used by the EM/PC samplers).
    """

    def __init__(self, beta_min: float = 0.01, beta_max: float = 5.0, T: int = 1000):
        self.beta_min = beta_min
        self.beta_max = beta_max
        self.T = T

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _broadcast(v: Tensor, x: Tensor) -> Tensor:
        """Reshape a per-sample tensor v of shape (B,) so it broadcasts over x."""
        return v.reshape(v.shape[0], *([1] * (x.dim() - 1)))

    # ------------------------------------------------------------------
    # 5.A  Defining the VP SDE
    # ------------------------------------------------------------------

    def beta(self, t: Tensor) -> Tensor:
        """β(t) — the linear noise schedule.

        Args:
            t: Continuous time in [0, 1], shape (*).

        Returns:
            β(t), same shape as t.

        Reference: Eq. (32) of Song21.
        """
        return self.beta_min + (self.beta_max - self.beta_min) * t

    def c(self, t: Tensor) -> Tensor:
        """c(t) = exp(-½ ∫_0^t β(s) ds) — the signal decay factor.

        For a linear β schedule:
            ∫_0^t β(s) ds = β_min * t + ½ (β_max - β_min) * t²

        Args:
            t: Continuous time in [0, 1], shape (*).

        Returns:
            c(t), same shape as t.

        Reference: Eq. (33) of Song21.
        """
        integral = self.beta_min * t + 0.5 * (self.beta_max - self.beta_min) * t**2
        return torch.exp(-0.5 * integral)

    def sigma(self, t: Tensor) -> Tensor:
        """σ(t) = √(1 - c(t)²) — the noise standard deviation.

        Args:
            t: Continuous time in [0, 1], shape (*).

        Returns:
            σ(t), same shape as t.
        """
        c = self.c(t)
        return torch.sqrt(torch.clamp(1.0 - c**2, min=0.0))

    def drift(self, x: Tensor, t: Tensor) -> Tensor:
        """Drift coefficient  f(x, t) = -½ β(t) x.

        Args:
            x: State tensor, shape (B, *).
            t: Time tensor, shape (B,) broadcast-compatible with x.

        Returns:
            Drift f(x, t), same shape as x.
        """
        beta_t = self._broadcast(self.beta(t), x)
        return -0.5 * beta_t * x

    def diffusion(self, t: Tensor) -> Tensor:
        """Diffusion coefficient  g(t) = √β(t).

        Args:
            t: Time tensor, shape (*).

        Returns:
            g(t), same shape as t.
        """
        return torch.sqrt(self.beta(t))

    def marginal(self, x0: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """Sample from the forward marginal  q(x_t | x_0).

        The marginal satisfies:
            x_t = c(t) * x_0 + σ(t) * ε,   ε ~ N(0, I)

        Args:
            x0: Clean data, shape (B, *).
            t:  Continuous time in [0, 1], shape (B,).

        Returns:
            (x_t, eps): noised sample and the noise used, both shape (B, *).
        """
        c_t = self._broadcast(self.c(t), x0)
        sigma_t = self._broadcast(self.sigma(t), x0)
        eps = torch.randn_like(x0)
        x_t = c_t * x0 + sigma_t * eps
        return x_t, eps

    # ------------------------------------------------------------------
    # 5.B  Samplers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def euler_maruyama(
        self,
        score_model: nn.Module,
        shape: tuple[int, ...],
        num_steps: int | None = None,
        device: str | torch.device = "cpu",
    ) -> Tensor:
        """Euler-Maruyama reverse-SDE sampler (Problem 5.B.i).

        Starting from x(T=1) ~ N(0, σ(1)² I), integrates the reverse VP-SDE:
            dx = [-½ β(t) x - β(t) ∇_x log p_t(x)] dt + √β(t) dB̄_t

        Args:
            score_model: Trained score network s_θ(x, t).
                         Called as `score_model(x, t)` where t is a float
                         tensor of shape (B,) with values in [0, 1].
            shape:       Output shape (B, C, H, W).
            num_steps:   Number of discretisation steps (default: self.T).
            device:      Target device.

        Returns:
            Generated samples, shape (B, C, H, W), values in [-1, 1].
        """
        num_steps = num_steps or self.T
        device = torch.device(device)
        B = shape[0]
        eps_t = 1e-3  # stop slightly above t=0 for numerical stability

        # Time grid from t=1 down to t≈0; reverse-time step is negative.
        timesteps = torch.linspace(1.0, eps_t, num_steps, device=device)
        dt = -1.0 / num_steps

        # Initialise at t=1:  x ~ N(0, σ(1)² I).
        sigma1 = self.sigma(torch.ones(1, device=device))
        x = torch.randn(shape, device=device) * sigma1
        x_mean = x

        for t_val in timesteps:
            vec_t = torch.full((B,), float(t_val), device=device)
            beta_t = self._broadcast(self.beta(vec_t), x)
            score = score_model(x, vec_t)
            # Reverse-SDE drift: f - g² ∇log p = -½βx - β·score   (g² = β)
            drift = -0.5 * beta_t * x - beta_t * score
            diffusion = torch.sqrt(beta_t)
            x_mean = x + drift * dt
            x = x_mean + diffusion * math.sqrt(-dt) * torch.randn_like(x)

        # Final "denoising" step: return the mean (no injected noise).
        return x_mean

    @torch.no_grad()
    def predictor_corrector(
        self,
        score_model: nn.Module,
        shape: tuple[int, ...],
        num_steps: int | None = None,
        n_corrector: int = 1,
        snr: float = 0.16,
        device: str | torch.device = "cpu",
    ) -> Tensor:
        """Predictor-Corrector sampler with EM predictor (Problem 5.B.ii).

        Follows Algorithm 5 of Song21.  Each predictor step is an EM step;
        each corrector step is one step of annealed Langevin dynamics.

        Args:
            score_model:  Trained score network s_θ(x, t).
            shape:        Output shape (B, C, H, W).
            num_steps:    Number of predictor steps (default: self.T).
            n_corrector:  Number of Langevin corrector steps per predictor step.
            snr:          Signal-to-noise ratio for the corrector step size.
            device:       Target device.

        Returns:
            Generated samples, shape (B, C, H, W), values in [-1, 1].
        """
        num_steps = num_steps or self.T
        device = torch.device(device)
        B = shape[0]
        eps_t = 1e-3

        timesteps = torch.linspace(1.0, eps_t, num_steps, device=device)
        dt = -1.0 / num_steps

        sigma1 = self.sigma(torch.ones(1, device=device))
        x = torch.randn(shape, device=device) * sigma1
        x_mean = x

        for t_val in timesteps:
            vec_t = torch.full((B,), float(t_val), device=device)

            # --- Corrector: n_corrector steps of (annealed) Langevin dynamics ---
            for _ in range(n_corrector):
                grad = score_model(x, vec_t)
                noise = torch.randn_like(x)
                grad_norm = grad.reshape(B, -1).norm(dim=-1).mean()
                noise_norm = noise.reshape(B, -1).norm(dim=-1).mean()
                # Langevin step size (Song21 Alg. 5), alpha=1 for continuous VP.
                step_size = 2.0 * (snr * noise_norm / grad_norm) ** 2
                x = x + step_size * grad + torch.sqrt(2.0 * step_size) * noise

            # --- Predictor: one Euler-Maruyama reverse-SDE step ---
            beta_t = self._broadcast(self.beta(vec_t), x)
            score = score_model(x, vec_t)
            drift = -0.5 * beta_t * x - beta_t * score
            diffusion = torch.sqrt(beta_t)
            x_mean = x + drift * dt
            x = x_mean + diffusion * math.sqrt(-dt) * torch.randn_like(x)

        return x_mean

    # ------------------------------------------------------------------
    # 5.D  Inverse problems (EC)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def inpaint(
        self,
        score_model: nn.Module,
        corrupted: Tensor,
        mask: Tensor,
        num_steps: int | None = None,
        device: str | torch.device = "cpu",
    ) -> Tensor:
        """Conditional reverse diffusion for inpainting (EC Problem 5.D).

        At each reverse step, replaces the known pixels with their
        forward-diffused ground-truth values, conditioning the reverse
        process on the observed measurements.

        Reference: Song et al. (2022) "Solving Inverse Problems in Medical
        Imaging with Score-Based Generative Models".

        Args:
            score_model: Trained score network s_θ(x, t).
            corrupted:   Observed (corrupted) image, shape (B, C, H, W).
                         Unknown pixels are set to 0.
            mask:        Binary mask, shape (B, 1, H, W).
                         1 = observed pixel, 0 = missing pixel.
            num_steps:   Reverse steps (default: self.T).
            device:      Target device.

        Returns:
            Reconstructed images, shape (B, C, H, W).
        """
        num_steps = num_steps or self.T
        device = torch.device(device)
        corrupted = corrupted.to(device)
        mask = mask.to(device)
        B = corrupted.shape[0]
        eps_t = 1e-3

        timesteps = torch.linspace(1.0, eps_t, num_steps, device=device)
        dt = -1.0 / num_steps

        sigma1 = self.sigma(torch.ones(1, device=device))
        x = torch.randn_like(corrupted) * sigma1
        x_mean = x

        for t_val in timesteps:
            vec_t = torch.full((B,), float(t_val), device=device)
            c_t = self._broadcast(self.c(vec_t), corrupted)
            sigma_t = self._broadcast(self.sigma(vec_t), corrupted)

            # Forward-diffuse the *known* pixels to the current time t.
            known = c_t * corrupted + sigma_t * torch.randn_like(corrupted)
            known_mean = c_t * corrupted

            # Predictor EM step on the full image.
            beta_t = self._broadcast(self.beta(vec_t), x)
            score = score_model(x, vec_t)
            drift = -0.5 * beta_t * x - beta_t * score
            diffusion = torch.sqrt(beta_t)
            x_mean_gen = x + drift * dt
            x_gen = x_mean_gen + diffusion * math.sqrt(-dt) * torch.randn_like(x)

            # Condition on observations: keep known pixels, generate the rest.
            x = mask * known + (1.0 - mask) * x_gen
            x_mean = mask * known_mean + (1.0 - mask) * x_mean_gen

        return x_mean
