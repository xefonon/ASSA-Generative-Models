"""
Exercise kernel definitions for Gaussian Process sound field reconstruction.
Implement missing parts marked with TODO. Plane wave kernels are provided.
Physics note: Time-harmonic acoustic pressure in source-free homogeneous media satisfies
    (∇^2 + k^2) p = 0  (Helmholtz equation)
Oscillatory kernels should reflect this structure.
"""
import torch
from torch import nn
import gpytorch
from gpytorch.kernels import Kernel
# NOTE: May need RBFKernel, PeriodicKernel, bessel_j0 later.
# Import them inside your implementation sections when you use them to avoid unused import warnings.

# ---------------------------------------------------------------------------
# Helper (OPTIONAL): Block covariance assembler for complex GPs (real/imag stacking)
# You may or may not use this in stretch goals.
# ---------------------------------------------------------------------------

def assemble_block_cov(K_rr: torch.Tensor, K_ri: torch.Tensor) -> torch.Tensor:
    """Assemble 2x2 block covariance for stacked real/imag ordering.
    K_full = [[K_rr, K_ri], [K_ri.T, K_rr]] for square case.
    TODO (Stretch): Verify symmetry and consider numerical jitter.
    """
    n, m = K_rr.shape
    if n == m:
        top = torch.cat([K_rr, K_ri], dim=1)
        bottom = torch.cat([K_ri.transpose(-1, -2), K_rr], dim=1)
        return torch.cat([top, bottom], dim=0)
    else:
        top = torch.cat([K_rr, K_ri], dim=1)
        bottom = torch.cat([K_ri, K_rr], dim=1)
        return torch.cat([top, bottom], dim=0)

# ---------------------------------------------------------------------------
# TODO 1: Simple Isotropic RBF kernel (you can probably use gpytorch.RBFKernel directly)
# Implement forward OR just wrap RBFKernel. Provided skeleton returns NotImplementedError.
# ---------------------------------------------------------------------------
class IsotropicRBFKernel(Kernel):
    has_lengthscale = True
    def __init__(self, outputscale: float = 1.0):
        super().__init__()
        self.outputscale = nn.Parameter(torch.tensor(float(outputscale)))
        # Lengthscale parameter automatically provided by Kernel base when has_lengthscale=True
    def forward(self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params):
        # TODO: Replace with actual RBF formula: α^2 exp(-0.5 ||x-x'||^2 / ρ^2)
        raise NotImplementedError("Implement isotropic RBF forward or use gpytorch.RBFKernel.")

# ---------------------------------------------------------------------------
# TODO 2: Rotational Anisotropic RBF with a rotation matrix Q and ARD lengthscales.
# Suggestion: Wrap gpytorch.RBFKernel(ard_num_dims=2) and pre-rotate inputs.
# ---------------------------------------------------------------------------
class RotationalAnisotropicRBFKernel(Kernel):
    has_lengthscale = True
    def __init__(self, Q: torch.Tensor, lengthscales: torch.Tensor):
        super().__init__()
        self.register_buffer("Q", Q)  # rotation matrix 2x2
        self.raw_lengthscale = nn.Parameter(lengthscales.clone())  # ARD lengthscales in rotated frame
        self.outputscale = nn.Parameter(torch.tensor(1.0))
    @property
    def lengthscale(self):
        return self.raw_lengthscale
    def forward(self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params):
        # TODO: Rotate inputs and apply anisotropic Gaussian form.
        raise NotImplementedError("Implement rotational anisotropic RBF kernel.")

# ---------------------------------------------------------------------------
# TODO 3: Bessel (J0) kernel (physics-inspired). Keep formula reference.
# k(x,x') = σ² J0(k ||x - x'||)
# Caveat: Assumes free-field isotropy; may mismatch near boundaries.
# ---------------------------------------------------------------------------
class BesselKernel(Kernel):
    has_lengthscale = False
    def __init__(self, k: float, sigma: float = 1.0):
        super().__init__()
        self.k = float(k)
        self.outputscale = nn.Parameter(torch.tensor(sigma ** 2))
    def forward(self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params):
        # TODO: Implement J0(k r) where r = ||x - x'||_2. Use torch.special.bessel_j0
        raise NotImplementedError("Implement Bessel J0 kernel.")

# ---------------------------------------------------------------------------
# PROVIDED: Plane wave kernels (more involved) – real & imaginary components
# ---------------------------------------------------------------------------
class RealPartPlaneWaveKernel(Kernel):
    has_lengthscale = False
    def __init__(self, k: float, basis_directions: torch.Tensor, sigma_l_init: float = 1.0):
        super().__init__()
        self.k = float(k)
        self.register_buffer("directions", basis_directions)  # [L,2]
        self.sigma_l = nn.Parameter(torch.ones(basis_directions.size(0)) * sigma_l_init)
    def forward(self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params):
        if diag:
            return (self.sigma_l.sum() / 2.0) * torch.ones(x1.size(0), device=x1.device)
        D = x1.unsqueeze(1) - x2.unsqueeze(0)              # [n1,n2,2]
        proj = torch.einsum("nmd,Ld->nmL", D, self.directions)  # [n1,n2,L]
        kproj = self.k * proj
        w = self.sigma_l.unsqueeze(0).unsqueeze(0) / 2.0
        return torch.sum(w * torch.cos(kproj), dim=-1)

class ImagPartPlaneWaveKernel(Kernel):
    has_lengthscale = False
    def __init__(self, k: float, basis_directions: torch.Tensor, sigma_l_init: float = 1.0):
        super().__init__()
        self.k = float(k)
        self.register_buffer("directions", basis_directions)
        self.sigma_l = nn.Parameter(torch.ones(basis_directions.size(0)) * sigma_l_init)
    def forward(self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params):
        if diag:
            return (self.sigma_l.sum() / 2.0) * torch.ones(x1.size(0), device=x1.device)
        D = x1.unsqueeze(1) - x2.unsqueeze(0)
        proj = torch.einsum("nmd,Ld->nmL", D, self.directions)
        kproj = self.k * proj
        w = self.sigma_l.unsqueeze(0).unsqueeze(0) / 2.0
        # Imag part covariance matches real (cos) for diagonal energy in simple model
        return torch.sum(w * torch.cos(kproj), dim=-1)

# OPTIONAL Stretch: ComplexPlaneWaveKernel combining blocks
class ComplexPlaneWaveKernel(Kernel):
    has_lengthscale = False
    def __init__(self, k: float, basis_directions: torch.Tensor, sigma_l_init: float = 1.0):
        super().__init__()
        self.k = float(k)
        self.register_buffer("directions", basis_directions)
        self.sigma_l = nn.Parameter(torch.ones(basis_directions.size(0)) * sigma_l_init)
    def _components(self, X, Y):
        D = X.unsqueeze(1) - Y.unsqueeze(0)
        proj = torch.einsum("nmd,Ld->nmL", D, self.directions)
        kproj = self.k * proj
        w = self.sigma_l.unsqueeze(0).unsqueeze(0) / 2.0
        K_rr = torch.sum(w * torch.cos(kproj), dim=-1)
        K_ri = torch.sum(w * torch.sin(kproj), dim=-1)
        return K_rr, K_ri
    def forward(self, x1: torch.Tensor, x2: torch.Tensor, diag: bool = False, **params):
        # Expect stacked real then imag positions (duplicated). Can adapt layout.
        n1 = x1.size(0) // 2
        n2 = x2.size(0) // 2
        X1 = x1[:n1]
        X2 = x2[:n2]
        if diag:
            return (self.sigma_l.sum() / 2.0) * torch.ones(2*n1, device=x1.device)
        K_rr, K_ri = self._components(X1, X2)
        top = torch.cat([K_rr, K_ri], dim=1)
        bottom = torch.cat([K_ri.transpose(-1,-2), K_rr], dim=1) if n1 == n2 and torch.allclose(X1, X2) else torch.cat([K_ri, K_rr], dim=1)
        full = torch.cat([top, bottom], dim=0)
        return full + 1e-6 * torch.eye(full.size(0), device=full.device)

# ---------------------------------------------------------------------------
# Simple Exact GP model for real-valued observations.
# ---------------------------------------------------------------------------
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor, likelihood: gpytorch.likelihoods.Likelihood, kernel: Kernel):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kernel
    def forward(self, x: torch.Tensor):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x, x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

class ComplexGPModel(gpytorch.models.ExactGP):
    """
    Exact GP using ComplexPlaneWaveKernel with stacked inputs.
    train_x_stacked: [2N,D] duplicated positions.
    train_y_stacked: [2N] = [y_real; y_imag].
    """
    def __init__(self, train_x_stacked, train_y_stacked, likelihood, kernel: ComplexPlaneWaveKernel):
        super().__init__(train_x_stacked, train_y_stacked, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kernel

    def forward(self, x_stacked: torch.Tensor):
        mean_half = self.mean_module(x_stacked[: x_stacked.size(0)//2])  # [N]
        mean = torch.cat([mean_half, mean_half])                         # [2N]
        cov = self.covar_module(x_stacked, x_stacked)
        return gpytorch.distributions.MultivariateNormal(mean, cov)

# ---------------------------------------------------------------------------
# Utility plotting stub (can implement or reuse from utils.py)
# ---------------------------------------------------------------------------

def plot_2d_field(xx, yy, values, title: str, ax=None):
    """TODO: Implement or import from utils. For now, raises error."""
    raise NotImplementedError("Use existing utils.plot_2d_field or implement here.")

# End of exercise kernel file.
