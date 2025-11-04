import torch
from torch import nn
from gpytorch.kernels import Kernel, RBFKernel, PeriodicKernel
from torch.special import bessel_j0
import gpytorch
import numpy as np
from typing import Union, Tuple
from utils import plot_2d_field
import matplotlib.pyplot as plt

class IsotropicRBFKernel(Kernel):
    r"""
    Standard isotropic RBF kernel:
        k(x, x') = α² * exp(-0.5 * ||x - x'||² / ρ²)
    
    This is a special case of the rotational anisotropic kernel where
    all lengthscales are equal and Q = I.
    
    Args:
        params: Dictionary with 'scale' key for output scale
    """
    has_lengthscale = True

    def __init__(self, params: dict, **kwargs):
        super().__init__(**kwargs)
        self.outputscale = nn.Parameter(torch.tensor(float(params['scale'])))
        
    def forward(self, x1: torch.Tensor, x2: torch.Tensor, 
                diag: bool = False, **params) -> torch.Tensor:
        sq_dist = self.covar_dist(x1, x2, diag=diag)
        dist_scaled = sq_dist / self.lengthscale.pow(2)

        if diag:
            return self.outputscale * torch.ones(x1.size(-2), device=x1.device)

        return self.outputscale * torch.exp(-0.5 * dist_scaled)


class RotationalAnisotropicRBFKernel(RBFKernel):
    """
    Rotationally anisotropic RBF kernel with ARD lengthscales in rotated coordinates:
        k(x, x') = α² * exp(-0.5 * (Q(x - x'))ᵀ Λ⁻² Q(x - x'))
    
    where Λ = diag(ρ₁, ρ₂, …) and Q is a rotation matrix.
    
    Args:
        ard_num_dims: Number of input dimensions
        Q_matrix: Rotation matrix (defaults to identity if None)
    """
    
    def __init__(self, ard_num_dims: int, Q_matrix: torch.Tensor = None, **kwargs):
        super().__init__(ard_num_dims=ard_num_dims, **kwargs)
        
        if Q_matrix is None:
            Q_matrix = torch.eye(ard_num_dims)
        self.register_buffer("Q_matrix", Q_matrix)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor, 
                diag: bool = False, **params) -> torch.Tensor:
        # Rotate inputs to aligned coordinate system
        x1_rot = x1 @ self.Q_matrix.T
        x2_rot = x2 @ self.Q_matrix.T
        
        # Use parent RBFKernel's forward method
        return super().forward(x1_rot, x2_rot, diag=diag, **params)


class BesselKernel(Kernel):
    r"""
    Reverberant field kernel based on the cylindrical Bessel function:
        k(x, x') = σ² * J₀(k ||x - x'||)
    
    This kernel is appropriate for modeling acoustic fields in reverberant environments.
    
    Args:
        params: Dictionary with keys:
            - 'k': Wavenumber (default: 1.0)
            - 'sigma': Output scale (default: 1.0)
    """
    has_lengthscale = False

    def __init__(self, params: dict, **kwargs):
        super().__init__(**kwargs)
        self.k = float(params.get('k', 1.0))
        self.register_parameter(
            "outputscale",
            nn.Parameter(torch.tensor(float(params.get('sigma', 1.0)) ** 2))
        )

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, 
                diag: bool = False, **params) -> torch.Tensor:
        if diag:
            n = x1.size(-2)
            return self.outputscale * torch.ones(n, device=x1.device)

        dist = torch.cdist(x1, x2, p=2)
        k_r = self.k * dist
        return self.outputscale * bessel_j0(k_r)


class RealPartPlaneWaveKernel(Kernel):
    """
    Kernel for the real part of complex plane wave GP.
    
    Computes K_rr = Σ_l 0.5 σ_l cos(k d_lᵀ(x - x'))
    
    Args:
        params: Dictionary with keys:
            - 'sigma_l_init': Initial value for direction weights (default: 1.0)
            - 'k': Wavenumber
        basis_directions: Tensor of shape [N_directions, spatial_dim] with unit direction vectors
    """
    has_lengthscale = False

    def __init__(self, params: dict, basis_directions: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        N_dir = basis_directions.size(0)
        self.register_parameter(
            "sigma_l",
            nn.Parameter(torch.ones(N_dir) * float(params.get('sigma_l_init', 1.0)))
        )
        self.k = float(params.get('k', 1.0))
        self.register_buffer("directions", basis_directions)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, 
                diag: bool = False, **params) -> torch.Tensor:
        if diag:
            n = x1.size(0)
            diag_val = (self.sigma_l.sum() / 2.0)
            return diag_val * torch.ones(n, device=x1.device)

        # Compute K_rr = Σ_l 0.5 sigma_l cos(k d_lᵀ(x - x'))
        D = x1.unsqueeze(1) - x2.unsqueeze(0)  # [n1, n2, d]
        D_proj = torch.einsum("ijd, Ld -> ijL", D, self.directions)  # [n1, n2, L]
        kD = self.k * D_proj
        W = self.sigma_l.unsqueeze(0).unsqueeze(0) / 2.0  # [1, 1, L]
        K_rr = torch.sum(W * torch.cos(kD), dim=-1)  # [n1, n2]
        return K_rr

class ComplexPlaneWaveKernel(Kernel):
    """
    Composite kernel for a proper complex Gaussian Process modeled via
    plane-wave spectral expansion.

    Builds the full 2N × 2N block covariance:
        K = [[K_rr, K_ri],
             [K_riᵀ, K_rr]]

    where:
        K_rr(x,x') = Σ_l 0.5 σ_l cos(k d_lᵀ(x - x'))
        K_ri(x,x') = Σ_l 0.5 σ_l sin(k d_lᵀ(x - x'))

    Args:
        params: dict
            - 'sigma_l_init': Initial directional weights (default 1.0)
            - 'k': Wavenumber
        basis_directions: Tensor [N_directions, spatial_dim] with unit directions
    """
    has_lengthscale = False

    def __init__(self, params: dict, basis_directions: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        N_dir = basis_directions.size(0)

        # Trainable per-direction amplitudes σ_l
        self.register_parameter(
            "sigma_l",
            nn.Parameter(torch.ones(N_dir) * float(params.get("sigma_l_init", 1.0)))
        )
        self.k = float(params.get("k", 1.0))
        self.register_buffer("directions", basis_directions)

    def _compute_components(self, x1, x2):
        """Compute cosine (real-real) and sine (real-imag) components."""
        D = x1.unsqueeze(1) - x2.unsqueeze(0)  # [n1, n2, d]
        D_proj = torch.einsum("ijd, Ld -> ijL", D, self.directions)  # [n1, n2, L]
        kD = self.k * D_proj
        W = self.sigma_l.unsqueeze(0).unsqueeze(0) / 2.0  # [1,1,L]

        K_rr = torch.sum(W * torch.cos(kD), dim=-1)
        K_ri = torch.sum(W * torch.sin(kD), dim=-1)
        return K_rr, K_ri

    def forward(self, x1, x2, diag=False, **params):
        # Handle diagonal directly
        if diag:
            n = x1.size(0)
            diag_val = self.sigma_l.sum() / 2.0
            return torch.cat([
                diag_val * torch.ones(n, device=x1.device),
                diag_val * torch.ones(n, device=x1.device)
            ])

        # Compute components
        K_rr, K_ri = self._compute_components(x1, x2)

        # Cross-covariance mode (used for test/train predictions)
        if x1.size(0) != x2.size(0):
            return K_rr, K_ri, K_ri.transpose(-1, -2), K_rr

        # Assemble full 2N × 2N block covariance
        K_top = torch.cat([K_rr, K_ri], dim=1)
        K_bottom = torch.cat([K_ri.transpose(-1, -2), K_rr], dim=1)
        K_full = torch.cat([K_top, K_bottom], dim=0)
        return K_full

class ImagPartPlaneWaveKernel(Kernel):
    """
    Kernel for the imaginary part of complex plane wave GP.
    
    Computes K_ii = K_rr (same covariance structure for real and imaginary parts)
    
    Args:
        params: Dictionary with keys:
            - 'sigma_l_init': Initial value for direction weights (default: 1.0)
            - 'k': Wavenumber
        basis_directions: Tensor of shape [N_directions, spatial_dim] with unit direction vectors
    """
    has_lengthscale = False

    def __init__(self, params: dict, basis_directions: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        N_dir = basis_directions.size(0)
        self.register_parameter(
            "sigma_l",
            nn.Parameter(torch.ones(N_dir) * float(params.get('sigma_l_init', 1.0)))
        )
        self.k = float(params.get('k', 1.0))
        self.register_buffer("directions", basis_directions)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, 
                diag: bool = False, **params) -> torch.Tensor:
        if diag:
            n = x1.size(0)
            diag_val = (self.sigma_l.sum() / 2.0)
            return diag_val * torch.ones(n, device=x1.device)

        # Compute K_ii = K_rr (same structure)
        D = x1.unsqueeze(1) - x2.unsqueeze(0)  # [n1, n2, d]
        D_proj = torch.einsum("ijd, Ld -> ijL", D, self.directions)  # [n1, n2, L]
        kD = self.k * D_proj
        W = self.sigma_l.unsqueeze(0).unsqueeze(0) / 2.0  # [1, 1, L]
        K_ii = torch.sum(W * torch.cos(kD), dim=-1)  # [n1, n2]
        return K_ii


class RBFxPeriodicKernel(Kernel):
    r"""
    Product kernel combining RBF and periodic kernels:
        k(x, x') = α² * k_RBF(x, x') * k_Periodic(x, x')
    
    This kernel is useful for modeling spatially smooth periodic patterns.
    
    Args:
        period: Period length for the periodic kernel
        lengthscale: Lengthscale for the RBF kernel
        outputscale: Overall output scale (default: 1.0)
    """
    has_lengthscale = True

    def __init__(self, period: float, lengthscale: float, 
                 outputscale: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        
        # Create base kernels
        self.rbf_kernel = RBFKernel()
        self.periodic_kernel = PeriodicKernel()
        
        # Set initial values
        self.rbf_kernel.lengthscale = lengthscale
        self.periodic_kernel.period_length = period
        
        # Output scale as parameter
        self.raw_outputscale = nn.Parameter(torch.tensor(float(outputscale)))

    @property
    def outputscale(self) -> torch.Tensor:
        return self.raw_outputscale

    @outputscale.setter
    def outputscale(self, value: float):
        self.raw_outputscale.data = torch.tensor(float(value))

    def forward(self, x1: torch.Tensor, x2: torch.Tensor, 
                diag: bool = False, **params) -> torch.Tensor:
        # Compute product of kernels
        rbf_covar = self.rbf_kernel(x1, x2, diag=diag)
        periodic_covar = self.periodic_kernel(x1, x2, diag=diag)
        
        return self.outputscale * rbf_covar * periodic_covar


class ExactGPModel(gpytorch.models.ExactGP):
    """
    Standard Exact GP model with zero mean and custom kernel.
    
    Args:
        train_x: Training input locations [n, d]
        train_y: Training observations [n]
        likelihood: Gaussian likelihood
        kernel: Covariance kernel
    """
    
    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor, 
                 likelihood: gpytorch.likelihoods.Likelihood, kernel: Kernel):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kernel

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x, x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def plot_gp_posterior(
    kernel: Kernel,
    kernel_name: str,
    meas_pts: Union[torch.Tensor, np.ndarray],
    meas_values: Union[torch.Tensor, np.ndarray],
    test_pts: Union[torch.Tensor, np.ndarray],
    xx: Union[torch.Tensor, np.ndarray],
    yy: Union[torch.Tensor, np.ndarray],
    axes: plt.Axes = None
) -> None:
    """
    Compute and plot GP posterior mean and standard deviation for real-valued fields.
    
    Args:
        kernel: GPyTorch kernel
        kernel_name: Name for plot titles
        meas_pts: Measurement locations [n_meas, spatial_dim]
        meas_values: Measured values [n_meas] (real-valued)
        test_pts: Test/prediction locations [n_test, spatial_dim]
        xx: X coordinates for 2D grid (for plotting)
        yy: Y coordinates for 2D grid (for plotting)
    """    
    # Convert to tensors
    meas_pts = torch.as_tensor(meas_pts, dtype=torch.float32)
    meas_values = torch.as_tensor(meas_values, dtype=torch.float32)
    test_pts = torch.as_tensor(test_pts, dtype=torch.float32)
    xx = torch.as_tensor(xx, dtype=torch.float32)
    yy = torch.as_tensor(yy, dtype=torch.float32)
    
    # Create model
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = ExactGPModel(meas_pts, meas_values, likelihood, kernel)
    
    model.eval()
    likelihood.eval()

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        observed_pred = likelihood(model(test_pts))
        mean = observed_pred.mean
        lower, upper = observed_pred.confidence_region()

    stddev = 0.5 * (upper - lower)
    if axes is not None:
        ax1, ax2 = axes
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    # Plot posterior mean
    plot_2d_field(xx, yy, mean.reshape(xx.shape),
                  f"GP Posterior Mean ({kernel_name})", ax1)
    
    # Plot uncertainty
    plot_2d_field(xx, yy, stddev.reshape(xx.shape),
                  f"GP Posterior Stddev ({kernel_name})",
                  cmap="bone", ax=ax2)


def plot_complex_gp_posterior(
    kernel_real: Kernel,
    kernel_imag: Kernel,
    kernel_name: str,
    meas_pts: Union[torch.Tensor, np.ndarray],
    meas_values_complex: np.ndarray,
    test_pts: Union[torch.Tensor, np.ndarray],
    xx: Union[torch.Tensor, np.ndarray],
    yy: Union[torch.Tensor, np.ndarray],
    axes: plt.Axes = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute and plot GP posterior for complex-valued fields using separate real/imag GPs.
    
    The complex pressure field is predicted by treating real and imaginary parts as
    independent GPs with their respective kernels. Only the real part is plotted.
    
    Args:
        kernel_real: Kernel for real part
        kernel_imag: Kernel for imaginary part
        kernel_name: Name for plot titles
        meas_pts: Measurement locations [n_meas, spatial_dim]
        meas_values_complex: Complex-valued measurements [n_meas]
        test_pts: Test/prediction locations [n_test, spatial_dim]
        xx: X coordinates for 2D grid (for plotting)
        yy: Y coordinates for 2D grid (for plotting)
    
    Returns:
        mean_complex: Complex posterior mean at test points [n_test]
        stddev_complex: Complex posterior standard deviation at test points [n_test]
    """    
    # Convert to tensors
    meas_pts = torch.as_tensor(meas_pts, dtype=torch.float32)
    test_pts = torch.as_tensor(test_pts, dtype=torch.float32)
    xx = torch.as_tensor(xx, dtype=torch.float32)
    yy = torch.as_tensor(yy, dtype=torch.float32)
    
    # Split complex measurements
    meas_real = torch.tensor(meas_values_complex.real, dtype=torch.float32)
    meas_imag = torch.tensor(meas_values_complex.imag, dtype=torch.float32)
    
    # Create two separate GPs
    likelihood_real = gpytorch.likelihoods.GaussianLikelihood()
    likelihood_imag = gpytorch.likelihoods.GaussianLikelihood()
    
    model_real = ExactGPModel(meas_pts, meas_real, likelihood_real, kernel_real)
    model_imag = ExactGPModel(meas_pts, meas_imag, likelihood_imag, kernel_imag)
    
    model_real.eval()
    model_imag.eval()
    likelihood_real.eval()
    likelihood_imag.eval()
    
    # Predict real part
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred_real = likelihood_real(model_real(test_pts))
        mean_real = pred_real.mean
        lower_real, upper_real = pred_real.confidence_region()
    
    # Predict imaginary part
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred_imag = likelihood_imag(model_imag(test_pts))
        mean_imag = pred_imag.mean
        lower_imag, upper_imag = pred_imag.confidence_region()
    
    # Combine into complex values
    mean_complex = mean_real + 1j * mean_imag
    stddev_real = 0.5 * (upper_real - lower_real)
    stddev_imag = 0.5 * (upper_imag - lower_imag)
    if axes is not None:
        ax1, ax2 = axes
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    # Plot real part only
    plot_2d_field(xx, yy, mean_real.reshape(xx.shape),
                  f"GP Posterior Mean - Real ({kernel_name})", ax1)
    plot_2d_field(xx, yy, stddev_real.reshape(xx.shape),
                  f"GP Posterior Stddev - Real ({kernel_name})",
                  cmap="bone", ax=ax2)
    
    return mean_complex, torch.complex(stddev_real, stddev_imag)