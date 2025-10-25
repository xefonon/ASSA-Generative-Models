
from gpytorch.kernels import Kernel
import torch
import math
from torch.special import spherical_bessel_j0
from gpytorch.kernels import ScaleKernel, RBFKernel, PeriodicKernel

class IsotropicRBFKernel(Kernel):
    """
    Implements the standard Isotropic RBF kernel: k(x, x') = alpha^2 * exp(-0.5 * ||x - x'||^2 / rho^2).
    
    This is the special case of the Rotational Anisotropic Kernel where:
    1. The lengthscale is the same for all dimensions (rho_x = rho_y = ...).
    2. The rotation matrix Q is the Identity matrix.
    """
    has_lengthscale = True

    def __init__(self, params, **kwargs):
        super().__init__(**kwargs)
        
        # 1. Register Output Scale (alpha^2)
        self.register_parameter(
            "outputscale", 
            torch.nn.Parameter(torch.tensor(float(params['scale'])))
        )
        
        # 2. Register Lengthscale (rho): Defined as a single scalar value.
        # GPyTorch expects a tensor, even if it's a scalar lengthscale.
        # We enforce it to be a single parameter, shared across all dimensions.
        self.register_parameter(
            "lengthscale",
            torch.nn.Parameter(torch.tensor(float(params['lengthscale'])))
        )


    def forward(self, x1, x2, diag=False, **params):
        # Compute the Isotropic Distance

        # GPyTorch provides a helper function to calculate the squared distance:
        # K_dist = ||x1 - x2||^2
        sq_dist = self.covar_dist(x1, x2, diag=diag)
        
        # K(delta) = alpha^2 * exp(-0.5 * sq_dist / rho^2)
        
        # Calculate the distance metric divided by the squared lengthscale
        # This is the simplified isotropic quadratic form: (1 / rho^2) * ||x1 - x2||^2
        distance_sq_scaled = sq_dist / self.lengthscale.pow(2)
        
        if diag:
            # If diag is True, only return the variance (alpha^2)
            return self.outputscale * torch.ones_like(x1.squeeze())
        
        # RBF Kernel: alpha^2 * exp(-0.5 * distance_sq_scaled)
        k_matrix = self.outputscale * torch.exp(-0.5 * distance_sq_scaled)
        
        return k_matrix
    
class RotationalAnisotropicRBFKernel(Kernel):
    """
    Implements a RBF kernel that allows for independent lengthscales (anisotropy)
    and a global rotation of the coordinate system (rotational anisotropy).
    """
    has_lengthscale = True

    def __init__(self, params, ard_num_dims: int = 2, **kwargs):
        super().__init__(**kwargs)
        
        # Register Hyperparameters (Trainable)
        # scale (alpha^2): Overall amplitude of the covariance function
        self.register_parameter(
            "outputscale", 
            torch.nn.Parameter(torch.tensor(float(params['scale'])))
        )
        # lengthscale (rho): Anisotropic lengthscales (rho_x, rho_y, ...)
        # ard_num_dims ensures one lengthscale parameter per dimension
        self.register_parameter(
            "lengthscale",
            torch.nn.Parameter(torch.ones(ard_num_dims) * float(params['lengthscale']))
        )
        # Register Rotation Matrix (Fixed/Configurable, Non-Trainable)
        # Q (directions): Convert the input NumPy array to a PyTorch tensor
        # register_buffer stores the tensor but excludes it from optimization
        Q_np = params.get('directions')
        if Q_np is None or Q_np.shape[0] != ard_num_dims:
             Q_tensor = torch.eye(ard_num_dims)
        else:
             Q_tensor = torch.as_tensor(Q_np, dtype=torch.float32)

        self.register_buffer("Q_matrix", Q_tensor)


    def forward(self, x1, x2, diag=False, **params):
        # Ensure inputs are 2D (N_positions x N_dims)
        if x1.dim() == 1: x1 = x1.unsqueeze(-1)
        if x2.dim() == 1: x2 = x2.unsqueeze(-1)

        # Rotational Anisotropic Distance
        
        # Rotated Coordinates: x_rot = x @ Q.T
        x1_rot = x1 @ self.Q_matrix.T
        x2_rot = x2 @ self.Q_matrix.T

        # Difference vector: D = x1_rot - x2_rot
        # D is [N1, N2, D] after broadcasting
        D = x1_rot.unsqueeze(1) - x2_rot.unsqueeze(0)
        D_sq = D.pow(2)

        # Weighting term W: 1 / (2 * rho^2)
        # Use a scaling factor of 0.5 implicitly by removing it from the RBF formula,
        # which is common in GPyTorch's underlying RBF implementation.
        # W is [1, D] and is applied to all N1xN2 pairs.
        W = self.lengthscale.pow(2).reciprocal() # 1 / rho^2
        
        # Quadratic Form: D^2 = sum_d (D_d^2 * W_d)
        # Einsum: 'ijd, d -> ij' (Sum over d)
        distance_sq = torch.einsum("ijd, d -> ij", D_sq, W)
        
        # 2. Apply the RBF Kernel Formula
        # k(delta) = alpha^2 * exp(-0.5 * D^2)
        
        if diag:
            # If diag is True, only return the diagonal (variance)
            return self.outputscale * torch.ones_like(x1.squeeze())
        
        # GPyTorch's RBF formula implicitly includes the -0.5 factor: exp(-distance_sq)
        k_matrix = self.outputscale * torch.exp(-0.5 * distance_sq)
        
        return k_matrix

class BesselKernel(Kernel):
    """
    This formula is based on the reverberant field kernel K(x, x') = σ² J0(k ||x - x'||)
    """    
    has_lengthscale = False 

    def __init__(self, params: dict, **kwargs):
        super().__init__(**kwargs)
        
        # k (wavenumber) is treated as a fixed or manually configured parameter
        self.k = float(params.get('k', 1.0))

        # sigma^2 (Scale Factor/Output Variance) is the trainable hyperparameter
        self.register_parameter(
            "outputscale", 
            torch.nn.Parameter(torch.tensor(float(params.get('sigma', 1.0)**2)))
        )
    def forward(self, x1, x2, diag=False, **params):
            # compute the squared euclidean distance
            dist = torch.cdist(x1, x2, p=2)
            
            # compute the argument for the Helmholtz number: k * ||x - x'||
            k_r = self.k * dist
            
            # 3. Apply the Bessel J0 function
            k_bessel = spherical_bessel_j0(k_r)  # spherical bessel j0 (zero order)
            
            if diag:
                # FIX: Ensure the output is a vector of size N (x1.size(-2))
                # The variance is sigma^2 * J0(0) = sigma^2 * 1
                num_points = x1.size(-2)
                return self.outputscale * torch.ones(num_points, dtype=x1.dtype, device=x1.device)
                
            return self.outputscale * k_bessel

class HierarchicalPlaneWaveKernel(Kernel):
    """
    Implements the full 2N x 2N covariance matrix K for a Proper Complex Gaussian Process
    (Real/Imaginary data stacked), based on a Plane Wave Spectral expansion.

    K = [ K_rr,  K_ri ]
        [ K_ri^T, K_rr ]

    Where K_rr uses cosine and K_ri uses sine, summing over basis directions.
    The outputscale (sigma_l) is a vector, reflecting the hierarchical scaling per basis direction.
    """
    has_lengthscale = False 

    def __init__(self, params: dict, basis_directions: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        
        N_directions = basis_directions.size(0)
        
        # 1. Register sigma_l as a vector parameter [D] for hierarchical scaling
        # We use a Log-Normal prior based on the Stan model (b_log), but here we just
        # initialize the trainable parameter for the vector sigma_l.
        self.register_parameter(
            "sigma_l", 
            torch.nn.Parameter(torch.ones(N_directions) * float(params.get('sigma_l_init', 1.0)))
        )
        
        # 2. Register Fixed Parameters (Buffers)
        self.k = float(params.get('k', 1.0))
        self.register_buffer("directions", basis_directions)


    def _compute_components(self, x1, x2):
        """Calculates the K_rr (cosine) and K_ri (sine) base components."""
        
        # 1. Compute the difference vector D = x1 - x2
        # D is the vector difference [N1, N2, N_dims]
        D = x1.unsqueeze(1) - x2.unsqueeze(0)
        
        # 2. Project the difference onto all basis directions
        # Einsum: 'ijd, Ld -> ijL' (Dot product of D and each direction L)
        # D_proj is the projected distance [N1, N2, N_directions]
        D_proj = torch.einsum("ijd, Ld -> ijL", D, self.directions)
        
        # 3. Apply the wavenumber scaling
        k_D_proj = self.k * D_proj
        
        # 4. Apply the directional scale factor (sigma_l / 2)
        # sigma_l is [N_directions], reshape to [1, 1, N_directions] for broadcasting
        W_l = self.sigma_l.unsqueeze(0).unsqueeze(0) / 2.0
        
        # 5. Calculate K_rr (Cosine sum) and K_ri (Sine sum)
        
        # K_rr (Real-Real/Imag-Imag component): Sum_L 0.5 * sigma_l_L * cos(...)
        # The einsum below computes the element-wise multiplication and the sum over L (last dim)
        K_rr = torch.sum(W_l * torch.cos(k_D_proj), dim=-1) # Result [N1, N2]
        
        # K_ri (Real-Imag component): Sum_L 0.5 * sigma_l_L * sin(...)
        K_ri = torch.sum(W_l * torch.sin(k_D_proj), dim=-1) # Result [N1, N2]
        
        return K_rr, K_ri


    def forward(self, x1, x2, diag=False, **params):
        
        if diag:
            # If diag is True, we only need the diagonal of the full 2N x 2N K matrix.
            # K_diag = [ K_rr(diag), K_ii(diag) ] = [ K_rr(diag), K_rr(diag) ]
            
            # K_rr(diag) = sum_L (0.5 * sigma_l_L * cos(0)) = sum_L (0.5 * sigma_l_L)
            N_meas = x1.size(0)
            K_rr_diag = (self.sigma_l.sum() / 2.0) * torch.ones(N_meas, device=x1.device)
            
            # The full 2N x 1 diagonal vector is [K_rr_diag, K_rr_diag]
            return torch.cat([K_rr_diag, K_rr_diag])

        # Ensure that x1 and x2 are the same size for the block matrix construction
        if x1.size(0) != x2.size(0):
            # If cross-covariances K(x_test, x_train) are requested, we just return 
            # the four component matrices instead of the full block matrix, 
            # which GPyTorch will handle correctly in the Likelihood.
            K_rr, K_ri = self._compute_components(x1, x2)
            
            # Return the four component matrices as a tuple (standard for structured kernels)
            return K_rr, K_ri, K_ri.transpose(-1, -2), K_rr 
        
        # If computing the full N x N matrix K(X, X) where X = Xr + jXi is stacked,
        # we compute the 2N x 2N block matrix K.
        K_rr, K_ri = self._compute_components(x1, x2)
        
        # K = append_row(append_col(K_rr, K_ri), append_col(K_ri.T, K_rr))
        # K is [2*N, 2*N]
        K_top = torch.cat([K_rr, K_ri], dim=1)
        K_bottom = torch.cat([K_ri.transpose(-1, -2), K_rr], dim=1)
        
        K = torch.cat([K_top, K_bottom], dim=0)
        
        return K        
        
class RBFxPeriodicKernel(Kernel):
    """k(x, x') = k_RBF(x, x') * k_Periodic(x, x')"""
    def __init__(self, period: float, lengthscale: float, outputscale: float, **kwargs):
        super().__init__(**kwargs)
        # Using standard GPyTorch kernels and composition
        self.base_kernel = ScaleKernel(
            RBFKernel(lengthscale=lengthscale) * PeriodicKernel(period_length=period)
        )
        self.outputscale = outputscale
    
    def forward(self, x1, x2, diag=False, **params):
        return self.outputscale * self.base_kernel(x1, x2, diag=diag)