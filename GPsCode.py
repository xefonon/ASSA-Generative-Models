# %%
from utils import (create_2d_grid, 
                   plot_2d_field, 
                   adjustSNR, 
                   plane_wave_field)

from kernel_fncs import (RBFxPeriodicKernel, 
                         BesselKernel, 
                         HierarchicalPlaneWaveKernel)
import math
import torch
import gpytorch
import numpy as np
import matplotlib.pyplot as plt

#%%
# 1. Get our grid of points
test_pts, xx, yy = create_2d_grid(n_pts_per_dim=50)
n_pts = test_pts.shape[0]
# %%
# 2. Define three sound fields

freq = 125  # Frequency in Hz
c = 343.0  # Speed of sound in m/s
omega = 2 * math.pi * freq  # Angular frequency
k = omega / c  # Wavenumber
# a. single plane wave
k_n = k * np.array([1.0, 0.0])  # Propagating along x-axis
A_n = 1.0  # Amplitude
pf1 = plane_wave_field(test_pts.numpy(), k_n, omega)
# b. superposition of four plane waves
k_vecs = k * np.array(
    [
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
    ]
)
A_vecs = np.array([1.0, 0.8, 0.6, 0.4])
pf2 = sum(
    A_vecs[n] * plane_wave_field(test_pts.numpy(), k_vecs[n], omega)
    for n in range(len(A_vecs))
)
# c. Diffuse field (superposition of many plane waves with random directions and phases)
n_waves = 500
k_vecs_diffuse = k * np.array(
    [
        [math.cos(theta), math.sin(theta)]
        for theta in np.linspace(0, 2 * math.pi, n_waves, endpoint=False)
    ]
)
A_diffuse = 1.0 / math.sqrt(n_waves)  # Normalize amplitude
phases = np.random.uniform(0, 2 * math.pi, n_waves)
pf3 = sum(
    A_diffuse
    * np.exp(1j * phases[n])
    * plane_wave_field(test_pts.numpy(), k_vecs_diffuse[n], omega)
    for n in range(n_waves)
)
# add noise to the fields
snr_db = 20  # Desired SNR in dB    
pf1 = adjustSNR(pf1, snr_db, td=False)
pf2 = adjustSNR(pf2, snr_db, td=False)
pf3 = adjustSNR(pf3, snr_db, td=False)
# %% plot the fields
fig, axs = plt.subplots(1, 3, figsize=(18, 5))
ax = plot_2d_field(xx, yy, pf1.real, "Single Plane Wave (600 Hz)", axs[0])
ax = plot_2d_field(xx, yy, pf2.real, "Superposition of 4 Plane Waves (600 Hz)", axs[1])
ax = plot_2d_field(xx, yy, pf3.real, "Diffuse Field Approximation (600 Hz)", axs[2])
plt.tight_layout()  
plt.show()
# %% Anisotropic RBF Kernel GP Prior Sample
# 1. Define an Anisotropic RBF kernel
    
kernel_aniso = gpytorch.kernels.ScaleKernel(
    gpytorch.kernels.RBFKernel(ard_num_dims=2) # ard_num_dims=True for Anisotropic
)
kernel_aniso.base_kernel.lengthscale = torch.tensor([[1.0, 3.0]]) # l_x=1, l_y=3
kernel_aniso.outputscale = 1.0
# 2. Compute the (large) covariance matrix K_**
with torch.no_grad():
    K_aniso = kernel_aniso(test_pts).evaluate()
    K_aniso += 1e-4 * torch.eye(K_aniso.size(-1), device=K_aniso.device)
# 3. Sample from N(0, K_**)
prior_dist = gpytorch.distributions.MultivariateNormal(
    torch.zeros(n_pts), K_aniso
)
prior_sample_aniso = prior_dist.sample()
# 4. Plot the sample
plot_2d_field(xx, yy, prior_sample_aniso.reshape(xx.shape), 
              "Sample from Anisotropic RBF Prior (l_x=1, l_y=3)")

# %% RBF Periodic Kernel GP Prior Sample (FIXED)
# 1. Define an RBF x Periodic Kernel (standard way to model periodic decay)
# Parameters: Assume period is based on the wavenumber, and lengthscale governs decay
lambda_ = 2 * math.pi / k # Wavelength is the natural period
rbf_periodic_kernel = RBFxPeriodicKernel(
    period=lambda_, 
    lengthscale=2.0, # Slow decay lengthscale
    outputscale=1.0
)

# 2. Compute the covariance matrix K_**
with torch.no_grad():
    K_periodic = rbf_periodic_kernel(test_pts).evaluate()
    K_periodic += 1e-4 * torch.eye(K_periodic.size(-1), device=K_periodic.device)

# 3. Sample from N(0, K_**)
prior_dist = gpytorch.distributions.MultivariateNormal(
    torch.zeros(n_pts), K_periodic
)
prior_sample_periodic = prior_dist.sample()

# 4. Plot the sample
plot_2d_field(xx, yy, prior_sample_periodic.reshape(xx.shape), 
              f"Sample from RBF x Periodic Prior (Period={lambda_:.2f}m)")

# %% Bessel Kernel GP Prior Sample (COMPLETED)
# 1. Define a Bessel Kernel
bessel_kernel_instance = BesselKernel(params={'sigma': 1.0, 'k': k})

# 2. Compute the covariance matrix K_**
with torch.no_grad():
    K_bessel = bessel_kernel_instance(test_pts).evaluate()
    K_bessel += 1e-2 * torch.eye(K_bessel.size(-1), device=K_bessel.device)

# 3. Sample from N(0, K_**)
prior_dist = gpytorch.distributions.MultivariateNormal(
    torch.zeros(n_pts), K_bessel
)
prior_sample_bessel = prior_dist.sample()

# 4. Plot the sample
plot_2d_field(xx, yy, prior_sample_bessel.reshape(xx.shape), 
              f"Sample from Bessel J0 Kernel Prior (k={k:.2f})")    

# %% Plane Wave Kernel GP Prior Sample (COMPLETED)
# 1. Define the Plane Wave Kernel

# Setup basis directions (e.g., 32 equally spaced directions)
n_basis_functions = 8
angle_range = 2 * np.pi
angles = np.arange(0, angle_range, angle_range / n_basis_functions)
posible_directions = np.concatenate(
    (np.cos(angles[:, None]), np.sin(angles[:, None])), axis=-1
)
DIRECTIONS_TENSOR = torch.as_tensor(posible_directions, dtype=torch.float32)

# Parameters for the components
COMMON_PARAMS = {
    # Using 1.0 for simplicity, or 1.0 / math.sqrt(n_basis_functions) for normalization
    'sigma_l_init': 1.0, 
    'k': k # Wavenumber
}

plane_wave_kernel_instance = HierarchicalPlaneWaveKernel(COMMON_PARAMS, DIRECTIONS_TENSOR)

# 2. Compute the covariance matrix K_**
with torch.no_grad():
    # K_pw is 2N x 2N, where N = 2500. K_pw is 5000 x 5000.
    K_pw = plane_wave_kernel_instance.forward(test_pts, test_pts)    # Apply a larger jitter for stability in the 5000x5000 matrix
    JITTER_TERM = 1e-3
    K_pw += JITTER_TERM * torch.eye(K_pw.size(-1), device=K_pw.device)

# 3. Sample from N(0, K_**)
# FIX: The mean vector must be 2*n_pts (5000) to match the 5000x5000 covariance matrix.
prior_dist = gpytorch.distributions.MultivariateNormal(
    torch.zeros(2 * n_pts), K_pw
)
prior_sample_pw_stacked = prior_dist.sample()

prior_sample_pw_real = prior_sample_pw_stacked[:n_pts]
# 4. Plot the sample
plot_2d_field(xx, yy, prior_sample_pw_real.reshape(xx.shape), 
              f"Sample from Plane Wave Kernel Prior (k={k:.2f}, N={n_basis_functions})")
# %% Sample some random pressure points from the sound field
n_meas = 60  # Number of measurement points
meas_indices = np.random.choice(n_pts, n_meas, replace=False)
meas_pts = test_pts[meas_indices, :]
pf_true = pf2  # True field for comparison
meas_pfs = pf_true[meas_indices]  # Using the diffuse field as "measurements"
# %% Plot the points on the field
fig, ax = plt.subplots(figsize=(6, 5))
ax = plot_2d_field(xx, yy, pf_true.real.reshape(xx.shape), 
                   "Diffuse Field with Measurement Points", ax=ax) 
ax.scatter(
    meas_pts[:, 0],
    meas_pts[:, 1],
    c="red",
    marker="x",
    s=100,
    label="Measurement Points",
)
ax.set_title("Diffuse Field with Measurement Points")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.legend()
plt.show()
# %% GP Regression Posterior Plots
class ExactGPModel(gpytorch.models.ExactGP):
    """A standard Exact GP Model using a Zero Mean.
    
    This serves as the base model for both Real GPs (RGP) where the 
    kernel outputs N x N, and Complex GPs (CGP) where the kernel 
    outputs 2N x 2N (stacking real/imag parts).
    """
    def __init__(self, train_x, train_y, likelihood, kernel):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = kernel

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        # Note: covar_x will be N x N for RGP kernels and 2N x 2N for CGP kernels.
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

# --- 2. Real GP Posterior Plotting (For RBF, Bessel, Periodic) ---
def plot_rgp_posterior(kernel_instance, kernel_name, train_x, meas_pfs, test_pts, xx, yy, plot_2d_field):
    """
    Plots the posterior for a standard Real Gaussian Process (RGP), 
    using only the Real part of the pressure field for training.
    
    This estimates and plots the real component of the pressure.
    """
    print(f"--- Running RGP Posterior for {kernel_name} ---")
    
    # Training Data: Only the Real component of the measurements
    train_y = torch.as_tensor(meas_pfs.real, dtype=torch.float32)

    # Initialize likelihood and model
    # Note: We use a simple GaussianLikelihood for the Real component
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = ExactGPModel(train_x, train_y, likelihood, kernel_instance)

    # Put the model in evaluation mode
    model.eval()
    likelihood.eval()

    # Make predictions on the test points
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        observed_pred = likelihood(model(test_pts))

    # Plot the posterior mean (Real Part)
    posterior_mean = observed_pred.mean
    plot_2d_field(xx, yy, posterior_mean.reshape(xx.shape), 
                  f"Posterior Mean (Real) with {kernel_name} Kernel")

    # Plot the uncertainty (Standard Deviation)
    posterior_std = observed_pred.variance.sqrt()
    plot_2d_field(xx, yy, posterior_std.reshape(xx.shape), 
                  f"Posterior Std Dev with {kernel_name} Kernel")


# --- 3. Complex GP Posterior Plotting (For Plane Wave) ---
def plot_cgp_posterior(kernel_instance, kernel_name, train_x, meas_pfs, test_pts, xx, yy, plot_2d_field):
    """
    Plots the posterior for a Complex Gaussian Process (CGP) modeled as a 
    joint Real GP (using stacked Real and Imaginary components for training).
    
    This function estimates the full complex pressure field and plots the real component.
    """
    print(f"--- Running CGP Posterior for {kernel_name} ---")
    
    # **MANDATORY FIX**: Stack the Real and Imaginary parts of the measurements
    train_y_real = torch.as_tensor(meas_pfs.real, dtype=torch.float32)
    train_y_imag = torch.as_tensor(meas_pfs.imag, dtype=torch.float32)
    train_y_stacked = torch.cat([train_y_real, train_y_imag])

    # Initialize likelihood and model
    # The training input X remains the spatial locations (N_meas x D)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = ExactGPModel(train_x, train_y_stacked, likelihood, kernel_instance)

    # Put the model in evaluation mode
    model.eval()
    likelihood.eval()

    # Make predictions on the test points
    # The prediction output will be a stacked vector of size 2*N_test
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        observed_pred = likelihood(model(test_pts))

    # Get the posterior mean and variance
    posterior_mean_stacked = observed_pred.mean
    posterior_var_stacked = observed_pred.variance
    
    # **FIX**: Split the stacked predictions into Real and Imaginary parts
    N_test = test_pts.size(0)
    
    posterior_mean_real = posterior_mean_stacked[:N_test]
    # posterior_mean_imag = posterior_mean_stacked[N_test:] 
    
    # For CGP, the variance calculation depends on the correlation. 
    # For plotting simplicity, we use the variance of the Real part, 
    # which is the first N_test elements of the variance vector.
    posterior_std_real = posterior_var_stacked[:N_test].sqrt()
    

    # Plot the posterior mean (Real Part)
    plot_2d_field(xx, yy, posterior_mean_real.reshape(xx.shape), 
                  f"Posterior Mean (Real) with {kernel_name} Kernel")
    
    # Plot the uncertainty (Standard Deviation of Real Part)
    plot_2d_field(xx, yy, posterior_std_real.reshape(xx.shape), 
                  f"Posterior Std Dev (Real) with {kernel_name} Kernel")


# --- 4. Execution Block (Assumes context variables are defined) ---

# Assuming 'meas_pts', 'meas_pfs', 'test_pts', 'xx', 'yy', 'k', 'lambda_', 'plot_2d_field', 
# 'DIRECTIONS_TENSOR', and 'COMMON_PARAMS' are defined in the running environment.

# 1. Anisotropic RBF Kernel Posterior
kernel_aniso_post = gpytorch.kernels.ScaleKernel(
    gpytorch.kernels.RBFKernel(ard_num_dims=2)
)
kernel_aniso_post.base_kernel.lengthscale = torch.tensor([[1.0, 3.0]])
kernel_aniso_post.outputscale = 1.0
# Real GP (RGP) - Estimates and plots the real component.
plot_rgp_posterior(kernel_aniso_post, "Anisotropic RBF", meas_pts, meas_pfs, test_pts, xx, yy, plot_2d_field)

# 2. RBF x Periodic Kernel Posterior
rbf_periodic_kernel_post = RBFxPeriodicKernel(
    period=lambda_, 
    lengthscale=2.0, 
    outputscale=1.0
)
# Real GP (RGP) - Estimates and plots the real component.
plot_rgp_posterior(rbf_periodic_kernel_post, "RBF x Periodic", meas_pts, meas_pfs, test_pts, xx, yy, plot_2d_field)

# 3. Bessel Kernel Posterior
bessel_kernel_post = BesselKernel(params={'sigma': 1.0, 'k': k})
# Real GP (RGP) - Estimates and plots the real component.
plot_rgp_posterior(bessel_kernel_post, "Bessel J0", meas_pts, meas_pfs, test_pts, xx, yy, plot_2d_field)
# %%
# 4. Plane Wave Kernel Posterior
plane_wave_kernel_post = HierarchicalPlaneWaveKernel(COMMON_PARAMS, DIRECTIONS_TENSOR)
# Complex GP (CGP) - Estimates complex pressure and plots the real component.
plot_rgp_posterior(plane_wave_kernel_post, "Plane Wave", meas_pts, meas_pfs, test_pts, xx, yy, plot_2d_field, hack = True)

# %%
