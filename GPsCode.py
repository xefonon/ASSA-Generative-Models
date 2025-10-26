# %% Imports
from utils import create_2d_grid, plot_2d_field, adjustSNR, plane_wave_field
from kernel_fncs import (
    RBFxPeriodicKernel, 
    BesselKernel, 
    RealPartPlaneWaveKernel,
    ImagPartPlaneWaveKernel,
    IsotropicRBFKernel,
    RotationalAnisotropicRBFKernel,
    plot_gp_posterior,
    plot_complex_gp_posterior
)
import math
import torch
import gpytorch
from gpytorch.kernels import ScaleKernel
import numpy as np
import matplotlib.pyplot as plt

# %% Create spatial grid
test_pts, xx, yy = create_2d_grid(n_pts_per_dim=50)
n_pts = test_pts.shape[0]

# %% Define acoustic parameters
freq = 125  # Hz
c = 343.0   # m/s
omega = 2 * math.pi * freq
k = omega / c  # Wavenumber

# %% Generate test sound fields

# Single plane wave
k_vec = k * np.array([1.0, 0.0])
pf_single = plane_wave_field(test_pts.numpy(), k_vec, omega)

# Superposition of 4 plane waves
k_vecs = k * np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
amplitudes = np.array([1.0, 0.8, 0.6, 0.4])
pf_super = sum(amplitudes[i] * plane_wave_field(test_pts.numpy(), k_vecs[i], omega)
               for i in range(len(amplitudes)))

# Diffuse field (many random plane waves)
n_waves = 500
angles = np.linspace(0, 2*np.pi, n_waves, endpoint=False)
k_vecs_diffuse = k * np.column_stack([np.cos(angles), np.sin(angles)])
amplitude_diffuse = 1.0 / np.sqrt(n_waves)
phases = np.random.uniform(0, 2*np.pi, n_waves)
pf_diffuse = sum(amplitude_diffuse * np.exp(1j*phases[i]) *
                 plane_wave_field(test_pts.numpy(), k_vecs_diffuse[i], omega)
                 for i in range(n_waves))

# Add noise
snr_db = 20
pf_single = adjustSNR(pf_single, snr_db, td=False)
pf_super = adjustSNR(pf_super, snr_db, td=False)
pf_diffuse = adjustSNR(pf_diffuse, snr_db, td=False)

# %% Visualize sound fields
fig, axs = plt.subplots(1, 3, figsize=(18, 5))
plot_2d_field(xx, yy, pf_single.real, "Single Plane Wave (125 Hz)", axs[0])
plot_2d_field(xx, yy, pf_super.real, "Superposition of 4 Plane Waves (125 Hz)", axs[1])
plot_2d_field(xx, yy, pf_diffuse.real, "Diffuse Field Approximation (125 Hz)", axs[2])
plt.tight_layout()
plt.show()

# %% Sample from Isotropic/Anisotropic RBF kernel priors

# Anisotropic kernel with rotation
angle = 0.0
Q = torch.tensor([
    [np.cos(angle), -np.sin(angle)],
    [np.sin(angle), np.cos(angle)]
], dtype=torch.float32)

kernel_aniso = ScaleKernel(
    RotationalAnisotropicRBFKernel(ard_num_dims=2, Q_matrix=Q)
)
kernel_aniso.outputscale = 1.0
kernel_aniso.base_kernel.lengthscale = torch.tensor([1.0, 3.0])

# Isotropic kernel
kernel_iso = IsotropicRBFKernel(params={'scale': 1.0})

# Sample from priors
with torch.no_grad():
    K_aniso = kernel_aniso(test_pts).evaluate() + 1e-4 * torch.eye(n_pts)
    K_iso = kernel_iso(test_pts, test_pts) + 1e-4 * torch.eye(n_pts)

prior_sample_iso = gpytorch.distributions.MultivariateNormal(
    torch.zeros(n_pts), K_iso
).sample()

prior_sample_aniso = gpytorch.distributions.MultivariateNormal(
    torch.zeros(n_pts), K_aniso
).sample()

plot_2d_field(xx, yy, prior_sample_iso.reshape(xx.shape),
              "Sample from Isotropic RBF Prior (l=1)")
plot_2d_field(xx, yy, prior_sample_aniso.reshape(xx.shape),
              "Sample from Anisotropic RBF Prior (l_x=1, l_y=3)")

# %% Sample from RBF × Periodic kernel prior
wavelength = 2 * np.pi / k
kernel_periodic = RBFxPeriodicKernel(
    period=wavelength,
    lengthscale=2.0,
    outputscale=1.0
)

with torch.no_grad():
    K_periodic = kernel_periodic(test_pts, test_pts) + 1e-4 * torch.eye(n_pts)

prior_sample_periodic = gpytorch.distributions.MultivariateNormal(
    torch.zeros(n_pts), K_periodic
).sample()

plot_2d_field(xx, yy, prior_sample_periodic.reshape(xx.shape),
              f"Sample from RBF×Periodic Prior (λ={wavelength:.2f} m)")

# %% Sample from Bessel kernel prior
kernel_bessel = BesselKernel(params={'sigma': 1.0, 'k': k})

with torch.no_grad():
    K_bessel = kernel_bessel(test_pts, test_pts) + 1e-2 * torch.eye(n_pts)

prior_sample_bessel = gpytorch.distributions.MultivariateNormal(
    torch.zeros(n_pts), K_bessel
).sample()

plot_2d_field(xx, yy, prior_sample_bessel.reshape(xx.shape),
              f"Sample from Bessel J0 Kernel Prior (k={k:.2f})")

# %% Sample from Plane Wave kernel prior
n_basis_functions = 8
angles = np.linspace(0, 2*np.pi, n_basis_functions, endpoint=False)
directions = np.column_stack([np.cos(angles), np.sin(angles)])
directions_tensor = torch.tensor(directions, dtype=torch.float32)

params_pw = {'sigma_l_init': 1.0, 'k': k}
kernel_pw_real = RealPartPlaneWaveKernel(params_pw, directions_tensor)
kernel_pw_imag = ImagPartPlaneWaveKernel(params_pw, directions_tensor)

with torch.no_grad():
    K_pw_real = kernel_pw_real(test_pts, test_pts).evaluate() + 1e-3 * torch.eye(n_pts)
    K_pw_imag = kernel_pw_imag(test_pts, test_pts).evaluate() + 1e-3 * torch.eye(n_pts)

# Sample from complex GP (block diagonal covariance)
K_pw_block = torch.block_diag(K_pw_real, K_pw_imag)
prior_sample_pw = gpytorch.distributions.MultivariateNormal(
    torch.zeros(2 * n_pts), K_pw_block
).sample()

prior_sample_pw_real = prior_sample_pw[:n_pts]

plot_2d_field(xx, yy, prior_sample_pw_real.reshape(xx.shape),
              f"Sample from Plane Wave Kernel Prior (k={k:.2f}, N={n_basis_functions})")

# %% Generate measurement data
n_meas = 60
meas_indices = np.random.choice(n_pts, n_meas, replace=False)
meas_pts = test_pts[meas_indices]
pf_true = pf_super
meas_values = pf_true[meas_indices]

# Visualize measurement locations
fig, ax = plt.subplots(figsize=(6, 5))
plot_2d_field(xx, yy, pf_true.real.reshape(xx.shape),
              "Sound Field with Measurement Points", ax=ax)
ax.scatter(meas_pts[:, 0], meas_pts[:, 1], 
           c="red", marker="x", s=100, label="Measurements")
ax.legend()
plt.show()

# %% GP Regression with real-valued kernels (using real part only)
plot_gp_posterior(kernel_iso, "Isotropic RBF", 
                  meas_pts, meas_values.real, test_pts, xx, yy)

plot_gp_posterior(kernel_aniso, "Anisotropic RBF", 
                  meas_pts, meas_values.real, test_pts, xx, yy)

plot_gp_posterior(kernel_periodic, "RBF×Periodic", 
                  meas_pts, meas_values.real, test_pts, xx, yy)

plot_gp_posterior(kernel_bessel, "Bessel J0", 
                  meas_pts, meas_values.real, test_pts, xx, yy)

# %% GP Regression with complex plane wave kernel
mean_complex, stddev_complex = plot_complex_gp_posterior(
    kernel_pw_real, kernel_pw_imag, "Plane Wave",
    meas_pts, meas_values, test_pts, xx, yy
)

# The full complex prediction is available if needed
print(f"Complex mean shape: {mean_complex.shape}")
print(f"Complex stddev shape: {stddev_complex.shape}")
# %%
