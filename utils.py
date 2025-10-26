import math
import torch
import gpytorch
import numpy as np
import matplotlib.pyplot as plt

def mat_stack_real_imag(mat):
    mat_stack = np.concatenate(
        (
            np.concatenate((mat.real, -mat.imag), axis=-1),
            np.concatenate((mat.imag, mat.real), axis=-1),
        ),
        axis=0,
    )
    return mat_stack

def torch_mat_stack_real_imag(mat: torch.Tensor) -> torch.Tensor:
    mat_stack = torch.cat(
        (
            torch.cat((mat.real, -mat.imag), dim=-1),
            torch.cat((mat.imag, mat.real), dim=-1),
        ),
        dim=0,
    )
    return mat_stack
def create_2d_grid(n_pts_per_dim: int = 50)-> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.linspace(-5, 5, n_pts_per_dim)
    y = torch.linspace(-5, 5, n_pts_per_dim)
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    grid_pts = torch.stack([xx.flatten(), yy.flatten()], dim=-1)
    return grid_pts, xx, yy

# Helper function for plotting
def plot_2d_field(xx: np.ndarray, yy: np.ndarray, field: np.ndarray, title: str = '2D Field', 
                  ax: plt.Axes = None,
                  cmap = "coolwarm") -> None:
    """Plot a 2D field using contourf.
     Args:
         xx (np.ndarray): Meshgrid x-coordinates.
         yy (np.ndarray): Meshgrid y-coordinates.
         field (np.ndarray): 2D field values to plot.
         title (str, optional): Title of the plot. Defaults to '2D Field'.
     """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    contour = ax.tricontourf(xx.flatten(), yy.flatten(), field.flatten(), levels=50, cmap=cmap)
    plt.colorbar(contour, ax=ax)
    ax.set_title(title)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    return ax

def adjustSNR(sig: np.ndarray, snrdB: float = 40, td: bool = True) -> np.ndarray:
    """
    Adjust the Signal to Noise Ratio (SNR) of a signal.

    Args:
        sig (np.ndarray): Original signal.
        snrdB (float, optional): Desired SNR in decibels. Defaults to 40.
        td (bool, optional): If True, treat signal as time-domain. Defaults to True.
    Returns:
        np.ndarray: Noisy signal with adjusted SNR.
    """
    sig = np.asarray(sig)
    
    power_sig = np.mean(np.abs(sig) ** 2) if td else np.mean(np.abs(sig) ** 2) * 2

    snr_linear = 10 ** (snrdB / 10)
    power_noise = power_sig / snr_linear

    if td:
        noise = np.sqrt(power_noise) * np.random.normal(size=sig.shape)
    else:
        real_noise = np.random.normal(loc=0, scale=np.sqrt(2) / 2, size=sig.shape)
        imag_noise = np.random.normal(loc=0, scale=np.sqrt(2) / 2, size=sig.shape)
        noise = real_noise + 1j * imag_noise
        noise = np.sqrt(power_noise) * abs(noise) * np.exp(1j * np.angle(noise))

    noisy_sig = sig + noise
    return noisy_sig

def plane_wave_field(grid: np.ndarray, k_vec: np.ndarray, omega: float, t: float = 0.) -> np.ndarray:
    """
    Generate a plane wave field over a grid of points.

    Args:
        grid (np.ndarray): Nx3 array of spatial points.
        k_vec (np.ndarray): Wave vector (3D).
        omega (float): Angular frequency.
        t (float): Time instant.

    Returns:
        np.ndarray: Complex field values at each grid point.
    """
    k_vec = np.asarray(k_vec)
    grid = np.asarray(grid)
    phase = grid @ k_vec - omega * t
    field = np.exp(1j * phase)
    return field