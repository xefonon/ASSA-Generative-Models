import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import pyro.distributions as dist
import pyro

def check_input_shape(x_size, n_layers=2):
    """
    Verify that input dimensions work with our conv architecture.
    
    With kernel=3 and stride=2:
    - After conv: (size - 1) / 2
    - After deconv: size * 2 + 1
    
    Need integer dimensions at each layer.
    """
    size = np.array(list(x_size))
    layer_sizes = []
    
    for k in range(n_layers):
        size = (size - 1) / 2
        layer_sizes.append(size)
    
    if not all(size % 1 == 0.0):
        size_fixed = size.astype(int)
        for k in range(n_layers):
            size_fixed = size_fixed * 2 + 1
        raise ValueError(
            f"Input size {x_size} doesn't work with {n_layers} conv layers. "
            f"Try {tuple(size_fixed)} instead."
        )
    
    return [s.astype(int) for s in layer_sizes]


class CNN_yx(nn.Module):
    """
    Classifier network: RTF phase -> DOA class
    
    Architecture:
        Conv2d(1->32, k=3, s=2) -> ReLU
        Conv2d(32->64, k=3, s=2) -> ReLU
        Flatten -> Dropout(0.5)
        FC(flat_size -> 200) -> ReLU
        FC(200 -> n_classes) -> Softmax
    
    Args:
        x_size: Input RTF shape (time, freq), e.g., (31, 127)
        y_size: Number of DOA classes
        device: torch.device or str; model moved to this device if provided
        filts1, filts2: Number of filters in conv layers
    """
    
    def __init__(self, x_size=(31, 127), y_size=10, device=None,
                 filts1=32, filts2=64, cnn_sup=False, **kwargs):
        super().__init__()
        
        self.x_size = x_size
        self.y_size = y_size
        self.filts1 = filts1
        self.filts2 = filts2
        self.device = torch.device(device) if isinstance(device, str) else device
        
        # Check that dimensions work out
        self.layer_sizes = check_input_shape(x_size, n_layers=2)
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, filts1, kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(filts1, filts2, kernel_size=3, stride=2)
        
        # Fully connected layers
        flat_size = filts2 * self.layer_sizes[1][0] * self.layer_sizes[1][1]
        self.fc1 = nn.Linear(flat_size, 200)
        self.fc2 = nn.Linear(200, y_size)
        
        self.dropout = nn.Dropout(0.5)
        
        # For standalone CNN classifier, batch dim is first
        self.batch_dim = 0 if cnn_sup else -2

        # Move module to device if provided
        if self.device is not None:
            self.to(self.device)
    
    def forward(self, x):
        batch_size = x.shape[self.batch_dim]
        
        # Reshape to (batch, channels, height, width)
        x = x.reshape(-1, 1, self.x_size[0], self.x_size[1])
        
        # Conv layers with ReLU
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)  # <--- No softmax here
        
        # Reshape back
        logits = logits.reshape(-1, batch_size, self.y_size).squeeze()
        return logits
    
    def reset(self):
        """Reinitialize all parameters"""
        for layer in [self.conv1, self.conv2, self.fc1, self.fc2]:
            layer.reset_parameters()


class CNN_zxy(nn.Module):
    """
    Encoder network: (RTF phase, DOA) -> latent distribution
    
    Takes both x and y as input, outputs mean and std of latent z.
    
    Architecture:
        Conv2d(1->32, k=3, s=2) -> ReLU
        Conv2d(32->64, k=3, s=2) -> ReLU
        Flatten -> Dropout(0.5)
        FC_x(flat_size -> 200)
        FC_y(y_size -> 200)
        Combine: h = ReLU(FC_x + FC_y)
        FC_loc(200 -> z_dim)
        FC_scale(200 -> z_dim) -> Exp
    
    Args:
        x_size: Input RTF shape
        y_size: Number of DOA classes
        z_dim: Latent space dimensionality
        device: torch.device or str; model moved to this device if provided
    """
    
    def __init__(self, x_size=(31, 127), y_size=10, z_dim=50, device=None,
                 filts1=32, filts2=64, **kwargs):
        super().__init__()
        
        self.x_size = x_size
        self.y_size = y_size
        self.z_dim = z_dim
        self.filts1 = filts1
        self.filts2 = filts2
        self.device = torch.device(device) if isinstance(device, str) else device
        
        self.layer_sizes = check_input_shape(x_size, n_layers=2)
        
        # Conv layers for x
        self.conv1 = nn.Conv2d(1, filts1, kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(filts1, filts2, kernel_size=3, stride=2)
        
        # FC layers
        flat_size = filts2 * self.layer_sizes[1][0] * self.layer_sizes[1][1]
        self.fc_x = nn.Linear(flat_size, 200)
        self.fc_y = nn.Linear(y_size, 200)
        
        # Output layers for z distribution
        self.fc_loc = nn.Linear(200, z_dim)
        self.fc_scale = nn.Linear(200, z_dim)
        
        self.dropout = nn.Dropout(0.5)

        # Move module to device if provided
        if self.device is not None:
            self.to(self.device)
    
    def forward(self, inputs):
        x, y = inputs
        batch_size = x.shape[-2]
        
        # Process x through conv layers
        x = x.reshape(-1, 1, self.x_size[0], self.x_size[1])
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc_x(x)
        
        # Process y through FC layer
        y = self.fc_y(y)
        
        # Combine x and y representations
        h = F.relu(x + y)
        
        # Output latent distribution parameters
        z_loc = self.fc_loc(h)
        z_scale = torch.exp(self.fc_scale(h))
        
        # Reshape for batch processing
        z_loc = z_loc.view(-1, batch_size, self.z_dim)
        z_scale = z_scale.view(-1, batch_size, self.z_dim)
        
        return z_loc, z_scale
    
    def reset(self):
        """Reinitialize all parameters"""
        for layer in [self.conv1, self.conv2, self.fc_x, self.fc_y,
                      self.fc_loc, self.fc_scale]:
            layer.reset_parameters()


class CNN_xyz(nn.Module):
    """
    Decoder network: (DOA, latent) -> RTF phase distribution
    
    Takes y and z, outputs mean and std of reconstructed x.
    
    Architecture:
        FC_y(y_size -> 200)
        FC_z(z_dim -> 200)
        Combine: h = ReLU(FC_y + FC_z)
        FC(200 -> flat_size) -> ReLU
        Reshape to (batch, 64, h, w)
        ConvTranspose2d(64->32, k=3, s=2) -> ReLU
        ConvTranspose2d(32->1, k=3, s=2) -> Tanh (for loc)
        [Parallel branch for scale with Sigmoid]
    
    Args:
        x_size: Output RTF shape
        y_size: Number of DOA classes
        z_dim: Latent space dimensionality
        device: torch.device or str; model moved to this device if provided
    """
    
    def __init__(self, x_size=(31, 127), y_size=10, z_dim=50, device=None,
                 filts1=32, filts2=64, **kwargs):
        super().__init__()
        
        self.x_size = x_size
        self.y_size = y_size
        self.z_dim = z_dim
        self.filts1 = filts1
        self.filts2 = filts2
        self.device = torch.device(device) if isinstance(device, str) else device
        
        self.layer_sizes = check_input_shape(x_size, n_layers=2)
        
        # FC layers for y and z
        self.fc_y = nn.Linear(y_size, 200)
        self.fc_z = nn.Linear(z_dim, 200)
        
        # Upsampling FC layer
        flat_size = filts2 * self.layer_sizes[1][0] * self.layer_sizes[1][1]
        self.fc_up = nn.Linear(200, flat_size)
        
        # Transposed conv layers (for mean)
        self.deconv1 = nn.ConvTranspose2d(filts2, filts1, kernel_size=3, stride=2)
        self.deconv2 = nn.ConvTranspose2d(filts1, 1, kernel_size=3, stride=2)
        
        # Parallel branch for scale
        self.deconv1_scale = nn.ConvTranspose2d(filts2, filts1, kernel_size=3, stride=2)
        self.deconv2_scale = nn.ConvTranspose2d(filts1, 1, kernel_size=3, stride=2)
        
        self.dropout = nn.Dropout(0.5)

        # Move module to device if provided
        if self.device is not None:
            self.to(self.device)
    
    def forward(self, inputs):
        z, y = inputs
        batch_size = y.shape[-2]
        
        # Combine y and z
        h = F.relu(self.fc_z(z) + self.fc_y(y))
        h = F.relu(self.dropout(self.fc_up(h)))
        
        # Reshape for deconv layers
        h = h.view(-1, self.filts2, self.layer_sizes[1][0], self.layer_sizes[1][1])
        
        # Decode to mean
        x_loc = F.relu(self.deconv1(h))
        x_loc = self.deconv2(x_loc)
        
        # Decode to scale (parallel branch)
        x_scale = F.relu(self.deconv1_scale(h))
        x_scale = self.deconv2_scale(x_scale)
        
        # Flatten and apply output activations
        flat_size = self.x_size[0] * self.x_size[1]
        x_loc = x_loc.view(-1, batch_size, flat_size)
        x_scale = x_scale.view(-1, batch_size, flat_size)
        
        x_loc = torch.tanh(x_loc)  # Keep in [-1, 1]
        x_scale = torch.sigmoid(x_scale) * 10.0  # Scale uncertainty
        
        return x_loc, x_scale
    
    def reset(self):
        """Reinitialize all parameters"""
        for layer in [self.fc_y, self.fc_z, self.fc_up,
                      self.deconv1, self.deconv2,
                      self.deconv1_scale, self.deconv2_scale]:
            layer.reset_parameters()

class TruncatedNormal(dist.Rejector):
    """Normal distribution truncated to [-1, 1]"""
    def __init__(self, loc, scale, cuda_id=None):
        propose = dist.Normal(loc, scale)
        min_x = torch.tensor(-1.0).to(loc.device)
        max_x = torch.tensor(1.0).to(loc.device)
        
        def log_prob_accept(x):
            valid = (x >= min_x) & (x <= max_x)
            return valid.float().log()
        
        cdf_min = dist.Normal(loc, scale).cdf(min_x)
        cdf_max = dist.Normal(loc, scale).cdf(max_x)
        log_scale = torch.log(cdf_max - cdf_min)
        
        super().__init__(propose, log_prob_accept, log_scale)

class SSVAE(nn.Module):
    """Semi-supervised VAE for DOA estimation"""
    
    def __init__(self, encoder_y, encoder_z, decoder, 
                 z_dim=50, y_size=10, cuda_id=None, aux_loss_multiplier=1.0):
        super().__init__()
        self.encoder_y = encoder_y
        self.encoder_z = encoder_z
        self.decoder = decoder
        self.z_dim = z_dim
        self.y_size = y_size
        self.cuda_id = cuda_id
        self.aux_loss_multiplier = aux_loss_multiplier
    
    def model(self, xs, ys=None):
        pyro.module("ss_vae", self)
        batch_size = xs.size(0)
        
        with pyro.plate("data", batch_size):
            # Sample latent factors
            prior_loc = torch.zeros(batch_size, self.z_dim, device=xs.device)
            prior_scale = torch.ones(batch_size, self.z_dim, device=xs.device)
            zs = pyro.sample("z", dist.Normal(prior_loc, prior_scale).to_event(1))
            
            # Sample or observe DOA label
            alpha_prior = torch.ones(batch_size, self.y_size, device=xs.device) / self.y_size
            ys = pyro.sample("y", dist.OneHotCategorical(alpha_prior), obs=ys)
            
            # Generate RTF phase
            x_loc, x_scale = self.decoder([zs, ys])
            pyro.sample("x", TruncatedNormal(x_loc, x_scale, self.cuda_id).to_event(1), obs=xs)
    
    def guide(self, xs, ys=None):
        # Expected xs shape: [B, TxF] - (batch_size, 31x127)
        batch_size = xs.size(0)
        
        with pyro.plate("data", batch_size):
            # Infer label if not provided
            if ys is None:
                alpha = torch.nn.functional.softmax(self.encoder_y(xs), dim=-1)
                ys = pyro.sample("y", dist.OneHotCategorical(alpha))
            
            # Infer latent factors
            z_loc, z_scale = self.encoder_z([xs, ys])
            pyro.sample("z", dist.Normal(z_loc, z_scale).to_event(1))
    

    def model_classify(self, xs, ys=None, **kwargs):
        """
        this model is used to add an auxiliary (supervised) loss as described in the
        Kingma et al., "Semi-Supervised Learning with Deep Generative Models".
        """
        # register all pytorch (sub)modules with pyro
        pyro.module("ss_vae", self)

        self.encoder_y.train()

        # inform Pyro that the variables in the batch of xs, ys are conditionally independent
        with pyro.plate("data"):
            if ys is not None:
                alpha = self.encoder_y.forward(xs)
                alpha = torch.nn.functional.softmax(alpha, dim=-1)
                with pyro.poutine.scale(scale=self.aux_loss_multiplier): 
                    pyro.sample("y_aux", dist.OneHotCategorical(alpha), obs=ys)
    def guide_classify(self, xs, ys=None, **kwargs):
        """
        dummy guide function to accompany model_classify in inference
        """
        pass

    def classify(self, xs):
        """Predict DOA from RTF phase"""
        self.encoder_y.eval()
        with torch.no_grad():
            alpha = torch.nn.functional.softmax(self.encoder_y(xs), dim=-1)
            return alpha.argmax(dim=-1)

def evaluate_model_performance(model, data_loaders, doa_classes, device='cpu'):
    """
    Comprehensive evaluation: accuracy, MAE, error distribution.
    Similar to Bianco et al. paper metrics.
    """
    model.eval()
    all_preds = []
    all_true = []
    model = model.to(device)
    with torch.no_grad():
        for xs, ys in data_loaders['test']:
            xs = xs.to(device)
            ys = ys.to(device)
            preds = model.classify(xs)
            all_preds.append(preds.cpu())
            all_true.append(ys.argmax(dim=1).cpu())
    
    predictions = torch.cat(all_preds)
    true_labels = torch.cat(all_true)
    
    # Accuracy
    accuracy = (predictions == true_labels).float().mean().item()
    
    # MAE in degrees
    if isinstance(doa_classes, list):
        doa_classes = torch.tensor(doa_classes, dtype=torch.float32)
    pred_angles = doa_classes[predictions]
    true_angles = doa_classes[true_labels]
    mae = torch.abs(pred_angles - true_angles).mean().item()
    errors = (pred_angles - true_angles).numpy()
    
    print(f"\n{'='*60}")
    print(f"PERFORMANCE EVALUATION")
    print(f"{'='*60}")
    print(f"Test Accuracy: {accuracy*100:.2f}%")
    print(f"Mean Absolute Error: {mae:.2f}°")
    print(f"Std Dev of Errors: {errors.std():.2f}°")
    print(f"{'='*60}\n")
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    
    # Confusion matrix
    cm = confusion_matrix(true_labels.numpy(), predictions.numpy())
    sns.heatmap(cm, annot=False, cmap='Blues', ax=axes[0], cbar_kws={'label': 'Count'})
    axes[0].set_xlabel('Predicted DOA class')
    axes[0].set_ylabel('True DOA class')
    axes[0].set_title(f'Confusion Matrix\n(Acc: {accuracy*100:.1f}%)')
    
    # Error distribution
    axes[1].hist(errors, bins=40, edgecolor='black', alpha=0.7, color='steelblue')
    axes[1].axvline(0, color='r', linestyle='--', linewidth=2, label='Zero error')
    axes[1].axvline(mae, color='orange', linestyle='--', linewidth=2, label=f'MAE: {mae:.1f}°')
    axes[1].axvline(-mae, color='orange', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Error (degrees)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'Error Distribution\n(MAE: {mae:.2f}°, σ: {errors.std():.2f}°)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    # Predicted vs True scatter
    axes[2].scatter(true_angles.numpy(), pred_angles.numpy(), alpha=0.3, s=10)
    axes[2].plot([-90, 90], [-90, 90], 'r--', linewidth=2, label='Perfect prediction')
    axes[2].set_xlabel('True DOA (degrees)')
    axes[2].set_ylabel('Predicted DOA (degrees)')
    axes[2].set_title('Predicted vs True DOA')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    axes[2].set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig('vae_ssl_performance.png', dpi=150, bbox_inches='tight')
    print("Saved performance plot to: vae_ssl_performance.png")
    plt.show()
    
    return {
        'accuracy': accuracy,
        'mae': mae,
        'errors': errors,
        'predictions': predictions.numpy(),
        'true_labels': true_labels.numpy()
    }


def create_doa_sweep_plot(model, doa_classes, n_samples=20, device='cpu'):
    """
    Create RTF phase sweep across all DOAs.
    Similar to Bianco et al. Figure 4.
    
    Shows:
    - Theoretical phase pattern
    - VAE reconstructed phase (mean)
    - Reconstruction uncertainty (std)
    - Generated phase from prior
    """
    model.eval()
    n_classes = len(doa_classes)
    n_freq = 127
    n_time = 31
    
    # Storage
    recon_mean = np.zeros((n_freq, n_classes))
    recon_std = np.zeros((n_freq, n_classes))
    gen_mean = np.zeros((n_freq, n_classes))
    
    print(f"\nGenerating DOA sweep across {n_classes} classes...")
    
    with torch.no_grad():
        for idx, doa_angle in enumerate(doa_classes):
            if idx % 5 == 0:
                print(f"  Processing DOA class {idx+1}/{n_classes} ({doa_angle:.0f}°)")
            
            # One-hot label
            y = torch.zeros(n_samples, n_classes, device=device)
            y[:, idx] = 1.0
            
            # Reconstruction (sample z from posterior approximation)
            z_recon = torch.randn(n_samples, model.z_dim, device=device)
            x_loc_r, x_scale_r = model.decoder([z_recon, y])
            recons = TruncatedNormal(x_loc_r, x_scale_r, model.cuda_id).sample()
            recons = recons.reshape(n_samples, n_time, n_freq)
            
            # Average over time and samples
            recon_mean[:, idx] = recons.mean(dim=(0, 1)).cpu().numpy()
            recon_std[:, idx] = recons.std(dim=(0, 1)).cpu().numpy()
            
            # Generation from prior
            z_gen = torch.randn(n_samples, model.z_dim, device=device)
            x_loc_g, x_scale_g = model.decoder([z_gen, y])
            gens = TruncatedNormal(x_loc_g, x_scale_g, model.cuda_id).sample()
            gens = gens.reshape(n_samples, n_time, n_freq)
            gen_mean[:, idx] = gens.mean(dim=(0, 1)).cpu().numpy()
    
    # Theoretical phase (simplified model)
    mic_spacing = 0.05  # 5 cm
    c = 343  # speed of sound (m/s)
    freqs = np.linspace(0, 8000, n_freq)
    theoretical = np.zeros((n_freq, n_classes))
    
    for idx, angle_deg in enumerate(doa_classes):
        angle_rad = np.deg2rad(angle_deg)
        theoretical[:, idx] = 2 * np.pi * freqs * mic_spacing * np.sin(angle_rad) / c
    theoretical = np.arctan2(np.sin(theoretical), np.cos(theoretical))  # wrap to [-π, π]
    
    # Create plot
    fig, axes = plt.subplots(4, 1, figsize=(12, 14))
    
    extent = [doa_classes[0], doa_classes[-1], 0, 8]
    
    # (a) Theoretical
    im1 = axes[0].imshow(theoretical, aspect='auto', cmap='twilight',
                         extent=extent, origin='lower', vmin=-np.pi, vmax=np.pi)
    axes[0].set_ylabel('Frequency (kHz)', fontsize=11)
    axes[0].set_title('(a) Theoretical RTF phase pattern', fontsize=12, fontweight='bold')
    axes[0].tick_params(labelbottom=False)
    cbar1 = plt.colorbar(im1, ax=axes[0], label='Phase (rad)')
    
    # (b) Reconstructed
    im2 = axes[1].imshow(recon_mean, aspect='auto', cmap='twilight',
                         extent=extent, origin='lower', vmin=-1, vmax=1)
    axes[1].set_ylabel('Frequency (kHz)', fontsize=11)
    axes[1].set_title('(b) VAE Reconstructed (mean over samples)', fontsize=12, fontweight='bold')
    axes[1].tick_params(labelbottom=False)
    cbar2 = plt.colorbar(im2, ax=axes[1], label='Normalized phase')
    
    # (c) Uncertainty
    im3 = axes[2].imshow(recon_std, aspect='auto', cmap='viridis',
                         extent=extent, origin='lower', vmin=0)
    axes[2].set_ylabel('Frequency (kHz)', fontsize=11)
    axes[2].set_title('(c) Reconstruction uncertainty (std dev)', fontsize=12, fontweight='bold')
    axes[2].tick_params(labelbottom=False)
    cbar3 = plt.colorbar(im3, ax=axes[2], label='Standard deviation')
    
    # (d) Generated
    im4 = axes[3].imshow(gen_mean, aspect='auto', cmap='twilight',
                         extent=extent, origin='lower', vmin=-1, vmax=1)
    axes[3].set_xlabel('DOA (degrees)', fontsize=11)
    axes[3].set_ylabel('Frequency (kHz)', fontsize=11)
    axes[3].set_title('(d) Generated from prior p(z)', fontsize=12, fontweight='bold')
    cbar4 = plt.colorbar(im4, ax=axes[3], label='Normalized phase')
    
    plt.tight_layout()
    plt.savefig('vae_ssl_doa_sweep.png', dpi=150, bbox_inches='tight')
    print("\nSaved DOA sweep plot to: vae_ssl_doa_sweep.png\n")
    plt.show()
