"""
Neural network architectures for VAE-SSL

Three CNN-based networks:
- CNN_yx: Classifier q(y|x) for DOA estimation
- CNN_zxy: Encoder q(z|x,y) for latent inference
- CNN_xyz: Decoder p(x|y,z) for RTF generation

Based on Bianco et al. (2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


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
        x = F.softmax(self.fc2(x), dim=-1)
        
        # Reshape back
        x = x.reshape(-1, batch_size, self.y_size).squeeze()
        
        return x
    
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