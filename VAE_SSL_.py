# Auto-generated from notebook: VAE_SSL_.ipynb
# This script concatenates all Python code cells in order.

# %% [imports and setup]
# all imports
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import pyro

from vae_ssl_utils import (
    CNN_yx,
    CNN_zxy,
    CNN_xyz,
    SSVAE,
    TruncatedNormal,
    evaluate_model_performance,
    create_doa_sweep_plot,
)
from vae_ssl_data_utils import RTFDataLoader
from vaessl_lightning import SSVAE_Lit, RTFDataModule
import pytorch_lightning as pl

# initialize random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
pyro.set_rng_seed(42)

# initalize global variables
DEVICE = torch.device("mps")
USE_REAL_DATA = True
SYNTH_IN_LOAD = False  # if False, use the separate 'Generate synthetic data for demo' section
RUN_TRAINING = True
TRAINING_EPOCHS = 15
USE_CUDA = torch.cuda.is_available()
TRAIN_DATA_PATH = "data/DTU_RIR_speech_train.mat"
VALID_DATA_PATH = "data/DTU_RIR_speech_valid.mat"

# %% [network definitions]
# Import our utility networks
# Define network dimensions
x_size = (31, 127)  # RTF phase dimensions
y_size = 19  # Number of DOA classes
z_dim = 50  # Latent space size
noise_db = 20  # SNR for data loading
nfft = 256  # FFT size for data loading
add_noise = True  # Whether to add noise during data loading


# Initialize the three networks (will be rebuilt if y_size mismatch is detected after loading data)
encoder_y = CNN_yx(x_size=x_size, y_size=y_size, device=DEVICE)
encoder_z = CNN_zxy(x_size=x_size, y_size=y_size, z_dim=z_dim, device=DEVICE)
decoder = CNN_xyz(x_size=x_size, y_size=y_size, z_dim=z_dim, device=DEVICE)

print(f"Networks initialized on {DEVICE}")
print(f"Encoder_y params: {sum(p.numel() for p in encoder_y.parameters()):,}")
print(f"Encoder_z params: {sum(p.numel() for p in encoder_z.parameters()):,}")
print(f"Decoder params: {sum(p.numel() for p in decoder.parameters()):,}")

# %% [ssvae model]

# Initialize model
ssvae = SSVAE(encoder_y, encoder_z, decoder, z_dim=z_dim, y_size=y_size, cuda_id=0 if USE_CUDA else None)
ssvae.to(DEVICE)

print("SSVAE model ready")

# %% [load data]
if USE_REAL_DATA:
    # Load actual recorded RTF data
    from vae_ssl_data_utils import RTFDataLoader

    train_loader = RTFDataLoader(
        data_path=TRAIN_DATA_PATH,
        nfft=nfft,
        add_noise=add_noise,
        noise_db=noise_db,
        device=DEVICE,
        # num_workers=4,   # optional speed-up
    )
    train_dls = train_loader.get_data_loaders(n_frames=31, n_labels=100, batch_size=64, n_bins=127, plot=False)

    # 2) VALIDATION (use the 'test' split from valid file)
    valid_loader = RTFDataLoader(
        data_path=VALID_DATA_PATH,
        nfft=nfft,
        add_noise=add_noise,
        noise_db=noise_db,
        device=DEVICE,
        # num_workers=4,
    )
    valid_dls = valid_loader.get_data_loaders(
        n_frames=31,
        n_labels=max(100, len(train_loader.label_set)),  # value unused for val split
        batch_size=64,
        n_bins=127,
        plot=False,
        label_set=train_loader.label_set,  # enforce same class order as training
        drop_last_train=False,
    )
    # Build combined loaders dict for Lightning (sup/unsup from train, test from valid)
    data_loaders = {
        "sup": train_dls["sup"],  # sup - (supervised/labeled)
        "unsup": train_dls["unsup"],  # unsup - (unsupervised/unlabeled)
        "test": valid_dls["test"],  # test - (validation set)
        "val_sup": valid_dls["sup"],  # val_sup - (validation supervised)
        "val_unsup": valid_dls["unsup"],  # val_unsup - (validation unsupervised)
    }

    # Adjust model y_size if label dimension differs
    detected_y_size = len(train_loader.label_set)
    if detected_y_size != y_size:
        y_size = detected_y_size
        encoder_y = CNN_yx(x_size=x_size, y_size=y_size, device=DEVICE)
        encoder_z = CNN_zxy(x_size=x_size, y_size=y_size, z_dim=z_dim, device=DEVICE)
        decoder = CNN_xyz(x_size=x_size, y_size=y_size, z_dim=z_dim, device=DEVICE)
        ssvae = SSVAE(encoder_y, encoder_z, decoder, z_dim=z_dim, y_size=y_size, cuda_id=0 if USE_CUDA else None)
        ssvae.to(DEVICE)

    # Sanity check: fetch a batch
    xs_sup_batch, ys_sup_batch = next(iter(data_loaders["sup"]))
    xs_unsup_batch, _ = next(iter(data_loaders["unsup"]))

    print("Real data loaded:")
    print(f"  Supervised batch: {xs_sup_batch.shape}")
    print(f"  Unsupervised batch: {xs_unsup_batch.shape}")
    print(f"  DOA classes: {train_loader.label_set}")

else:
    if SYNTH_IN_LOAD:
        # Generate synthetic data for demonstration (inline option)
        def generate_synthetic_rtf(doa_class, batch_size=64, noise_level=0.1):
            """Create frequency-dependent phase patterns based on DOA."""
            freqs = torch.linspace(0, np.pi, 127)
            times = torch.linspace(0, 1, 31)
            doa_angle = (doa_class - 4.5) / 4.5 * np.pi / 2
            phase_shift = doa_angle * freqs.unsqueeze(0)
            rtf = torch.sin(phase_shift.unsqueeze(0) + times.unsqueeze(1).unsqueeze(2))
            rtf = rtf + noise_level * torch.randn_like(rtf)
            rtf = torch.tanh(rtf)
            rtf = rtf.repeat(batch_size, 1, 1).reshape(batch_size, -1)
            return rtf

        # Create labeled data
        n_sup = 100
        n_unsup = 900
        y_size = 10
        xs_sup, ys_sup = [], []
        for c in range(y_size):
            xs_sup.append(generate_synthetic_rtf(c, batch_size=n_sup // y_size))
            y_onehot = torch.zeros(n_sup // y_size, y_size)
            y_onehot[:, c] = 1.0
            ys_sup.append(y_onehot)
        xs_sup = torch.cat(xs_sup, dim=0)
        ys_sup = torch.cat(ys_sup, dim=0)

        # Create unlabeled data
        xs_unsup = []
        for _ in range(n_unsup // y_size):
            for c in range(y_size):
                xs_unsup.append(generate_synthetic_rtf(c, batch_size=1))
        xs_unsup = torch.cat(xs_unsup, dim=0)

        print("Synthetic data generated (inline in Load section):")
        print(f"  Labeled: {xs_sup.shape}")
        print(f"  Unlabeled: {xs_unsup.shape}")
    else:
        print(
            "Synthetic mode selected. Use the 'Generate synthetic data for demo' section below for a single definition of generate_synthetic_rtf and data creation."
        )
# %% [visualization of a batch of 6]
# plot a few examples from supervised batch
if USE_REAL_DATA:
    idx_start = 24
    idx_end = idx_start + 6
    example = xs_sup_batch[idx_start:idx_end].reshape(6, 31, 127).cpu().numpy()
    true_class = ys_sup_batch[idx_start:idx_end].argmax(dim=1).cpu().numpy()
elif not USE_REAL_DATA and SYNTH_IN_LOAD:
    example = xs_sup[0:6].reshape(6, 31, 127).numpy()
    true_class = ys_sup[0:6].argmax(dim=1).numpy()
else:
    example = None

if example is not None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for i, ax in enumerate(axes.flat):
        im = ax.imshow(example[i], aspect="auto", cmap="twilight", origin="lower")
        ax.set_xlabel("Frequency bin")
        ax.set_ylabel("Time frame")
        ax.set_title(f"Example {i + 1} (class {true_class[i]})")
    plt.colorbar(im, ax=axes.ravel().tolist(), label="Normalized phase", fraction=0.046, pad=0.04)
    plt.suptitle(f"{'Real' if USE_REAL_DATA else 'Synthetic'} RTF phase examples from supervised batch", fontsize=16, y=1.02)
    plt.show()
else:
    print("Visualization deferred to the 'Generate synthetic data for demo' section.")

# %% [generate synthetic data for demo]

# %% [training loop]
if RUN_TRAINING and "data_loaders" in locals():
    # Lightning DataModule from our prepared loaders
    dm = RTFDataModule(data_loaders)
    # Lightning model wrapper around SSVAE
    lit_model = SSVAE_Lit(ssvae, lr=5e-4, alpha = 100)
    # Trainer auto-selects accelerator (cpu/cuda/mps)
    trainer = pl.Trainer(
        max_epochs=TRAINING_EPOCHS,
        accelerator="auto",
        devices=1,
        log_every_n_steps=10,
        limit_val_batches=1.0,
        num_sanity_val_steps=0,
    )
    trainer.fit(lit_model, datamodule=dm)
elif RUN_TRAINING and "data_loaders" not in locals():
    print("Training is enabled, but 'data_loaders' is not defined.")
    print(
        "Either set USE_REAL_DATA=True to build real-data loaders, or adapt the synthetic section to construct a 'data_loaders' dict for training."
    )
else:
    print("Training is DISABLED. Set RUN_TRAINING=True in the setup cell to train.")
    print("The model will use random weights, so accuracy will be low (~10%).")

# %% [inference/classification on validation]
if USE_REAL_DATA and "data_loaders" in locals():
    val_loader = data_loaders["test"]
    def _unpack_batch(b):
        # dict: prefer 'test' -> 'sup' -> 'unsup'
        if isinstance(b, dict):
            b = b.get("test", b.get("sup", b.get("unsup", None)))
        # list/tuple: [(xs, ys), ...] or (xs, ys)
        if isinstance(b, (list, tuple)):
            if len(b) == 2 and not isinstance(b[0], (list, tuple)):
                return b[0], b[1]
            if len(b) > 0 and isinstance(b[0], (list, tuple)):
                # Take the first entry if a combined structure slips through
                return b[0]
        # single tensor fallback
        return b, None

    # Ensure model is on same device as data
    sample = next(iter(val_loader))
    xs0, ys0 = _unpack_batch(sample)
    if xs0 is None or ys0 is None:
        raise RuntimeError("Validation loader must yield (xs, ys) batches.")
    device = xs0.device
    ssvae = ssvae.to(device)
    ssvae.eval()

    all_preds, all_true = [], []
    with torch.no_grad():
        for batch in val_loader:
            xs_b, ys_b = _unpack_batch(batch)
            if xs_b is None or ys_b is None:
                continue
            preds = ssvae.classify(xs_b.to(device))
            all_preds.append(preds.cpu())                       # keep as tensors
            all_true.append(ys_b.argmax(dim=1).cpu())           # targets as tensors
    if all_preds:
        predictions = torch.cat(all_preds)
        true_labels = torch.cat(all_true)
        accuracy = (predictions == true_labels).float().mean().item()
        print(f"\nValidation accuracy: {accuracy * 100:.1f}%")

        cm = confusion_matrix(true_labels.numpy(), predictions.numpy())
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=range(y_size), yticklabels=range(y_size))
        plt.xlabel("Predicted DOA class")
        plt.ylabel("True DOA class")
        plt.title(f"Validation Confusion Matrix (Acc: {accuracy * 100:.1f}%)")
        plt.tight_layout()
        plt.show()

# %% [comprehensive performance evaluation]

# Run comprehensive evaluation
if USE_REAL_DATA and "data_loaders" in locals():
    print("\n" + "=" * 60)
    print("STARTING COMPREHENSIVE EVALUATION")
    print("=" * 60)

    # Get DOA classes
    doa_classes_list = train_loader.label_set
    doa_classes_tensor = torch.tensor(doa_classes_list, dtype=torch.float32)

    # Performance metrics
    results = evaluate_model_performance(ssvae, data_loaders, doa_classes_tensor, device=DEVICE)

    # DOA sweep visualization
    create_doa_sweep_plot(ssvae, doa_classes_list, n_samples=30, device=DEVICE)

    print("Evaluation complete! Check the generated plots.")
else:
    print("\nSkipping evaluation (real data not available)")


# %% [generation examples]
def generate_rtf_for_doa(model, doa_class, n_samples=5):
    """Generate synthetic RTF patterns for a specific DOA"""
    model.eval()
    H, W = 31, 127
    device = next(model.parameters()).device

    # One-hot DOA and latent z
    y = torch.zeros(n_samples, model.y_size, device=device)
    y[:, doa_class] = 1.0
    z = torch.randn(n_samples, model.z_dim, device=device)

    with torch.no_grad():
        x_loc, x_scale = model.decoder([z, y])
        tn = TruncatedNormal(x_loc, x_scale, model.cuda_id)
        samples = tn.sample() if x_loc.shape[0] == n_samples else tn.sample((n_samples,))

    # Reshape to (N, H, W)
    if samples.dim() == 2 and samples.shape[1] == H * W:
        samples = samples.view(-1, H, W)
    elif samples.dim() == 3:
        if samples.shape[1] == 1 and samples.shape[2] == H * W:
            samples = samples[:, 0].view(-1, H, W)
        elif samples.shape[1:] != (H, W) and samples.numel() % (H * W) == 0:
            samples = samples.reshape(-1, H, W)
    elif samples.dim() == 4 and samples.shape[1] == 1:
        samples = samples[:, 0]

    return samples


# Generate examples for a specific DOA class
if USE_REAL_DATA:
    target_class = min(3, y_size - 1)  # Class 3 or less if fewer classes
    print(f"\nGenerating samples for DOA class {target_class}...")
    generated = generate_rtf_for_doa(ssvae, doa_class=target_class, n_samples=4)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for idx, ax in enumerate(axes.flat):
        sample = generated[idx].detach().cpu().numpy()
        im = ax.imshow(sample, aspect="auto", cmap="twilight", origin="lower")
        ax.set_xlabel("Frequency bin")
        ax.set_ylabel("Time frame")
        ax.set_title(f"Sample {idx + 1}")
    plt.colorbar(im, ax=axes.ravel().tolist(), label="Phase", fraction=0.046, pad=0.04)
    plt.suptitle(f"Generated RTF phase for DOA class {target_class}", fontsize=14, y=1.00)
    plt.tight_layout()
    plt.savefig("vae_ssl_generated_samples.png", dpi=150, bbox_inches="tight")
    print("Saved generation examples to: vae_ssl_generated_samples.png")
    plt.show()

print("\n" + "=" * 60)
print("SCRIPT COMPLETE")
print("=" * 60)
