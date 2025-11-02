"""
Data loading and preprocessing for VAE-SSL

Handles:
- RTF phase extraction from spectrograms
- Dataset balancing and splitting
- PyTorch Dataset classes for supervised/unsupervised data

Based on Bianco et al. (2021)
"""

import hashlib
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy import signal
import torch
from torch.utils.data import Dataset, DataLoader
from numpy.lib.stride_tricks import sliding_window_view
from tqdm import tqdm

class RTFDataLoader:
    """
    Load and preprocess acoustic data for DOA estimation.
    
    Takes raw audio recordings, computes spectrograms, extracts RTF phase,
    and creates balanced train/test splits.
    """
    
    def __init__(self, data_path, nfft=256, add_noise=False, noise_db=20,
                 noise_seed=0, fs=16000, device=None, num_workers=0,
                 shuffle=True, norm_factor=np.pi,
                 cache_dir=".cache", use_cache=True, overwrite_cache=False,
                 **kwargs):
        
        self.nfft = nfft
        self.data_path = data_path
        self.noise_seed = noise_seed
        # Backward-compat: if legacy cuda_id provided, map to device
        if device is None and 'cuda_id' in kwargs and kwargs['cuda_id'] is not None:
            device = f"cuda:{kwargs['cuda_id']}"
        self.device = torch.device(device) if isinstance(device, str) else device
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.norm_factor = norm_factor
        self.fs = fs
        self.add_noise = add_noise
        self.noise_db = noise_db
        # convenience flag
        self.use_cuda = (self.device is not None) and (str(self.device).startswith('cuda') or str(self.device).startswith('mps'))
        # caching
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.use_cache = use_cache
        self.overwrite_cache = overwrite_cache
        
        # Load and process raw data
        self._load_and_process_data(add_noise, noise_db)

    def _base_cache_key(self, add_noise: bool, noise_db: float) -> str:
        """Create a short, stable cache key that uniquely identifies the
        pre-processing configuration for the underlying frames (pre-sequencing).
        """
        parts = {
            "data_path": str(Path(self.data_path).resolve()),
            "nfft": self.nfft,
            "fs": self.fs,
            "noise": int(bool(add_noise)),
            "noise_db": float(noise_db),
            "noise_seed": int(self.noise_seed),
            "norm_factor": float(self.norm_factor),
        }
        key_str = "|".join(f"{k}={v}" for k, v in sorted(parts.items()))
        return hashlib.md5(key_str.encode("utf-8")).hexdigest()[:12]
    
    def _load_and_process_data(self, add_noise, noise_db):
        """Load .mat file and extract spectrograms
        
        Data is in an obfuscated .mat file, which is speech convolved with RIRs obtained at DTU.
        Its not clear from original report whether noise addition was used during data
        preprocessing. Here we provide the option to add noise at a specified dB level.
        """
        
        # Attempt to load cached pre-processed frames (pre-sequencing)
        base_key = self._base_cache_key(add_noise, noise_db)
        spectro_cache = self.cache_dir / f"spectro_{base_key}.npz"

        if self.use_cache and spectro_cache.exists() and not self.overwrite_cache:
            cached = np.load(spectro_cache, allow_pickle=False)
            self.doas = cached["doas"]
            self.spectrograms = cached["spectrograms"]
            self.label_set = cached["label_set"].tolist()
            print(f"Loaded cached pre-processed frames from {spectro_cache}")
            print(f'Loaded {len(self.doas)} frames with {len(self.label_set)} DOA classes')
            return

        # Load matlab file and compute spectrograms
        data_mat = sio.loadmat(self.data_path)
        data = data_mat['data']
        n_sequences = data.shape[0]
        
        # Initialize spectrogram processor
        spec_processor = SpectrogramProcessor(nfft=self.nfft, fs=self.fs)
        
        # Calculate noise level if adding noise
        noise_fraction = 10**(-noise_db/20) if add_noise else 0.0
        if add_noise:
            print(f'Adding noise: {noise_db} dB (fraction: {noise_fraction:.4f})')
        
        np.random.seed(self.noise_seed)
        
        # Process each sequence
        doas = []
        spectrograms = []
        for n in tqdm(range(n_sequences), desc="Processing sequences"):
            # first column: DOA, second column: audio data (2 channels)
            audio_sequence = data[n, 1]  # Audio from two mics
            doa = data[n, 0]
            
            # Split into two channels
            ch0 = audio_sequence[:, 0]
            ch1 = audio_sequence[:, 1]
            
            # Add noise if requested
            if add_noise:
                ch0 = ch0.astype(np.float64, copy=False)
                ch1 = ch1.astype(np.float64, copy=False)
                ch0 = ch0 + noise_fraction * ch0.std() * np.random.randn(len(ch0))
                ch1 = ch1 + noise_fraction * ch1.std() * np.random.randn(len(ch1))
            
            # Compute spectrograms (skip first 500 samples for stability)
            spec0 = spec_processor.compute_spectrogram(ch0[500:], windowing=True)
            spec1 = spec_processor.compute_spectrogram(ch1[500:], windowing=True)
            
            # Concatenate along frequency axis
            spec_combined = np.concatenate((spec0, spec1), axis=1)
            
            # Store (one DOA label per time frame)
            n_frames = spec_combined.shape[0]
            doas.extend([int(doa)] * n_frames)
            spectrograms.append(spec_combined)
        
        # Convert to arrays (make DOAs 1-D of plain ints) and make read-only
        self.doas = np.asarray(doas, dtype=int).reshape(-1)
        self.spectrograms = np.vstack(spectrograms)
        
        self.doas.flags.writeable = False
        self.spectrograms.flags.writeable = False
        
        # Extract unique DOA labels as Python ints for stable hashing/comparison
        self.label_set = sorted({int(d) for d in self.doas.tolist()})
        
        print(f'Loaded {len(self.doas)} frames with {len(self.label_set)} DOA classes')

        # Save cache
        if self.use_cache and (self.overwrite_cache or not spectro_cache.exists()):
            np.savez_compressed(
                spectro_cache,
                doas=self.doas,
                spectrograms=self.spectrograms,
                label_set=np.array(self.label_set, dtype=int),
            )
            print(f"Cached pre-processed frames to {spectro_cache}")
    
    def create_sequences(self, n_frames=10, n_labels=100, plot=False):
        """
        Create multi-frame sequences and split into train/test.
        
        Args:
            n_frames: Number of consecutive frames per sequence
            n_labels: Total number of labeled examples to use for training
            plot: Whether to plot label distributions
            
        Returns:
            frame_dict: Dict with keys 'train', 'test', 'bad'
            label_dict: Dict with corresponding labels
        """
        
        # Sliding window to create sequences
        sequences = []
        sequence_labels = []
        label_consistency = []  # 0 if all frames have same label, 1 otherwise
        
        for k in range(len(self.spectrograms) - n_frames + 1):
            seq_frames = self.spectrograms[k:k+n_frames, :]
            seq_labels = self.doas[k:k+n_frames]
            
            sequences.append(seq_frames)
            
            # Check if all frames in sequence have same DOA
            if np.all(seq_labels == seq_labels[0]):
                sequence_labels.append(int(seq_labels[0]))
                label_consistency.append(0)  # Good sequence
            else:
                sequence_labels.append(int(seq_labels[0]))
                label_consistency.append(1)  # Mixed labels (use for unsupervised)
        
        sequences = np.array(sequences)
        sequence_labels = np.array(sequence_labels)
        label_consistency = np.array(label_consistency)
        
        # Split into good (consistent) and bad (mixed) sequences
        good_mask = label_consistency == 0
        good_sequences = sequences[good_mask]
        good_labels = sequence_labels[good_mask]
        
        bad_sequences = sequences[~good_mask]
        bad_labels = sequence_labels[~good_mask]
        
        # Optionally shuffle for deterministic splits
        if not self.shuffle:
            np.random.seed(0)
            shuffle_idx = np.random.permutation(len(good_sequences))
            good_sequences = good_sequences[shuffle_idx]
            good_labels = good_labels[shuffle_idx]
        
        # Balance dataset across DOA classes
        sequences_by_class = {int(doa): [] for doa in self.label_set}
        for seq, label in zip(good_sequences, good_labels):
            sequences_by_class[int(label)].append(seq)
        
        # Find minimum class size
        min_class_size = min(len(seqs) for seqs in sequences_by_class.values())
        
        # Compute train/test split
        n_classes = len(self.label_set)
        assert n_labels >= n_classes, f"Need at least {n_classes} labels (one per class)"
        
        n_per_class = n_labels // n_classes
        train_indices = np.linspace(0, min_class_size-1, n_per_class).astype(int)
        test_indices = np.array([i for i in range(min_class_size) if i not in train_indices])
        
        # Extract train and test sets
        train_sequences = []
        train_labels = []
        test_sequences = []
        test_labels = []
        
        for doa_class, seqs in sequences_by_class.items():
            for idx in train_indices:
                train_sequences.append(seqs[idx])
                train_labels.append(doa_class)
            for idx in test_indices:
                test_sequences.append(seqs[idx])
                test_labels.append(doa_class)
        
        train_sequences = np.array(train_sequences)
        train_labels = np.array(train_labels, dtype=int).reshape(-1, 1)
        test_sequences = np.array(test_sequences)
        test_labels = np.array(test_labels, dtype=int).reshape(-1, 1)
        
        print(f'Created {len(train_labels)} labeled and {len(test_labels)} test examples')
        
        # Optional visualization
        if plot:
            import matplotlib.pyplot as plt
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            ax1.hist(train_labels, bins=len(self.label_set))
            ax1.set_title('Labeled (training) data distribution')
            ax2.hist(test_labels, bins=len(self.label_set))
            ax2.set_title('Test data distribution')
            plt.tight_layout()
            plt.show()
        
        return {
            'train': train_sequences,
            'test': test_sequences,
            'bad': bad_sequences
        }, {
            'train': train_labels,
            'test': test_labels,
            'bad': bad_labels
        }

    def _extract_rtf_phase_per_frame(self, spectrograms_flat, n_bins=127):
        """Fast vectorized RTF phase for per-frame spectrograms.

        Args:
            spectrograms_flat: (N_frames, 2*n_freqs) complex array
            n_bins: number of frequency bins to keep
        Returns:
            rtf_phase: (N_frames, n_bins) float32 normalized by norm_factor
        """
        n_freqs = spectrograms_flat.shape[-1] // 2
        assert n_bins <= n_freqs, f"Too many bins: {n_bins} > {n_freqs}"
        spec0 = spectrograms_flat[:, :n_freqs]
        spec1 = spectrograms_flat[:, n_freqs:]
        # H21 = Y2 * conj(Y1) / |Y1|^2
        numerator = spec1 * np.conj(spec0)
        denominator = spec0 * np.conj(spec0)
        rtf = numerator / (denominator + 1e-12)  # avoid div-by-zero
        rtf_phase = np.angle(rtf)[:, :n_bins] / float(self.norm_factor)
        return rtf_phase.astype(np.float32, copy=False)

    def _compute_or_load_rtf_frames(self, n_bins: int, add_noise: bool, noise_db: float):
        base_key = self._base_cache_key(add_noise, noise_db)
        rtf_cache = self.cache_dir / f"rtf_{base_key}_b{n_bins}.npz"
        if self.use_cache and rtf_cache.exists() and not self.overwrite_cache:
            cached = np.load(rtf_cache, allow_pickle=False)
            return cached["rtf_frames"], cached["doas"], cached["label_set"].tolist()

        rtf_frames = self._extract_rtf_phase_per_frame(self.spectrograms, n_bins=n_bins)
        if self.use_cache:
            np.savez_compressed(
                rtf_cache, rtf_frames=rtf_frames, doas=self.doas,
                label_set=np.array(self.label_set, dtype=int)
            )
            print(f"Cached RTF frames to {rtf_cache}")
        return rtf_frames, self.doas, self.label_set

    def _windows_to_good_bad(self, rtf_frames, doas, n_frames):
        """Create sliding windows and split into good/bad sequences quickly."""
        # Make sliding windows over frames (N_seq, n_frames, n_bins)
        seq_rtf = sliding_window_view(rtf_frames, window_shape=(n_frames, rtf_frames.shape[1]))
        # seq_rtf shape: (N_seq, 1, n_frames, n_bins) -> squeeze axis 1
        seq_rtf = np.squeeze(seq_rtf, axis=1)

        # Label windows (N_seq, n_frames)
        seq_labels = sliding_window_view(doas, window_shape=n_frames)
        # Good if all labels in window are identical
        good_mask = np.all(seq_labels == seq_labels[:, :1], axis=1)

        good_sequences = seq_rtf[good_mask].copy()
        good_labels = seq_labels[good_mask, 0].astype(int).copy()
        bad_sequences = seq_rtf[~good_mask].copy()
        bad_labels = seq_labels[~good_mask, 0].astype(int).copy()
        return good_sequences, good_labels, bad_sequences, bad_labels

    def _compute_or_load_sequences(self, n_frames: int, n_bins: int, add_noise: bool, noise_db: float):
        base_key = self._base_cache_key(add_noise, noise_db)
        seq_cache = self.cache_dir / f"seq_{base_key}_b{n_bins}_f{n_frames}.npz"
        if self.use_cache and seq_cache.exists() and not self.overwrite_cache:
            cached = np.load(seq_cache, allow_pickle=False)
            return (
                cached["good_sequences"], cached["good_labels"],
                cached["bad_sequences"], cached["bad_labels"]
            )

        # Ensure rtf frames are available
        rtf_frames, doas, _ = self._compute_or_load_rtf_frames(n_bins, add_noise, noise_db)
        good_sequences, good_labels, bad_sequences, bad_labels = self._windows_to_good_bad(rtf_frames, doas, n_frames)

        if self.use_cache:
            np.savez_compressed(
                seq_cache,
                good_sequences=good_sequences,
                good_labels=good_labels,
                bad_sequences=bad_sequences,
                bad_labels=bad_labels,
            )
            print(f"Cached sequences to {seq_cache}")
        return good_sequences, good_labels, bad_sequences, bad_labels
    
    def extract_rtf_phase(self, spectrograms, n_bins=127):
        """
        Extract RTF phase from two-channel spectrograms.
        
        RTF phase = angle(spec1 * conj(spec0) / |spec0|^2)
        
        Args:
            spectrograms: Array of shape (n_samples, n_frames, 2*n_freqs)
            n_bins: Number of frequency bins to keep
            
        Returns:
            rtf_phase: Array of shape (n_samples, n_frames, n_bins)
        """
        n_freqs = spectrograms.shape[-1] // 2
        assert n_bins <= n_freqs, f"Too many bins: {n_bins} > {n_freqs}"
        
        # Split into two channels
        spec0 = spectrograms[:, :, :n_freqs]
        spec1 = spectrograms[:, :, n_freqs:]
        
        # Compute RTF: H21 = Y2/Y1 = Y2*conj(Y1) / |Y1|^2
        numerator = spec1 * np.conj(spec0)
        denominator = spec0 * np.conj(spec0)
        rtf = numerator / denominator
        
        # Extract phase and normalize
        rtf_phase = np.angle(rtf)[:, :, :n_bins]
        rtf_phase /= self.norm_factor
        
        return rtf_phase
    
    def get_data_loaders(self, n_frames=10, n_labels=100, batch_size=256, 
                        n_bins=127, plot=False, add_noise=None, noise_db=None,
                        label_set=None, drop_last_train=False):
        """
        Create PyTorch DataLoaders for VAE-SSL training.
        
        Returns:
            data_loaders: Dict with keys 'sup', 'unsup', 'test'
        """
        
        # Default to loader's noise settings if not provided
        if add_noise is None:
            add_noise = bool(self.add_noise)
        if noise_db is None:
            noise_db = float(self.noise_db)

        # Use cached fast path: compute per-frame RTF once, then window and split
        good_sequences, good_labels, bad_sequences, bad_labels = self._compute_or_load_sequences(
            n_frames=n_frames, n_bins=n_bins, add_noise=add_noise, noise_db=noise_db
        )

        # Balance dataset across DOA classes from good sequences
        sequences_by_class = {int(doa): [] for doa in self.label_set}
        for seq, label in zip(good_sequences, good_labels):
            sequences_by_class[int(label)].append(seq)

        min_class_size = min(len(seqs) for seqs in sequences_by_class.values())
        n_classes = len(self.label_set)
        assert n_labels >= n_classes, f"Need at least {n_classes} labels (one per class)"
        n_per_class = n_labels // n_classes
        train_indices = np.linspace(0, max(0, min_class_size - 1), n_per_class).astype(int)
        test_indices = np.array([i for i in range(min_class_size) if i not in set(train_indices.tolist())])

        train_sequences, train_labels = [], []
        test_sequences, test_labels = [], []
        for doa_class, seqs in sequences_by_class.items():
            for idx in train_indices:
                train_sequences.append(seqs[idx])
                train_labels.append(doa_class)
            for idx in test_indices:
                test_sequences.append(seqs[idx])
                test_labels.append(doa_class)

        frame_dict = {
            'train': np.array(train_sequences, dtype=np.float32),
            'test': np.array(test_sequences, dtype=np.float32),
            'bad': bad_sequences.astype(np.float32, copy=False)
        }
        label_dict = {
            'train': np.asarray(train_labels, dtype=int),
            'test': np.asarray(test_labels, dtype=int),
            'bad': np.asarray(bad_labels, dtype=int)
        }

        # Report shapes
        for key in frame_dict.keys():
            print(f"{key} shape: {frame_dict[key].shape}")

        # Create datasets in RTF domain (already extracted)
        label_set_to_use = list(self.label_set if label_set is None else label_set)
        dataset_sup = RTFDataset(
            frame_dict['train'], label_dict['train'], label_set_to_use, device=self.device
        )
        dataset_test = RTFDataset(
            frame_dict['test'], label_dict['test'], label_set_to_use, device=self.device
        )
        # Unsupervised = bad + test
        unsup_frames = np.concatenate([frame_dict['bad'], frame_dict['test']], axis=0)
        unsup_labels = np.concatenate([
            label_dict['bad'].reshape(-1), label_dict['test'].reshape(-1)
        ], axis=0)
        dataset_unsup = RTFDataset(
            unsup_frames, unsup_labels, label_set_to_use, device=self.device
        )
        
        # Create data loaders
        pin_memory = bool(self.use_cuda)
        persistent = self.num_workers > 0
        data_loaders = {
            'sup': DataLoader(
                dataset_sup, 
                batch_size=batch_size, 
                shuffle=self.shuffle, 
                num_workers=self.num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent,
                drop_last=drop_last_train,
            ),
            'unsup': DataLoader(
                dataset_unsup, 
                batch_size=batch_size, 
                shuffle=self.shuffle, 
                num_workers=self.num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent,
                drop_last=drop_last_train,
            ),
            'test': DataLoader(
                dataset_test, 
                batch_size=batch_size, 
                shuffle=False, 
                num_workers=self.num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent,
                drop_last=False,
            )
        }
        
        return data_loaders

    def warm_cache(self, n_frames_list=(31,), n_bins_list=(127,), add_noise=None, noise_db=None):
        """Precompute and persist caches for given (n_frames, n_bins) combos.

        This avoids any preprocessing on subsequent runs and is the easiest
        way to speed up notebooks and scripts.
        """
        if add_noise is None:
            add_noise = bool(self.add_noise)
        if noise_db is None:
            noise_db = float(self.noise_db)

        # Ensure base spectrogram cache exists (already created in __init__)
        for nf in n_frames_list:
            for nb in n_bins_list:
                _ = self._compute_or_load_sequences(n_frames=nf, n_bins=nb, add_noise=add_noise, noise_db=noise_db)
        print(f"Cache warmed for frames={list(n_frames_list)} and bins={list(n_bins_list)}")


class RTFDataset(Dataset):
    """
    PyTorch Dataset for RTF phase sequences.
    
    Returns flattened RTF phase and one-hot encoded DOA labels.
    """
    
    def __init__(self, rtf_array, rtf_labels, label_set, device=None):
        self.rtf_array = rtf_array
        self.labels = rtf_labels
        self.label_set = label_set
        self.device = torch.device(device) if isinstance(device, str) else device
    
    def __len__(self):
        return len(self.rtf_array)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        # One-hot encode label
        label_onehot = np.zeros(len(self.label_set), dtype=np.float32)
        # Robustly convert label to Python int
        lbl = self.labels[idx]
        if isinstance(lbl, (list, tuple, np.ndarray)):
            lbl = int(np.asarray(lbl).reshape(-1)[0])
        else:
            lbl = int(lbl)
        label_idx = self.label_set.index(lbl)
        label_onehot[label_idx] = 1.0
        
        # Flatten RTF frames
        rtf_flat = self.rtf_array[idx].flatten().astype(np.float32)
        
        # Convert to tensors
        rtf_tensor = torch.from_numpy(rtf_flat)
        label_tensor = torch.from_numpy(label_onehot)
        
        if self.device is not None:
            rtf_tensor = rtf_tensor.to(self.device)
            label_tensor = label_tensor.to(self.device)
        return rtf_tensor, label_tensor


class SpectrogramProcessor:
    """Compute STFT spectrograms from audio"""
    
    def __init__(self, nfft=512, n_channels=1, fs=16000):
        self.nfft = nfft
        self.win_len = nfft
        self.hop_len = nfft // 2  # 50% overlap
        self.n_channels = n_channels
        self.fs = fs
    
    def compute_spectrogram(self, audio, windowing=False):
        """
        Compute complex spectrogram.
        
        Args:
            audio: Audio signal (1D array)
            windowing: Whether to apply Hann window
            
        Returns:
            spectrogram: Complex array of shape (n_frames, n_bins, n_channels)
        """
        # Choose window
        window = 'hann' if windowing else 'boxcar'
        # Fast, vectorized STFT from SciPy
        f, t, Zxx = signal.stft(
            audio,
            fs=self.fs,
            window=window,
            nperseg=self.win_len,
            noverlap=self.win_len - self.hop_len,
            nfft=self.nfft,
            boundary=None,
            padded=False,
            return_onesided=True,
        )
        # Return shape (n_frames, n_bins) or (n_frames, n_bins, n_channels)
        spec = Zxx.T  # (n_frames, n_bins)
        if self.n_channels == 1:
            return spec
        # For API compatibility, expand last dim if multiple channels requested
        return np.repeat(spec[:, :, None], self.n_channels, axis=2)