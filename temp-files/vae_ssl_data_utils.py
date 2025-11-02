"""
Data loading and preprocessing for VAE-SSL

Handles:
- RTF phase extraction from spectrograms
- Dataset balancing and splitting
- PyTorch Dataset classes for supervised/unsupervised data

Based on Bianco et al. (2021)
"""

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset, DataLoader


class RTFDataLoader:
    """
    Load and preprocess acoustic data for DOA estimation.
    
    Takes raw audio recordings, computes spectrograms, extracts RTF phase,
    and creates balanced train/test splits.
    """
    
    def __init__(self, data_path, nfft=256, add_noise=False, noise_db=20,
                 noise_seed=0, fs=16000, device=None, num_workers=0,
                 shuffle=True, norm_factor=np.pi, **kwargs):
        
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
        # convenience flag
        self.use_cuda = (self.device is not None) and (str(self.device).startswith('cuda') or str(self.device).startswith('mps'))
        
        # Load and process raw data
        self._load_and_process_data(add_noise, noise_db)
    
    def _load_and_process_data(self, add_noise, noise_db):
        """Load .mat file and extract spectrograms
        
        Data is in an obfuscated .mat file, which is speech convolved with RIRs obtained at DTU.
        Its not clear from original report whether noise addition was used during data
        preprocessing. Here we provide the option to add noise at a specified dB level.
        """
        
        # Load matlab file
        data_mat = sio.loadmat(self.data_path)
        data = data_mat['data']
        n_sequences = data.shape[0]
        
        # Initialize spectrogram processor
        spec_processor = SpectrogramProcessor(nfft=self.nfft)
        
        # Calculate noise level if adding noise
        noise_fraction = 10**(-noise_db/20) if add_noise else 0.0
        if add_noise:
            print(f'Adding noise: {noise_db} dB (fraction: {noise_fraction:.4f})')
        
        np.random.seed(self.noise_seed)
        
        # Process each sequence
        doas = []
        spectrograms = []
        
        for n in range(n_sequences):
            audio_sequence = data[n, 1]  # Audio from two mics
            doa = data[n, 0]
            
            # Split into two channels
            ch0 = audio_sequence[:, 0]
            ch1 = audio_sequence[:, 1]
            
            # Add noise if requested
            if add_noise:
                ch0 += noise_fraction * ch0.std() * np.random.randn(len(ch0))
                ch1 += noise_fraction * ch1.std() * np.random.randn(len(ch1))
            
            # Compute spectrograms (skip first 500 samples for stability)
            spec0 = spec_processor.compute_spectrogram(ch0[500:], windowing=True)
            spec1 = spec_processor.compute_spectrogram(ch1[500:], windowing=True)
            
            # Concatenate along frequency axis
            spec_combined = np.concatenate((spec0, spec1), axis=1)
            
            # Store (one DOA label per time frame)
            n_frames = spec_combined.shape[0]
            doas.extend([doa] * n_frames)
            spectrograms.extend(spec_combined.tolist())
        
        # Convert to arrays (make DOAs 1-D of plain ints) and make read-only
        self.doas = np.asarray(doas).astype(int).reshape(-1)
        self.spectrograms = np.array(spectrograms)
        
        self.doas.flags.writeable = False
        self.spectrograms.flags.writeable = False
        
        # Extract unique DOA labels as Python ints for stable hashing/comparison
        self.label_set = sorted({int(d) for d in self.doas.tolist()})
        
        print(f'Loaded {len(self.doas)} frames with {len(self.label_set)} DOA classes')
    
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
                        n_bins=127, plot=False):
        """
        Create PyTorch DataLoaders for VAE-SSL training.
        
        Returns:
            data_loaders: Dict with keys 'sup', 'unsup', 'test'
        """
        
        # Create sequences
        frame_dict, label_dict = self.create_sequences(
            n_frames=n_frames, 
            n_labels=n_labels, 
            plot=plot
        )
        
        # Extract RTF phase for each split
        for key in frame_dict.keys():
            frame_dict[key] = self.extract_rtf_phase(frame_dict[key], n_bins=n_bins)
            print(f'{key} shape: {frame_dict[key].shape}')
        
        # Create datasets
        dataset_sup = RTFDataset(
            frame_dict['train'], 
            label_dict['train'], 
            self.label_set,
            device=self.device
        )
        
        dataset_test = RTFDataset(
            frame_dict['test'], 
            label_dict['test'], 
            self.label_set,
            device=self.device
        )
        
        # Combine bad frames and test frames for unsupervised learning
        unsup_frames = np.concatenate([frame_dict['bad'], frame_dict['test']], axis=0)
        unsup_labels = np.concatenate([label_dict['bad'], label_dict['test']], axis=0)
        
        dataset_unsup = RTFDataset(
            unsup_frames, 
            unsup_labels, 
            self.label_set,
            device=self.device
        )
        
        # Create data loaders
        data_loaders = {
            'sup': DataLoader(
                dataset_sup, 
                batch_size=batch_size, 
                shuffle=self.shuffle, 
                num_workers=self.num_workers
            ),
            'unsup': DataLoader(
                dataset_unsup, 
                batch_size=batch_size, 
                shuffle=self.shuffle, 
                num_workers=self.num_workers
            ),
            'test': DataLoader(
                dataset_test, 
                batch_size=batch_size, 
                shuffle=self.shuffle, 
                num_workers=self.num_workers
            )
        }
        
        return data_loaders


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
        label_idx = self.label_set.index(self.labels[idx])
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
    
    def __init__(self, nfft=512, n_channels=1):
        self.nfft = nfft
        self.win_len = nfft
        self.hop_len = nfft // 2  # 50% overlap
        self.n_channels = n_channels
    
    def compute_spectrogram(self, audio, windowing=False):
        """
        Compute complex spectrogram.
        
        Args:
            audio: Audio signal (1D array)
            windowing: Whether to apply Hann window
            
        Returns:
            spectrogram: Complex array of shape (n_frames, n_bins, n_channels)
        """
        n_samples = len(audio)
        n_frames = int(np.ceil((n_samples - self.win_len) / self.hop_len))
        n_bins = self.nfft // 2 + 1
        
        # Create window
        if windowing:
            window = np.hanning(self.win_len)
        else:
            window = np.ones(self.win_len)
        
        # Compute STFT
        spectrogram = np.zeros((n_frames, n_bins, self.n_channels), dtype=complex)
        
        for frame_idx in range(n_frames):
            start_idx = frame_idx * self.hop_len
            audio_frame = audio[start_idx:start_idx + self.win_len]
            
            # Zero-pad if needed
            if len(audio_frame) < self.win_len:
                audio_frame = np.pad(audio_frame, (0, self.win_len - len(audio_frame)))
            
            # Apply window and FFT
            windowed = audio_frame * window
            spec = np.fft.fft(windowed, n=self.nfft, norm='ortho')[:n_bins]
            spectrogram[frame_idx, :, 0] = spec
        
        return np.squeeze(spectrogram)