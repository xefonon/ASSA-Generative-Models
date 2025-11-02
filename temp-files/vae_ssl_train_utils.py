"""
Training and evaluation utilities for VAE-SSL

Functions for:
- Semi-supervised training loops
- Accuracy and MAE computation
- Model evaluation
- Model saving/loading
"""

import torch
from pathlib import Path
import time


def train_vaessl(model, data_loaders, optimizer, losses, n_epochs=100,
                early_stop_patience=20, save_path=None, verbose=True):
    """
    Complete training loop for VAE-SSL with early stopping.
    
    Args:
        model: SSVAE instance
        data_loaders: Dict with 'sup', 'unsup', 'test' DataLoaders
        optimizer: Pyro optimizer
        losses: List of SVI loss objects
        n_epochs: Maximum number of epochs
        early_stop_patience: Stop if no improvement for this many epochs
        save_path: Where to save best model (None = don't save)
        verbose: Print progress
        
    Returns:
        history: Dict with training metrics
    """
    
    best_accuracy = 0.0
    patience_counter = 0
    history = {
        'train_loss_sup': [],
        'train_loss_unsup': [],
        'train_acc': [],
        'val_acc': []
    }
    
    n_sup = len(data_loaders['sup'].dataset)
    n_unsup = len(data_loaders['unsup'].dataset)
    n_sup_batches = len(data_loaders['sup'])
    n_unsup_batches = len(data_loaders['unsup'])
    
    # How often to use supervised data
    periodic_interval = (n_sup_batches + n_unsup_batches) // n_sup_batches
    
    for epoch in range(n_epochs):
        # Run training for one epoch
        loss_sup, loss_unsup = run_inference_for_epoch(
            data_loaders, 
            losses, 
            periodic_interval
        )
        
        # Normalize losses
        avg_loss_sup = loss_sup[0] / n_sup
        avg_loss_unsup = loss_unsup[0] / n_unsup
        
        # Compute accuracies
        train_acc = get_accuracy(data_loaders['sup'], model.classifier, model.num_classes)
        val_acc = get_accuracy(data_loaders['test'], model.classifier, model.num_classes)
        
        # Store history
        history['train_loss_sup'].append(avg_loss_sup)
        history['train_loss_unsup'].append(avg_loss_unsup)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        if verbose:
            print(f"Epoch {epoch+1}/{n_epochs}")
            print(f"  Loss (sup/unsup): {avg_loss_sup:.2f} / {avg_loss_unsup:.2f}")
            print(f"  Acc (train/val): {train_acc:.3f} / {val_acc:.3f}")
        
        # Early stopping logic
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            patience_counter = 0
            
            # Save best model
            if save_path is not None:
                save_model(model, save_path, epoch, val_acc)
                if verbose:
                    print(f"  → Saved model (acc: {val_acc:.3f})")
        else:
            patience_counter += 1
        
        # Check early stopping
        if patience_counter >= early_stop_patience:
            if verbose:
                print(f"\nEarly stopping at epoch {epoch+1}")
            break
        
        # Perfect accuracy - can stop
        if val_acc >= 0.999:
            if verbose:
                print(f"\nReached perfect accuracy at epoch {epoch+1}")
            break
    
    return history


def run_inference_for_epoch(data_loaders, losses, periodic_interval_batches):
    """
    Run one epoch of semi-supervised training.
    
    Alternates between supervised and unsupervised batches. Most batches are
    unsupervised (where the model has to infer y), but every
    `periodic_interval_batches` we use a supervised batch.
    
    Args:
        data_loaders: Dict with keys "sup" and "unsup", each a DataLoader
        losses: List of SVI objects (typically just one)
        periodic_interval_batches: Use supervised data every N batches
        
    Returns:
        epoch_losses_sup: List of losses on supervised data
        epoch_losses_unsup: List of losses on unsupervised data
    """
    num_losses = len(losses)
    
    # Figure out how many batches we have
    sup_batches = len(data_loaders["sup"])
    unsup_batches = len(data_loaders["unsup"])
    total_batches = sup_batches + unsup_batches
    
    # Track losses separately for supervised and unsupervised
    epoch_losses_sup = [0.0] * num_losses
    epoch_losses_unsup = [0.0] * num_losses
    
    # Set up iterators
    sup_iter = iter(data_loaders["sup"])
    unsup_iter = iter(data_loaders["unsup"])
    
    sup_count = 0
    
    for i in range(total_batches):
        # Decide if this batch should be supervised
        use_supervised = (i % periodic_interval_batches == 1) and (sup_count < sup_batches)
        
        # Grab the batch
        if use_supervised:
            xs, ys = next(sup_iter)
            sup_count += 1
        else:
            xs, ys = next(unsup_iter)
            # For unsupervised, we pass xs but let ys=None in the guide
        
        # Run gradient step for each loss function
        for loss_idx, loss in enumerate(losses):
            if use_supervised:
                new_loss = loss.step(xs, ys)
                epoch_losses_sup[loss_idx] += new_loss
            else:
                new_loss = loss.step(xs)  # ys inferred by guide
                epoch_losses_unsup[loss_idx] += new_loss
    
    return epoch_losses_sup, epoch_losses_unsup


def get_accuracy(data_loader, classifier_fn, num_classes):
    """
    Compute classification accuracy.
    
    Args:
        data_loader: DataLoader yielding (x, y) pairs
        classifier_fn: Function that maps x -> predicted y (one-hot)
        num_classes: Number of classes (to verify full match)
        
    Returns:
        accuracy: Float between 0 and 1
    """
    predictions = []
    actuals = []
    
    # Get predictions for all batches
    for xs, ys in data_loader:
        preds = classifier_fn(xs, eval=True)
        predictions.append(preds)
        actuals.append(ys)
    
    # Count correct predictions
    correct = 0
    total = 0
    
    for pred_batch, actual_batch in zip(predictions, actuals):
        for pred, actual in zip(pred_batch, actual_batch):
            # Check if all elements match (one-hot comparison)
            if torch.sum(pred == actual).item() == num_classes:
                correct += 1
            total += 1
    
    return correct / total if total > 0 else 0.0


def get_mae(data_loader, classifier_fn, doa_classes):
    """
    Compute mean absolute error in degrees for DOA estimation.
    
    Args:
        data_loader: DataLoader yielding (x, y) pairs
        classifier_fn: Function that maps x -> predicted y (one-hot)
        doa_classes: Tensor mapping class indices to DOA angles
        
    Returns:
        mae: Mean absolute error in degrees
        predictions: List of predicted DOAs
        actuals: List of true DOAs
    """
    predictions = []
    actuals = []
    total_error = 0.0
    num_samples = 0
    
    for xs, ys in data_loader:
        # Get predictions
        pred_onehot = classifier_fn(xs, eval=True)
        
        # Convert one-hot to class indices
        pred_idx = pred_onehot.argmax(dim=1)
        true_idx = ys.argmax(dim=1)
        
        # Map indices to DOA angles
        pred_doa = doa_classes[pred_idx]
        true_doa = doa_classes[true_idx]
        
        # Accumulate error
        total_error += torch.sum(torch.abs(pred_doa - true_doa)).item()
        num_samples += len(true_doa)
        
        # Store for later analysis
        predictions.extend(pred_doa.detach().cpu().tolist())
        actuals.extend(true_doa.detach().cpu().tolist())
    
    mae = total_error / num_samples if num_samples > 0 else 0.0
    
    return mae, (predictions, actuals)


def get_mae_offgrid(data_loaders, classifier_fn, class_mapping):
    """
    Compute MAE when test data has DOAs that don't match training grid.
    
    The model outputs one of K trained DOA classes, but ground truth
    might be at arbitrary angles (off-grid). We map the predicted class
    to its corresponding angle and compare to true off-grid angle.
    
    Args:
        data_loaders: Dict with keys "sup" and "test"
        classifier_fn: Function that maps x -> predicted y (one-hot)
        class_mapping: Dict with keys "model" (training DOAs) and
                      "off grid" (test DOAs)
    
    Returns:
        mae: Mean absolute error in degrees
    """
    model_doas = class_mapping["model"]
    offgrid_doas = class_mapping["off grid"]
    
    total_error = 0.0
    num_samples = 0
    
    # Evaluate on both supervised and test sets
    for split in ["sup", "test"]:
        for xs, ys in data_loaders[split]:
            # Get predictions (indices into model DOA classes)
            pred_onehot = classifier_fn(xs, eval=True)
            pred_idx = pred_onehot.argmax(dim=1)
            pred_doa = model_doas[pred_idx]
            
            # Get true DOAs (might be off-grid)
            true_idx = ys.argmax(dim=1)
            true_doa = offgrid_doas[true_idx]
            
            # Accumulate error
            total_error += torch.sum(torch.abs(pred_doa - true_doa)).item()
            num_samples += len(true_doa)
    
    mae = total_error / num_samples if num_samples > 0 else 0.0
    
    return mae


def save_model(model, save_path, epoch=None, accuracy=None):
    """
    Save model state dict and metadata.
    
    Args:
        model: SSVAE instance
        save_path: Path to save file
        epoch: Current epoch (optional)
        accuracy: Validation accuracy (optional)
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'z_dim': model.z_dim,
        'y_size': model.output_size,
        'timestamp': time.strftime('%Y%m%d_%H%M%S')
    }
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    if accuracy is not None:
        checkpoint['accuracy'] = accuracy
    
    torch.save(checkpoint, save_path)


def load_model(model, load_path):
    """
    Load model state from checkpoint.
    
    Args:
        model: SSVAE instance (must match architecture)
        load_path: Path to checkpoint file
        
    Returns:
        checkpoint: Full checkpoint dict with metadata
    """
    checkpoint = torch.load(load_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    return checkpoint


def plot_training_history(history):
    """
    Visualize training progress.
    
    Args:
        history: Dict with training metrics from train_vaessl()
    """
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curves
    epochs = range(1, len(history['train_loss_sup']) + 1)
    ax1.plot(epochs, history['train_loss_sup'], label='Supervised', marker='o')
    ax1.plot(epochs, history['train_loss_unsup'], label='Unsupervised', marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('ELBO Loss')
    ax1.set_title('Training Loss')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Accuracy curves
    ax2.plot(epochs, history['train_acc'], label='Train', marker='o')
    ax2.plot(epochs, history['val_acc'], label='Validation', marker='s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Classification Accuracy')
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.show()