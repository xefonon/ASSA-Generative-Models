"""
PyTorch Lightning integration for SSVAE (semi-supervised VAE)

- SSVAE_Lit: LightningModule wrapping the existing SSVAE (Pyro-based)
- RTFDataModule: LightningDataModule to feed supervised/unsupervised/test loaders

Training uses Pyro's Trace_ELBO.differentiable_loss so that standard
Torch optimizers can be applied within Lightning's loop.
"""
from typing import List, Dict

import torch
import pytorch_lightning as pl
from pyro.infer import Trace_ELBO
from torch import nn
import torch.nn.functional as F


class SSVAE_Lit(pl.LightningModule):
    def __init__(self, ssvae: nn.Module, lr: float = 1e-3, alpha: float = 0.3):
        super().__init__()
        self.save_hyperparameters(ignore=["ssvae"])
        self.ssvae = ssvae
        self.elbo = Trace_ELBO()
        self.lr = lr
        self.alpha = alpha
        # Ensure the SSVAE uses the alpha value as its internal aux loss multiplier
        # This aligns the auxiliary CE loss weight in the Lightning code (self.alpha)
        # with the poutine.scale in SSVAE.model_classify (self.ssvae.aux_loss_multiplier)
        self.ssvae.aux_loss_multiplier = alpha 

    def _prepare_single_loader_batch(self, batch):
        """
        Takes a single batch (e.g., xs, ys) and ensures xs/ys are single tensors, 
        handling un-collated lists of tensors if necessary.
        """
        # 1. Unpack into data (xs) and label (ys)
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            xs = batch[0]
            ys = batch[1]
        else:
            xs, ys = batch, None

        # 2. Handle un-collated batches (e.g., xs is a list of N tensors)
        if isinstance(xs, (list, tuple)) and all(isinstance(x, torch.Tensor) for x in xs):
            xs = torch.stack(xs)
            
        # 3. Handle un-collated labels (ys)
        if isinstance(ys, (list, tuple)) and all(isinstance(y, torch.Tensor) for y in ys):
            ys = torch.stack(ys)
        
        # 4. Handle list of Nones for placeholder labels
        elif isinstance(ys, list) and all(y is None for y in ys):
            ys = None
            
        return xs, ys
        
    def training_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        # 1. Unpack the zipped batch structure: batch = (sup_batch, unsup_batch)
        try:
            sup_batch, unsup_batch = batch
        except Exception:
            raise ValueError("Expected a zipped batch structure: (sup_batch, unsup_batch)")

        # 2. Prepare and clean individual batches
        xs_sup, ys_sup = self._prepare_single_loader_batch(sup_batch)  # Supervised
        xs_unsup, _ = self._prepare_single_loader_batch(unsup_batch)   # Unsupervised

        total_loss = 0.0

        # --- Supervised Loss Calculation ---
        if xs_sup is not None and xs_sup.numel() > 0:
            # 1. Standard SSVAE ELBO loss (supervised)
            loss_sup = self.elbo.differentiable_loss(self.ssvae.model, self.ssvae.guide, xs_sup, ys_sup)
            
            # 2. Auxiliary classification loss
            ce_loss = self.elbo.differentiable_loss(self.ssvae.model_classify, self.ssvae.guide_classify, xs_sup, ys_sup)
            
            total_sup_loss = loss_sup + ce_loss
            
            self.log_dict({
                "train/elbo_sup": loss_sup,
                "train/ce_aux": ce_loss,
                "train/total_sup": total_sup_loss
            }, prog_bar=True, on_step=True, on_epoch=True)
            total_loss += total_sup_loss
        
        # --- Unsupervised Loss Calculation ---
        if xs_unsup is not None and xs_unsup.numel() > 0:
            # Standard SSVAE ELBO loss (unsupervised, label 'y' is set to None)
            loss_unsup = self.elbo.differentiable_loss(self.ssvae.model, self.ssvae.guide, xs_unsup, None)
            
            self.log("train/elbo_unsup", loss_unsup, prog_bar=True, on_step=True, on_epoch=True)
            total_loss += loss_unsup

        return total_loss
    def validation_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        # 1. Unpack the zipped batch structure: batch = (val_sup_batch, val_unsup_batch)
        try:
            sup_batch, unsup_batch = batch
        except Exception:
            raise ValueError("Expected a zipped batch structure for validation: (sup_batch, unsup_batch)")

        # 2. Prepare and clean individual batches
        xs_sup, ys_sup = self._prepare_single_loader_batch(sup_batch)     # Supervised
        xs_unsup, _ = self._prepare_single_loader_batch(unsup_batch)   # Unsupervised
        
        # --- Supervised Validation (Accuracy) ---
        if xs_sup is not None and ys_sup is not None and xs_sup.numel() > 0:
            # Use the deterministic classifier for accuracy evaluation
            preds = self.ssvae.classify(xs_sup)
            true_cls = ys_sup.argmax(dim=1)
            acc = (preds == true_cls).float().mean()
            self.log("val/acc_sup", acc, prog_bar=True, on_step=False, on_epoch=True)

        # --- Unsupervised Validation (ELBO) ---
        if xs_unsup is not None and xs_unsup.numel() > 0:
            # Calculate ELBO on unsupervised data (label 'y' is set to None)
            loss_unsup = self.elbo.differentiable_loss(self.ssvae.model, self.ssvae.guide, xs_unsup, None)
            self.log("val/elbo_unsup", loss_unsup, prog_bar=False, on_step=False, on_epoch=True)            
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.ssvae.parameters(), lr=self.lr)    

class RTFDataModule(pl.LightningDataModule):
    """Wrap prebuilt DataLoaders into a LightningDataModule."""
    def __init__(self, data_loaders: Dict[str, torch.utils.data.DataLoader]):
        super().__init__()
        self._loaders = data_loaders

    def train_dataloader(self) -> List[torch.utils.data.DataLoader]:
        # Order is crucial: 0 is 'sup', 1 is 'unsup'
        return [self._loaders['sup'], self._loaders['unsup']]

    def val_dataloader(self):
        # Order is crucial: 0 is 'val_sup', 1 is 'val_unsup'
        return [self._loaders['val_sup'], self._loaders['val_unsup']]