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


class SSVAE_Lit(pl.LightningModule):
    def __init__(self, ssvae: torch.nn.Module, lr: float = 1e-3):
        super().__init__()
        self.save_hyperparameters(ignore=["ssvae"])  # log lr but not the model weights
        self.ssvae = ssvae
        self.elbo = Trace_ELBO()
        self.lr = lr

    def training_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        # batch can be (xs, ys) from both sup and unsup loaders
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            xs, ys = batch
        else:
            xs, ys = batch, None
        # For unsupervised loader, ignore labels (ys=None)
        if dataloader_idx != 0:
            ys = None
        loss = self.elbo.differentiable_loss(self.ssvae.model, self.ssvae.guide, xs, ys)
        self.log("train/elbo", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=xs.size(0))
        return loss

    def validation_step(self, batch, batch_idx: int):
        xs, ys = batch
        with torch.no_grad():
            preds = self.ssvae.classify(xs)
            true_cls = ys.argmax(dim=1)
            acc = (preds == true_cls).float().mean()
        self.log("val/acc", acc, prog_bar=True, on_step=False, on_epoch=True, batch_size=xs.size(0))
        return acc

    def configure_optimizers(self):
        # Optimize the underlying SSVAE parameters
        return torch.optim.Adam(self.ssvae.parameters(), lr=self.lr)


class RTFDataModule(pl.LightningDataModule):
    """Wrap prebuilt DataLoaders into a LightningDataModule.

    Expects a dict with keys: 'sup', 'unsup', 'test'.
    """
    def __init__(self, data_loaders: Dict[str, torch.utils.data.DataLoader]):
        super().__init__()
        self._loaders = data_loaders

    def train_dataloader(self) -> List[torch.utils.data.DataLoader]:
        # Return two loaders: supervised first (idx=0), unsupervised second (idx=1)
        return [self._loaders['sup'], self._loaders['unsup']]

    def val_dataloader(self):
        return self._loaders['test']
