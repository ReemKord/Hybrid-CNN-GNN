# early_stopping.py

import numpy as np
import torch


class EarlyStopping:
    """
    Simple early stopping utility to stop training when the validation loss
    does not improve after a given patience.

    Parameters
    ----------
    patience : int
        Number of epochs with no improvement after which training will be stopped.
    delta : float
        Minimum change in the monitored quantity to qualify as an improvement.
    verbose : bool
        If True, prints a message for each validation loss improvement.
    """

    def __init__(self, patience=10, delta=0.0, verbose=False):
        self.patience = patience
        self.delta = delta
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf

    def __call__(self, val_loss: float, model: torch.nn.Module, file_path: str):
        """
        Check validation loss and decide whether to save the model or increase the counter.

        Parameters
        ----------
        val_loss : float
            Current validation loss.
        model : torch.nn.Module
            Model to be saved when performance improves.
        file_path : str
            Path to save the best model (e.g., 'best_model.pth').
        """
        score = -val_loss

        # أول مرة
        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(val_loss, model, file_path)
            return

        # مفيش تحسن كفاية
        if score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            # فيه تحسن واضح
            self.best_score = score
            self._save_checkpoint(val_loss, model, file_path)
            self.counter = 0

    def _save_checkpoint(self, val_loss: float, model: torch.nn.Module, file_path: str):
        """Save model when validation loss decreases."""
        if self.verbose:
            print(
                f"Validation loss decreased ({self.val_loss_min:.6f} --> "
                f"{val_loss:.6f}). Saving model to {file_path}"
            )
        torch.save(model.state_dict(), file_path)
        self.val_loss_min = val_loss
