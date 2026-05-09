import torch
from torch.utils.data import TensorDataset, DataLoader
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger
import pytorch_lightning as pl
import torch.nn as nn
import torch
import math
import torch.optim.lr_scheduler as lr_scheduler
import torch.nn.functional as F
from torchmetrics.classification import BinaryAccuracy
import wandb
from pytorch_lightning import seed_everything


class TransformerModel(pl.LightningModule):
    def __init__(self, vocab_size, d_model, nhead, num_layers, dim_feedforward, classfier_dim, dropout, lr):
        super(TransformerModel, self).__init__()
        self.save_hyperparameters()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=2)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.fc1 = nn.Linear(d_model, classfier_dim)
        self.fc2 = nn.Linear(classfier_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.lr = lr
        self.padding_idx = 2

        self.train_accuracy = BinaryAccuracy()
        self.val_accuracy = BinaryAccuracy()

    def forward(self, src):

        pad_mask = (src == self.padding_idx)
        scaling_factor = torch.sqrt(torch.tensor(self.hparams.d_model, device=src.device))

        src = self.embedding(src) * scaling_factor
        src = self.pos_encoder(src)

        output = self.transformer_encoder(src, src_key_padding_mask=pad_mask)
        output = output.mean(dim=1)
        output = F.relu(self.fc1(output))
        output = self.dropout(output)
        output = torch.sigmoid(self.fc2(output))
        return output

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x).squeeze(1)
        #print(y_hat)
        loss = F.binary_cross_entropy(y_hat, y.float())
        self.log('train_loss_step', loss, on_epoch=True, on_step=True)
        self.log('train_loss_epoch', loss, on_epoch=True, on_step=False)
        self.log('train_accuracy', self.train_accuracy(y_hat, y.int()), on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x).squeeze(1)
        val_loss = F.binary_cross_entropy(y_hat, y.float())
        self.log('val_loss', val_loss)
        self.log('val_accuracy', self.val_accuracy(y_hat, y.int()), on_epoch=True, on_step=False)
        return val_loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        scheduler = lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.lr,
            steps_per_epoch=self.trainer.estimated_stepping_batches // self.trainer.max_epochs,
            epochs=self.trainer.max_epochs,
            anneal_strategy='cos',
            base_momentum=0.85,
            max_momentum=0.95,
            div_factor=100.0,
            final_div_factor=100.0,
            verbose=False
        )
        return [optimizer], [{'scheduler': scheduler, 'interval': 'step'}]