import torch
import pytorch_lightning as pl
import torch.nn as nn
import torch
import math
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        # Create a matrix of shape (max_len, d_model) with positional encodings
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)  # Apply sin to even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # Apply cos to odd indices

        # Register as a buffer so it's not updated by backpropagation
        self.register_buffer('pe', pe)

    def forward(self, x):
        #print(f'Device before: {self.pe.device}')
        x = x.to(self.pe.device)
        #print(f'Device after: {self.pe.device}')
        x = x + self.pe[:x.size(1), :]
        return x
