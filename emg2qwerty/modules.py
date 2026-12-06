# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import math
import torch
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)

class RNNEncoder(nn.Module):
    """

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        hidden_size (int): The number of features in the hidden state of the RNN.
        num_layers (int): Number of recurrent layers.
    """

    def __init__(
        self,
        num_features: int,
        hidden_size: int,
        num_layers: int = 1,
    ) -> None:
        super().__init__()

        self.rnn = nn.RNN(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        
        # Inputs: (T, N, num_features)
        # Outputs: (T, N, num_features)
        use_cudnn = (
            self.training
            or not inputs.is_cuda
            or inputs.size(0)
            <= torch.cuda.get_device_properties(inputs.device).max_grid_size[1]
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.rnn(inputs)

        return outputs

class LSTMEncoder(nn.Module):
    """

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        hidden_size (int): The number of features in the hidden state of the RNN.
        num_layers (int): Number of recurrent layers.
    """

    def __init__(
        self,
        num_features: int,
        hidden_size: int,
        num_layers: int = 1,
    ) -> None:
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:

        # Inputs: (T, N, num_features)
        # Outputs: (T, N, num_features)
        use_cudnn = (
            self.training
            or not inputs.is_cuda
            or inputs.size(0)
            <= torch.cuda.get_device_properties(inputs.device).max_grid_size[1]
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.lstm(inputs)

        return outputs

class GRUEncoder(nn.Module):
    """

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        hidden_size (int): The number of features in the hidden state of the RNN.
        num_layers (int): Number of recurrent layers.
    """

    def __init__(
        self,
        num_features: int,
        hidden_size: int,
        num_layers: int = 1,
    ) -> None:
        super().__init__()

        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:

        # Inputs: (T, N, num_features)
        # Outputs: (T, N, num_features)
        use_cudnn = (
            self.training
            or not inputs.is_cuda
            or inputs.size(0)
            <= torch.cuda.get_device_properties(inputs.device).max_grid_size[1]
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.gru(inputs)

        return outputs

class CNNRNNEncoder(nn.Module):
    def __init__(
        self,
        num_features: int = 768,
        cnn_channels: int = 384,
        rnn_hidden: int = 384,
        rnn_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # 1. Local temporal feature extractor (preserves T if stride=1, or downsamples if stride=2)
        self.cnn = nn.Sequential(
            nn.Conv1d(num_features, cnn_channels, kernel_size=5, padding=2, stride=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=5, padding=2, stride=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
        )
        # 2. Sequential context encoder
        self.rnn = nn.GRU(
            input_size=cnn_channels,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            dropout=dropout if rnn_layers > 1 else 0.0,
        )
        # 3. Project back to num_features (768) for CTC head
        self.out_proj = nn.Linear(rnn_hidden, num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (T, N, 768) -> (N, 768, T) for Conv1d
        x = inputs.permute(1, 2, 0)
        x = self.cnn(x)

        # (N, cnn_channels, T') -> (T', N, cnn_channels) for GRU
        x = x.permute(2, 0, 1)

        # Inputs: (T, N, num_features)
        # Outputs: (T, N, num_features)
        use_cudnn = (
            self.training
            or not inputs.is_cuda
            or inputs.size(0)
            <= torch.cuda.get_device_properties(inputs.device).max_grid_size[1]
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.rnn(inputs)

        return self.out_proj(outputs)

class TransformerEncoder(nn.Module):
    """

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        hidden_size (int): The number of features in the hidden state of the RNN.
        num_layers (int): Number of recurrent layers.
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 416,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 1664,
        attn_window: int = 200,
    ) -> None:
        super().__init__()

        self.attn_window = attn_window
        self.in_proj = nn.Linear(num_features, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)

        # define the encoder layer
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=False,
            activation="gelu",
            batch_first=False,  # matches (T, N, D)
            norm_first=True,    # Pre-LN stabilizes CTC training
        )

        # pass the layer into the encoder which specifies # of layers
        transformer_encoder = nn.TransformerEncoder(
            encoder_layer=layer,
            num_layers=num_layers,
        )

        # reset layer parameters so that the layers have different initializations
        self._reset_layer_parameters()

        # define output projection
        self.out_proj = nn.Linear(d_model, num_features)

    def _reset_layer_parameters(self) -> None:
        # Re-runs PyTorch's native per-submodule initialization independently per layer
        for layer in self.encoder.layers:
            layer.self_attn._reset_parameters()
            layer.linear1.reset_parameters()
            layer.linear2.reset_parameters()
            layer.norm1.reset_parameters()
            layer.norm2.reset_parameters()

    def _local_mask(self, T: int, device: torch.device) -> torch.Tensor:
        # nn.TransformerEncoder boolean mask: True = masked out, False = attend
        idx = torch.arange(T, device=device)
        return (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() > self.attn_window

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:

        # Input: (T, N, num_features)
        # In Proj: (T, N, d_model)
        # Pos enc: (T, N, d_model)
        # Transformer enc: (T, N, d_model)
        # Out Proj: (T, N, num_features)

        x = self.pos_enc(self.in_proj(inputs))
        mask = self._local_mask(x.size(0), x.device) if self.attn_window else None
        x = self.encoder(x, mask=mask)
        self.out_proj(x)
        return self.out_proj(x)
        
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 100_000) -> None:
        super().__init__()

        # Create column vector of frame indices [0, 1, ..., max_len - 1] with shape (max_len, 1)
        position = torch.arange(max_len).unsqueeze(1)

        # Compute wavelength scaling factors 1 / (10000^(2i / d_model)) in log-space for numerical stability;
        # shape is (d_model // 2,) covering even feature indices [0, 2, 4, ...]
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        # Allocate empty positional encoding table with shape (T=max_len, N=1, D=d_model)
        # so the middle dimension broadcasts cleanly across any batch size N
        pe = torch.zeros(max_len, 1, d_model)

        # Fill even feature dimensions (0, 2, 4, ...) with sin(pos / 10000^(2i/d_model))
        pe[:, 0, 0::2] = torch.sin(position * div_term)

        # Fill odd feature dimensions (1, 3, 5, ...) with cos(pos / 10000^(2i/d_model))
        pe[:, 0, 1::2] = torch.cos(position * div_term)

        # Register `pe` as a non-trainable buffer so it moves to GPU with `.to(device)`
        # Saves in checkpoints, without being updated by the optimizer
        self.register_buffer("pe", pe)

    def forward(self, x:torch.Tensor) -> torch.Tensor:

        # x: (T, N, D)
        # broadcast-add across the batch dimension N
        return x + self.pe[:x.size(0)]

class TransformerEncoder(nn.Module):
    """

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        hidden_size (int): The number of features in the hidden state of the RNN.
        num_layers (int): Number of recurrent layers.
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 416,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 1664,
        attn_window: int = 200,
    ) -> None:
        super().__init__()

        self.attn_window = attn_window
        self.in_proj = nn.Linear(num_features, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)

        # define the encoder layer
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=False,
            activation="gelu",
            batch_first=False,  # matches (T, N, D)
            norm_first=True,    # Pre-LN stabilizes CTC training
        )

        # pass the layer into the encoder which specifies # of layers
        transformer_encoder = nn.TransformerEncoder(
            encoder_layer=layer,
            num_layers=num_layers,
        )

        # reset layer parameters so that the layers have different initializations
        self._reset_layer_parameters()

        # define output projection
        self.out_proj = nn.Linear(d_model, num_features)

    def _reset_layer_parameters(self) -> None:
        # Re-runs PyTorch's native per-submodule initialization independently per layer
        for layer in self.encoder.layers:
            layer.self_attn._reset_parameters()
            layer.linear1.reset_parameters()
            layer.linear2.reset_parameters()
            layer.norm1.reset_parameters()
            layer.norm2.reset_parameters()

    def _local_mask(self, T: int, device: torch.device) -> torch.Tensor:
        # nn.TransformerEncoder boolean mask: True = masked out, False = attend
        idx = torch.arange(T, device=device)
        return (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() > self.attn_window

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:

        # Input: (T, N, num_features)
        # In Proj: (T, N, d_model)
        # Pos enc: (T, N, d_model)
        # Transformer enc: (T, N, d_model)
        # Out Proj: (T, N, num_features)

        x = self.pos_enc(self.in_proj(inputs))
        mask = self._local_mask(x.size(0), x.device) if self.attn_window else None
        x = self.encoder(x, mask=mask)
        self.out_proj(x)
        return self.out_proj(x)