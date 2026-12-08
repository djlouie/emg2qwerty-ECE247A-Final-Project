# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import math
import torch
from torch import nn
import torch.nn.functional as F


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
            or inputs.size(0) <= 65535
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.rnn(inputs)

        return outputs

class RNNSkipEncoder(nn.Module):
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

        self.norm1 = nn.LayerNorm(num_features)

        self.rnn = nn.RNN(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
        )

        self.out_proj = nn.Linear(hidden_size, num_features)
        self.norm2 = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:

        x = self.norm1(inputs)
        
        # Inputs: (T, N, num_features)
        # Outputs: (T, N, num_features)
        use_cudnn = (
            self.training
            or not inputs.is_cuda
            or inputs.size(0) <= 65535
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.rnn(x)

        return self.norm2(inputs + self.out_proj(outputs))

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
            or inputs.size(0) <= 65535
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.lstm(inputs)

        return outputs

class LSTMSkipEncoder(nn.Module):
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

        self.norm1 = nn.LayerNorm(num_features)

        self.rnn = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
        )

        self.out_proj = nn.Linear(hidden_size, num_features)

        self.norm2 = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            
        x = self.norm1(inputs)
        
        # Inputs: (T, N, num_features)
        # Outputs: (T, N, num_features)
        use_cudnn = (
            self.training
            or not inputs.is_cuda
            or inputs.size(0) <= 65535
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.rnn(x)

        return self.norm2(inputs + self.out_proj(outputs))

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
            or inputs.size(0) <= 65535
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.gru(inputs)

        return outputs

class GRUSkipEncoder(nn.Module):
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

        self.norm1 = nn.LayerNorm(num_features)

        self.rnn = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
        )

        self.out_proj = nn.Linear(hidden_size, num_features)

        self.norm2 = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                
        x = self.norm1(inputs)
        
        # Inputs: (T, N, num_features)
        # Outputs: (T, N, num_features)
        use_cudnn = (
            self.training
            or not inputs.is_cuda
            or inputs.size(0) <= 65535
        )
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            outputs, _ = self.rnn(x)

        return self.norm2(inputs + self.out_proj(outputs))

class CNNRNNEncoder(nn.Module):
    def __init__(
        self,
        num_features: int = 768,
        cnn_channels: int = 384,
        rnn_hidden: int = 448,
        rnn_layers: int = 2,
    ) -> None:
        super().__init__()
        # 1. Local temporal feature extractor (preserves T if stride=1, or downsamples if stride=2)
        self.cnn = nn.Sequential(
            nn.Conv1d(num_features, cnn_channels, kernel_size=5, padding=2, stride=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=5, padding=2, stride=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
        )
        # 2. Sequential context encoder
        self.rnn = nn.GRU(
            input_size=cnn_channels,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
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
        MAX_CUDNN_SEQ_LEN = 65535

        if x.is_cuda and x.size(0) > MAX_CUDNN_SEQ_LEN:
            with torch.backends.cudnn.flags(enabled=False):
                outputs, _ = self.rnn(x)
        else:
            outputs, _ = self.rnn(x)

        return self.out_proj(outputs)

class CNNBiGRUEncoder(nn.Module):
    def __init__(
        self,
        num_features: int = 768,
        cnn_channels: int = 384,
        rnn_hidden: int = 248,
        rnn_layers: int = 2,
        kernel_size1: int = 5,
        kernel_size2: int = 5,
        padding1: int = 2,
        padding2: int = 2,
    ) -> None:
        super().__init__()
        # 1. Local temporal feature extractor (GroupNorm avoids test-session BN drift)
        self.cnn = nn.Sequential(
            nn.Conv1d(num_features, cnn_channels, kernel_size=kernel_size1, padding=padding1, stride=1),
            nn.GroupNorm(num_groups=32, num_channels=cnn_channels),
            nn.GELU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=kernel_size2, padding=padding2, stride=1),
            nn.GroupNorm(num_groups=32, num_channels=cnn_channels),
            nn.GELU(),
        )
        # 2. Bidirectional sequential context encoder
        self.rnn = nn.GRU(
            input_size=cnn_channels,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(rnn_hidden * 2)
        # 3. Project back to num_features (768) for CTC head
        self.out_proj = nn.Linear(rnn_hidden * 2, num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (T, N, 768) -> (N, 768, T) for Conv1d
        x = inputs.permute(1, 2, 0)
        x = self.cnn(x)

        # (N, cnn_channels, T') -> (T', N, cnn_channels) for GRU
        x = x.permute(2, 0, 1)

        MAX_CUDNN_SEQ_LEN = 65535
        if x.is_cuda and x.size(0) > MAX_CUDNN_SEQ_LEN:
            with torch.backends.cudnn.flags(enabled=False):
                outputs, _ = self.rnn(x)
        else:
            outputs, _ = self.rnn(x)

        outputs = self.norm(outputs)
        return self.out_proj(outputs)

class CNNRNNSkipEncoder(nn.Module):
    def __init__(
        self,
        num_features: int = 768,
        cnn_channels: int = 384,
        rnn_hidden: int = 448,
        rnn_layers: int = 2,
    ) -> None:
        super().__init__()
        # 1. Local temporal feature extractor (preserves T if stride=1, or downsamples if stride=2)
        self.cnn = nn.Sequential(
            nn.Conv1d(num_features, cnn_channels, kernel_size=5, padding=2, stride=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=5, padding=2, stride=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
        )
        self.cnn_project = nn.Linear(cnn_channels, num_features)
        self.norm1 = nn.LayerNorm(num_features)
        
        # 2. Sequential context encoder
        self.rnn = nn.GRU(
            input_size=num_features,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
        )
        # 3. Project back to num_features (768) for CTC head
        self.out_proj = nn.Linear(rnn_hidden, num_features)

        self.norm2 = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (T, N, 768) -> (N, 768, T) for Conv1d
        x = inputs.permute(1, 2, 0)
        x = self.cnn(x)  # (N, cnn_channels, T')

        # (N, cnn_channels, T') -> (T', N, cnn_channels) -> (T', N, num_features)
        x = self.cnn_project(x.permute(2, 0, 1))
        x = self.norm1(x + inputs)

        # x is already (T', N, num_features) for GRU
        MAX_CUDNN_SEQ_LEN = 65535

        if x.is_cuda and x.size(0) > MAX_CUDNN_SEQ_LEN:
            with torch.backends.cudnn.flags(enabled=False):
                outputs, _ = self.rnn(x)
        else:
            outputs, _ = self.rnn(x)

        outputs = self.out_proj(outputs)
        outputs = self.norm2(outputs + x)
        return outputs

class CNNLSTMSkipEncoder(nn.Module):
    def __init__(
        self,
        num_features: int = 768,
        cnn_channels: int = 384,
        rnn_hidden: int = 448,
        rnn_layers: int = 2,
    ) -> None:
        super().__init__()
        # 1. Local temporal feature extractor (preserves T if stride=1, or downsamples if stride=2)
        self.cnn = nn.Sequential(
            nn.Conv1d(num_features, cnn_channels, kernel_size=5, padding=2, stride=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=5, padding=2, stride=1),
            nn.BatchNorm1d(cnn_channels),
            nn.GELU(),
        )
        self.cnn_project = nn.Linear(cnn_channels, num_features)
        self.norm1 = nn.LayerNorm(num_features)

        # 2. Sequential context encoder
        self.rnn = nn.LSTM(
            input_size=num_features,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
        )
        # 3. Project back to num_features (768) for CTC head
        self.out_proj = nn.Linear(rnn_hidden, num_features)
        self.norm2 = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (T, N, 768) -> (N, 768, T) for Conv1d
        x = inputs.permute(1, 2, 0)
        x = self.cnn(x)  # (N, cnn_channels, T')

        # (N, cnn_channels, T') -> (T', N, cnn_channels) -> (T', N, num_features)
        x = self.cnn_project(x.permute(2, 0, 1))
        x = self.norm1(x + inputs)

        # x is already (T', N, num_features) for GRU
        MAX_CUDNN_SEQ_LEN = 65535

        if x.is_cuda and x.size(0) > MAX_CUDNN_SEQ_LEN:
            with torch.backends.cudnn.flags(enabled=False):
                outputs, _ = self.rnn(x)
        else:
            outputs, _ = self.rnn(x)

        outputs = self.out_proj(outputs)
        outputs = self.norm2(outputs + x)
        return outputs

class CNNBiGRUSkipEncoder(nn.Module):
    def __init__(
        self,
        num_features: int = 768,
        cnn_channels: int = 384,
        rnn_hidden: int = 212,
        rnn_layers: int = 2,
        kernel_size1: int = 5,
        kernel_size2: int = 5,
        padding1: int = 2,
        padding2: int = 2,
    ) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(num_features, cnn_channels, kernel_size=kernel_size1, padding=padding1, stride=1),
            nn.GroupNorm(num_groups=32, num_channels=cnn_channels),
            nn.GELU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=kernel_size2, padding=padding2, stride=1),
            nn.GroupNorm(num_groups=32, num_channels=cnn_channels),
            nn.GELU(),
        )
        self.cnn_project = nn.Linear(cnn_channels, num_features)
        self.norm1 = nn.LayerNorm(num_features)

        self.rnn = nn.GRU(
            input_size=num_features,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
        )
        self.out_proj = nn.Linear(2 * rnn_hidden, num_features)
        self.norm2 = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs.permute(1, 2, 0)
        x = self.cnn(x)
        x = self.cnn_project(x.permute(2, 0, 1))
        x = self.norm1(x + inputs)

        MAX_CUDNN_SEQ_LEN = 65535
        if x.is_cuda and x.size(0) > MAX_CUDNN_SEQ_LEN:
            with torch.backends.cudnn.flags(enabled=False):
                outputs, _ = self.rnn(x)
        else:
            outputs, _ = self.rnn(x)

        outputs = self.out_proj(outputs)
        outputs = self.norm2(outputs + x)
        return outputs
    
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 100_000) -> None:
        super().__init__()
        self.d_model = d_model

        # Build the initial positional encoding table of length `max_len`
        pe = self._build_pe(max_len)

        # Register `pe` as a non-trainable buffer so it moves to GPU with `.to(device)`
        # Saves in checkpoints, without being updated by the optimizer
        self.register_buffer("pe", pe)

    def _build_pe(
        self,
        length: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        # Create column vector of frame indices [0, 1, ..., length - 1] with shape (length, 1)
        position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)

        # Compute wavelength scaling factors 1 / (10000^(2i / d_model)) in log-space for numerical stability;
        # shape is (d_model // 2,) covering even feature indices [0, 2, 4, ...]
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / self.d_model)
        )

        # Allocate empty positional encoding table with shape (T=length, N=1, D=d_model)
        # so the middle dimension broadcasts cleanly across any batch size N
        pe = torch.zeros(length, 1, self.d_model, device=device, dtype=torch.float32)

        # Fill even feature dimensions (0, 2, 4, ...) with sin(pos / 10000^(2i/d_model))
        pe[:, 0, 0::2] = torch.sin(position * div_term)

        # Fill odd feature dimensions (1, 3, 5, ...) with cos(pos / 10000^(2i/d_model))
        pe[:, 0, 1::2] = torch.cos(position * div_term)

        return pe.to(dtype=dtype) if dtype is not None else pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, N, D)
        # Dynamically extend `self.pe` if an unwindowed test session exceeds `max_len`
        if x.size(0) > self.pe.size(0):
            self.pe = self._build_pe(x.size(0), device=x.device, dtype=x.dtype)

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
            activation="gelu",
            batch_first=False,  # matches (T, N, D)
            norm_first=True,    # Pre-LN stabilizes CTC training
        )

        # pass the layer into the encoder which specifies # of layers
        self.encoder = nn.TransformerEncoder(
            encoder_layer=layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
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
        # inputs: (T, N, num_features)
        x = self.in_proj(inputs)  # DO NOT call self.pos_enc here!
        T = x.size(0)

        chunk_size = 626
        if not self.attn_window or T <= chunk_size:
            x = self.pos_enc(x)
            mask = self._local_mask(T, x.device) if self.attn_window else None
            return self.out_proj(self.encoder(x, mask=mask))

        overlap = self.attn_window  # 200
        step = chunk_size - 2 * overlap  # 226
        outputs = []
        for start in range(0, T, step):
            win_start = max(0, start - overlap)
            win_end = min(T, start + step + overlap)

            # Reset positional encoding to [0, chunk_len) on EVERY chunk!
            chunk = self.pos_enc(x[win_start:win_end])
            mask = self._local_mask(chunk.size(0), x.device)
            encoded = self.encoder(chunk, mask=mask)

            core_start = start - win_start
            core_end = min(T, start + step) - win_start
            outputs.append(encoded[core_start:core_end])

            if start + step >= T:
                break

        return self.out_proj(torch.cat(outputs, dim=0))

class RotaryPositionalEmbedding(nn.Module):
    """Precomputes and caches cos/sin tables for RoPE."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)

    def _update_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        if seq_len <= self._seq_len_cached and self.cos_cached.device == device:
            return
        self._seq_len_cached = seq_len
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)  # (T, head_dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (T, head_dim)
        # Shape: (1, 1, T, head_dim) for broadcasting over (N, nhead, T, head_dim)
        self.cos_cached = emb.cos()[None, None, :, :].to(dtype=dtype)
        self.sin_cached = emb.sin()[None, None, :, :].to(dtype=dtype)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q, k: (N, nhead, T, head_dim)
        seq_len = q.size(2)
        self._update_cache(seq_len, q.device, q.dtype)
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]
        q_rot = (q * cos) + (self._rotate_half(q) * sin)
        k_rot = (k * cos) + (self._rotate_half(k) * sin)
        return q_rot, k_rot


class TransformerRoPEEncoderLayer(nn.Module):
    """Pre-LN Transformer Encoder layer with RoPE and F.scaled_dot_product_attention."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 1664,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(self.head_dim)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.ffn_drop = nn.Dropout(dropout)

    def _self_attention(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None
    ) -> torch.Tensor:
        # x: (T, N, D)
        T, N, D = x.shape

        # (T, N, 3*D) -> (T, N, 3, nhead, head_dim) -> (3, N, nhead, T, head_dim)
        qkv = self.qkv_proj(x).view(T, N, 3, self.nhead, self.head_dim)
        q, k, v = qkv.permute(2, 1, 3, 0, 4).unbind(0)

        # Apply RoPE to Q and K only (never V)
        q, k = self.rope(q, k)

        # Note: F.scaled_dot_product_attention boolean mask uses True = ATTEND, False = MASK OUT
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )  # (N, nhead, T, head_dim)

        # Reshape back to (T, N, D)
        attn_out = attn_out.permute(2, 0, 1, 3).contiguous().view(T, N, D)
        return self.attn_drop(self.out_proj(attn_out))

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn_drop(self.linear2(F.gelu(self.linear1(x))))

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Pre-LN residual blocks
        x = x + self._self_attention(self.norm1(x), attn_mask=attn_mask)
        x = x + self._ffn(self.norm2(x))
        return x


class TransformerRoPEEncoder(nn.Module):
    """Transformer encoder with Rotary Position Embeddings (RoPE) and local attention."""

    def __init__(
        self,
        num_features: int,
        d_model: int = 416,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 1664,
        attn_window: int = 200,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.attn_window = attn_window
        self.in_proj = nn.Linear(num_features, d_model)
        self.layers = nn.ModuleList(
            [
                TransformerRoPEEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, num_features)

    def _local_mask(self, T: int, device: torch.device) -> torch.Tensor:
        # F.scaled_dot_product_attention boolean mask: True = ATTEND, False = MASK OUT
        idx = torch.arange(T, device=device)
        return (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= self.attn_window

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (T, N, num_features)
        x = self.in_proj(inputs)
        T = x.size(0)

        # check if the input is less than chunk size, if so, process the entire input at once
        chunk_size = 626
        if T <= chunk_size:
            mask = self._local_mask(T, x.device) if self.attn_window else None
            for layer in self.layers:
                x = layer(x, attn_mask=mask)
            return self.out_proj(self.final_norm(x))

        # if input is larger than chunk size, process in chunks with overlap 
        overlap = self.attn_window  # 200
        step = chunk_size - 2 * overlap  # 226
        mask = self._local_mask(chunk_size, x.device)
        outputs = []

        for start in range(0, T, step):
            win_start = max(0, start - overlap)
            win_end = min(T, start + step + overlap)
            chunk = x[win_start:win_end]

            chunk_mask = (
                mask
                if chunk.size(0) == chunk_size
                else self._local_mask(chunk.size(0), x.device)
            )
            for layer in self.layers:
                chunk = layer(chunk, attn_mask=chunk_mask)

            core_start = start - win_start
            core_end = min(T, start + step) - win_start
            outputs.append(chunk[core_start:core_end])

            if start + step >= T:
                break

        return self.out_proj(self.final_norm(torch.cat(outputs, dim=0)))

class ConformerConvModule(nn.Module):
    """Conformer depthwise-separable temporal convolution module using GroupNorm
    (instead of BatchNorm1d) to prevent cross-session drift on long test sequences.
    Expects and returns (T, N, d_model).
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 15,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd for symmetric padding"
        self.norm = nn.LayerNorm(d_model)
        self.pw_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        # GroupNorm avoids BatchNorm running-stat drift on 140k-frame test sessions
        self.group_norm = nn.GroupNorm(num_groups=32, num_channels=d_model)
        self.act = nn.SiLU()
        self.pw_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, N, D) -> (N, D, T) for Conv1d
        h = self.norm(x).permute(1, 2, 0)
        h = F.glu(self.pw_conv1(h), dim=1)  # (N, D, T)
        h = self.dw_conv(h)
        h = self.act(self.group_norm(h))
        h = self.dropout(self.pw_conv2(h))
        return h.permute(2, 0, 1)  # (T, N, D)


class ConformerRoPEEncoderLayer(nn.Module):
    """Macaron Conformer block reusing RotaryPositionalEmbedding:
    0.5 * FFN -> RoPE Self-Attention -> Depthwise Conv (GroupNorm) -> 0.5 * FFN -> LayerNorm
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 768,
        conv_kernel_size: int = 15,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        # 1. First half-step Macaron FFN
        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

        # 2. Pre-LN Multi-Head Self-Attention with your RotaryPositionalEmbedding
        self.attn_norm = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding(self.head_dim)
        self.attn_drop = nn.Dropout(dropout)

        # 3. Gated Depthwise Convolution Module (GroupNorm)
        self.conv_module = ConformerConvModule(
            d_model=d_model,
            kernel_size=conv_kernel_size,
            dropout=dropout,
        )

        # 4. Second half-step Macaron FFN + final block LayerNorm
        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def _self_attention(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None
    ) -> torch.Tensor:
        # x: (T, N, D)
        T, N, D = x.shape

        # (T, N, 3*D) -> (T, N, 3, nhead, head_dim) -> (3, N, nhead, T, head_dim)
        qkv = self.qkv_proj(x).view(T, N, 3, self.nhead, self.head_dim)
        q, k, v = qkv.permute(2, 1, 3, 0, 4).unbind(0)

        # Apply cached RoPE to Q and K
        q, k = self.rope(q, k)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )  # (N, nhead, T, head_dim)

        attn_out = attn_out.permute(2, 0, 1, 3).contiguous().view(T, N, D)
        return self.attn_drop(self.out_proj(attn_out))

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        x = x + self._self_attention(self.attn_norm(x), attn_mask=attn_mask)
        x = x + self.conv_module(x)
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)


class ConformerRoPEEncoder(nn.Module):
    """Conformer encoder combining a wide Conv1d+GroupNorm motor-unit front-end,
    Rotary Position Embeddings (RoPE), GroupNorm depthwise convolutions, and
    overlapped local attention chunking (~5.29M total EMGCTCModule parameters).
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 768,
        conv_kernel_size: int = 15,
        stem_kernel_size: int = 9,
        attn_window: int = 200,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.attn_window = attn_window

        # Wide temporal Conv1d + GroupNorm front-end (from cnnbigru_lrf insight)
        # Denoises raw 10 ms spectrogram frames before attention/conv blocks
        self.conv_stem = nn.Sequential(
            nn.Conv1d(
                num_features,
                d_model,
                kernel_size=stem_kernel_size,
                padding=stem_kernel_size // 2,
            ),
            nn.GroupNorm(num_groups=32, num_channels=d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.layers = nn.ModuleList(
            [
                ConformerRoPEEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    conv_kernel_size=conv_kernel_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, num_features)

    def _local_mask(self, T: int, device: torch.device) -> torch.Tensor:
        # F.scaled_dot_product_attention boolean mask: True = ATTEND, False = MASK OUT
        idx = torch.arange(T, device=device)
        return (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() <= self.attn_window

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # inputs: (T, N, num_features) -> (N, num_features, T) for Conv1d stem
        x = self.conv_stem(inputs.permute(1, 2, 0)).permute(2, 0, 1)  # (T, N, d_model)
        T = x.size(0)

        # If input fits in chunk_size, process entire sequence at once
        chunk_size = 626
        if T <= chunk_size:
            mask = self._local_mask(T, x.device) if self.attn_window else None
            for layer in self.layers:
                x = layer(x, attn_mask=mask)
            return self.out_proj(self.final_norm(x))

        # Otherwise process in overlapped chunks so attention + conv boundaries stay exact
        overlap = self.attn_window  # 200
        step = chunk_size - 2 * overlap  # 226
        mask = self._local_mask(chunk_size, x.device)
        outputs = []

        for start in range(0, T, step):
            win_start = max(0, start - overlap)
            win_end = min(T, start + step + overlap)
            chunk = x[win_start:win_end]

            chunk_mask = (
                mask
                if chunk.size(0) == chunk_size
                else self._local_mask(chunk.size(0), x.device)
            )
            for layer in self.layers:
                chunk = layer(chunk, attn_mask=chunk_mask)

            core_start = start - win_start
            core_end = min(T, start + step) - win_start
            outputs.append(chunk[core_start:core_end])

            if start + step >= T:
                break

        return self.out_proj(self.final_norm(torch.cat(outputs, dim=0)))