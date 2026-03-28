from torch import nn, Tensor
from dataclasses import dataclass
from .utils import conv_nd, ConvConfig
from ..act import ActType, Act
from ..wrapper import adaptive_avg_pool_nd, avg_pool_nd


@dataclass
class SEConfig:
    """
    _summary_

    Args:
        dims (int): Number of spatial dimensions of input tensor (1D/2D/3D etc.)
        channels (int): Number of input feature map channels
        hidden_size (int, optional): Number of channels in attention mechanism's hidden layer.
            If None, uses ECA (Efficient Channel Attention) mechanism
        pool_size (int, optional): Pooling kernel size. If None, uses adaptive average pooling
        padding (int, optional): Pooling padding
        act_type (ActType, optional): Activation function type
    """
    dims: int
    channels: int
    hidden_size: int
    pool_size: int = None
    padding: int = 0
    act_type: ActType = ActType.RELU


class SEBlock(nn.Module):
    """
    Squeeze and Exciation Block
    """
    def __init__(self, config: SEConfig):
        super().__init__()

        # Build pooling layer
        if config.pool_size is None:
            # Use adaptive average pooling to compress spatial dimensions to 1x1 (in 2D case)
            self.pool = adaptive_avg_pool_nd(self.dims, 1)
        else:
            # Use fixed-size average pooling
            self.pool = avg_pool_nd(
                config.dims,
                kernel_size=config.pool_size,    # Pooling kernel size
                stride=config.pool_size,         # Stride equals kernel size for non-overlapping
                padding=config.padding           # Padding
            )

        # Standard SE mechanism: Use two 1x1 convolutions to build channel attention
        self.attn = nn.Sequential(
            # First 1x1 conv: Dimensionality reduction, compress channels to hidden_size
            conv_nd(ConvConfig(
                config.dims,
                config.channels,      # Input channels
                config.hidden_size,   # Output channels (reduced)
                kernel_size=1,      # 1x1 convolution
            )),
            Act(config.act_type),     # Activation function (usually ReLU)

            # Second 1x1 conv: Dimensionality expansion, restore to original channels
            conv_nd(ConvConfig(
                config.dims,
                config.hidden_size,   # Input channels
                config.channels,      # Output channels (restored)
                kernel_size=1,      # 1x1 convolution
                bias=False         # No bias
            )),
            Act(ActType.SIGMOID),      # Sigmoid activation for 0-1 attention weights
        )

        self.config = config

    def forward(self, x: Tensor):
        """
        Forward propagation

        Args:
            x (Tensor): Input feature map with shape [batch_size, channels, spatial_dims...]

        Returns:
            Tensor: Feature map after SE attention modulation, same shape as input
        """
        # Step 1: Squeeze - Spatial dimension compression
        # Obtain channel-wise global information through pooling operation
        x_pool = self.pool(x)  # [B, C, spatial] -> [B, C, 1] or [B, C, pool_size]

        # Step 2: Excitation - Learn channel attention weights
        # Generate importance weights for each channel through attention network
        gate = self.attn(x_pool)  # [B, C, compressed] -> [B, C, compressed]

        # If fixed-size pooling was used, upsample attention weights to original spatial size
        if self.config.pool_size is not None:
            # Interpolate gate from compressed size back to original spatial size
            gate = nn.functional.interpolate(gate, x.shape[2:])  # [B, C, compressed] -> [B, C, H, W, ...]

        # Step 3: Feature recalibration
        # Apply learned attention weights to original feature map
        return gate * x  # Element-wise multiplication per channel to modulate feature map
# EOF