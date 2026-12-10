from dataclasses import dataclass


@dataclass
class ALiBiConfig:
    num_layers: int = 6  # in the encoder and in the decoder
    d_model: int = 512
    num_heads: int = 8
    dropout: float = 0.1
    dampening_scale: float = 0.25  # multiplies every ALiBi slope; the ratio between heads is unchanged
    max_range: int = 10            # |i - j| is clamped here, so the bias stops growing past it
