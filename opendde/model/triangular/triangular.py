# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
# Copyright 2021 AlQuraishi Laboratory


from abc import ABC, abstractmethod
from functools import partial, partialmethod
from typing import List, Optional, cast

import torch
import torch.nn as nn

from opendde.model.triangular.layers import Attention, LayerNorm, OpenfoldLinear
from opendde.model.utils import chunk_layer, is_fp16_enabled, permute_final_dims
from opendde.utils.torch_utils import disabled_autocast


def kernel_triangular_mult(
    x: torch.Tensor,
    direction: str,
    mask: torch.Tensor,
    norm_in_weight: torch.Tensor,
    norm_in_bias: torch.Tensor,
    p_in_weight: torch.Tensor,
    g_in_weight: torch.Tensor,
    norm_out_weight: torch.Tensor,
    norm_out_bias: torch.Tensor,
    p_out_weight: torch.Tensor,
    g_out_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    from cuequivariance_torch.primitives.triangle import triangle_multiplicative_update

    """
        This function performs a triangle multiplicative update operation, which is a key component
    in the AlphaFold2 architecture. The operation consists of:

    1. Input normalization and gating
    2. Triangular projection (either outgoing or incoming)
    3. Output normalization and gating

    The function supports both ahead-of-time (AOT) tuning and just-in-time (JIT) tuning.
    Auto-tuning behavior can be controlled through environment variables:

    - Quick testing: Default configuration where tuning configs, if existent, are looked-up.
        If not, then falls back to default kernel parameters. No tuning is performed.
    - On-Demand tuning: Set `CUEQ_TRITON_TUNING= "ONDEMAND"` to auto-tune for new shapes encountered on first run (may take several minutes)
    - AOT tuning: Set `CUEQ_TRITON_TUNING= "AOT"` to perform full ahead-of-time tuning for optimal performance **(may take several hours)**
    - Ignore user cache: Set CUEQ_TRITON_IGNORE_EXISTING_CACHE to ignore both the default settings that come with the package
        and any user-local settings previously saved with AOT/ONDEMAND tuning. May be used to regenerate optimal settings for a particular setup.
    - Cache directory: Set `CUEQ_TRITON_CACHE_DIR` to specify where tuning configurations are stored
    - Note: When using Docker with default or on-demand tuning enabled, commit the container to persist tuning changes

    Notes:
        (1) Context is saved for backward pass. You don't need to save it manually.
        (2) Kernel precision (fp32, bf16, fp16) is based on input dtypes. For tf32, set it from torch global
            scope using torch.backends.cuda.matmul.allow_tf32
        (3) **Limitation**: Currently only supports hidden_dim values that are multiples of 32.
        (4) We have moved away from the default round-towards-zero (RZ) implementation to round-nearest (RN)
            for better tf32 accuracy in cuex.triangle_multiplicative_update. In rare circumstances,
            this may cause minor differences in results observed.
        (5) When using torch compile, use `cueuivariance_ops_torch.init_triton_cache()` to initialize
            triton cache before calling torch compiled triangular multiplicative update.
        (6) Although the example demonstrates the most common case of one batch dimension,
            the API supports variable number of leading batch dimensions.
    """
    return triangle_multiplicative_update(
        x,
        direction=direction,
        mask=mask,
        norm_in_weight=norm_in_weight,
        norm_in_bias=norm_in_bias,
        p_in_weight=p_in_weight,
        g_in_weight=g_in_weight,
        norm_out_weight=norm_out_weight,
        norm_out_bias=norm_out_bias,
        p_out_weight=p_out_weight,
        g_out_weight=g_out_weight,
        eps=eps,
    )


class BaseTriangleMultiplicativeUpdate(nn.Module, ABC):
    """
    Implements Algorithms 11 and 12.

    Args:
        c_z:
            Input channel dimension
        c_hidden:
            Hidden channel dimension
        _outgoing:
            Whether this is an outgoing update
    """

    @abstractmethod
    def __init__(self, c_z: int, c_hidden: int, _outgoing: bool) -> None:
        super(BaseTriangleMultiplicativeUpdate, self).__init__()
        self.c_z = c_z
        self.c_hidden = c_hidden
        self._outgoing = _outgoing

        self.linear_g = OpenfoldLinear(self.c_z, self.c_z, bias=False, init="gating")
        self.linear_z = OpenfoldLinear(
            self.c_hidden, self.c_z, bias=False, init="final"
        )

        self.layer_norm_in = LayerNorm(self.c_z)
        self.layer_norm_out = LayerNorm(self.c_hidden)

        self.sigmoid = nn.Sigmoid()

    def _combine_projections(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self._outgoing:
            a = permute_final_dims(a, (2, 0, 1))
            b = permute_final_dims(b, (2, 1, 0))
        else:
            a = permute_final_dims(a, (2, 1, 0))
            b = permute_final_dims(b, (2, 0, 1))
        p = torch.matmul(a, b)
        return permute_final_dims(p, (1, 2, 0))

    @abstractmethod
    def forward(
        self,
        z: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:
                [*, N_res, N_res, C_z] input tensor
            mask:
                [*, N_res, N_res] input mask
        Returns:
            [*, N_res, N_res, C_z] output tensor
        """
        pass


class TriangleMultiplicativeUpdate(BaseTriangleMultiplicativeUpdate):
    """
    Implements Algorithms 11 and 12.

    Args:
        c_z:
            Input channel dimension
        c_hidden:
            Hidden channel dimension
        _outgoing:
            Whether this is an outgoing update. Defaults to True.
    """

    def __init__(self, c_z: int, c_hidden: int, _outgoing: bool = True) -> None:
        super(TriangleMultiplicativeUpdate, self).__init__(
            c_z=c_z, c_hidden=c_hidden, _outgoing=_outgoing
        )

        self.linear_a_p = OpenfoldLinear(self.c_z, self.c_hidden, bias=False)
        self.linear_a_g = OpenfoldLinear(
            self.c_z, self.c_hidden, bias=False, init="gating"
        )
        self.linear_b_p = OpenfoldLinear(self.c_z, self.c_hidden, bias=False)
        self.linear_b_g = OpenfoldLinear(
            self.c_z, self.c_hidden, bias=False, init="gating"
        )

    def forward(
        self,
        z: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        triangle_multiplicative: str = "torch",
    ) -> torch.Tensor:
        """
        Args:
            z:
                [*, N_res, N_res, C_z] input tensor
            mask:
                [*, N_res, N_res] input mask
        Returns:
            [*, N_res, N_res, C_z] update of z
        """
        if triangle_multiplicative not in {"torch", "cuequivariance"}:
            raise ValueError(
                "triangle_multiplicative must be 'cuequivariance' or 'torch', "
                f"but got {triangle_multiplicative}"
            )

        # cuEquivariance requires the hidden dimension to equal c_z. Unsupported
        # shapes and non-CUDA devices use the PyTorch implementation instead.
        if (
            triangle_multiplicative == "cuequivariance"
            and z.is_cuda
            and self.c_z == self.c_hidden
        ):
            norm_in_weight = cast(torch.Tensor, self.layer_norm_in.weight)
            norm_in_bias = cast(torch.Tensor, self.layer_norm_in.bias)
            norm_out_weight = cast(torch.Tensor, self.layer_norm_out.weight)
            norm_out_bias = cast(torch.Tensor, self.layer_norm_out.bias)
            return kernel_triangular_mult(
                z[None],
                direction="outgoing" if self._outgoing else "incoming",
                mask=z.new_ones(z.shape[:-1])[None] if mask is None else mask,
                norm_in_weight=norm_in_weight,
                norm_in_bias=norm_in_bias,
                p_in_weight=torch.cat(
                    [self.linear_a_p.weight, self.linear_b_p.weight], 0
                ),
                g_in_weight=torch.cat(
                    [self.linear_a_g.weight, self.linear_b_g.weight], 0
                ),
                norm_out_weight=norm_out_weight,
                norm_out_bias=norm_out_bias,
                p_out_weight=self.linear_z.weight,
                g_out_weight=self.linear_g.weight,
                eps=1e-5,  # In BF16, we use the default eps of 1e-5.
            )[0]

        if mask is None:
            mask = z.new_ones(z.shape[:-1])
        mask = mask.unsqueeze(-1)

        z = self.layer_norm_in(z)
        a = mask
        a = a * self.sigmoid(self.linear_a_g(z))
        a = a * self.linear_a_p(z)
        b = mask
        b = b * self.sigmoid(self.linear_b_g(z))
        b = b * self.linear_b_p(z)

        if is_fp16_enabled():
            # Prevents overflow of torch.matmul in combine projections in
            # reduced-precision modes
            a_std = a.std()
            b_std = b.std()
            if a_std != 0.0 and b_std != 0.0:
                a = a / a.std()
                b = b / b.std()
            with disabled_autocast():
                x = self._combine_projections(a.float(), b.float())
        else:
            x = self._combine_projections(a, b)

        del a, b
        x = self.layer_norm_out(x)
        x = self.linear_z(x)
        g = self.sigmoid(self.linear_g(z))
        return x * g


class TriangleMultiplicationOutgoing(TriangleMultiplicativeUpdate):
    """
    Implements Algorithm 11.
    """

    __init__ = partialmethod(TriangleMultiplicativeUpdate.__init__, _outgoing=True)


class TriangleMultiplicationIncoming(TriangleMultiplicativeUpdate):
    """
    Implements Algorithm 12.
    """

    __init__ = partialmethod(TriangleMultiplicativeUpdate.__init__, _outgoing=False)


class TriangleAttention(nn.Module):
    """
    Triangle attention.

    Args:
        c_in:
            Input channel dimension
        c_hidden:
            Overall hidden channel dimension (not per-head)
        no_heads:
            Number of attention heads
        starting:
            Whether this is a starting node attention. Defaults to True.
        inf:
            Value for attention masking. Defaults to 1e9.
    """

    def __init__(
        self,
        c_in: int,
        c_hidden: int,
        no_heads: int,
        starting: bool = True,
        inf: float = 1e9,
    ) -> None:
        super(TriangleAttention, self).__init__()

        self.starting = starting
        self.inf = inf

        self.layer_norm = LayerNorm(c_in)

        self.linear = OpenfoldLinear(c_in, no_heads, bias=False)

        self.mha = Attention(c_in, c_in, c_in, c_hidden, no_heads)

    @torch.jit.ignore
    def _chunk(
        self,
        x: torch.Tensor,
        biases: List[torch.Tensor],
        chunk_size: int,
        triangle_attention: str = "torch",
    ) -> torch.Tensor:
        "triangle! triangle!"
        mha_inputs = {
            "q_x": x,
            "kv_x": x,
            "biases": biases,
        }

        return chunk_layer(
            partial(
                self.mha,
                triangle_attention=triangle_attention,
            ),
            mha_inputs,
            chunk_size=chunk_size,
            no_batch_dims=len(x.shape[:-2]),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        chunk_size: Optional[int] = None,
        triangle_attention: str = "torch",
    ) -> torch.Tensor:
        """
        Args:
            x:
                [*, I, J, C_in] input tensor (e.g. the pair representation)
        Returns:
            [*, I, J, C_in] output tensor
        """
        if mask is None:
            # [*, I, J]
            mask = x.new_ones(
                x.shape[:-1],
            )

        if not self.starting:
            x = x.transpose(-2, -3)
            mask = mask.transpose(-1, -2)

        # [*, I, J, C_in]
        x = self.layer_norm(x)

        # [*, I, 1, 1, J]
        mask_bias = (self.inf * (mask - 1))[..., :, None, None, :]

        # [*, H, I, J]
        triangle_bias = permute_final_dims(self.linear(x), (2, 0, 1))

        # [*, 1, H, I, J]
        triangle_bias = triangle_bias.unsqueeze(-4)

        biases = [mask_bias, triangle_bias]

        if chunk_size is not None:
            x = self._chunk(
                x,
                biases,
                chunk_size,
                triangle_attention=triangle_attention,
            )
        else:
            x = self.mha(
                q_x=x,
                kv_x=x,
                biases=biases,
                triangle_attention=triangle_attention,
            )

        if not self.starting:
            x = x.transpose(-2, -3)

        return x
