from itertools import accumulate

import torch
from torch import Tensor, nn

from deepaudio.module import ActType, Act, NormType, Norm
from deepaudio.module.dynamic_conv import DynamicConv1d, DynamicConvTranspose1d
from deepaudio.module.dirichlet_tempering import ADT
from deepaudio.module.skip_connection import SkipConnection1d, SkipMode

from .router import Router


def _concat_non_none(tensor_list: list[Tensor | None]) -> Tensor:
    valid_tensors = [tensor for tensor in tensor_list if tensor is not None]
    return torch.cat(valid_tensors, dim=-1)


class SpectralDownsampler(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        sections: tuple[int, ...],
        strides: tuple[int, ...],
        num_experts_per_section: tuple[int, ...] | int = 4,
        *,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.RELU,
        boundary_aware: bool = True,
        positional_embedding: bool = True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.section_sizes = tuple(sections)
        self.section_boundaries = tuple(accumulate(self.section_sizes))
        self.strides = tuple(strides)
        self.boundary_padding_per_section = tuple(
            stride // 2 if stride > 1 else 0
            for stride in self.strides
        )

        if isinstance(num_experts_per_section, int):
            num_experts_per_section = tuple(
                [num_experts_per_section] * len(self.strides)
            )
        else:
            num_experts_per_section = tuple(num_experts_per_section)

        self.num_experts_per_section = num_experts_per_section
        self.boundary_aware = boundary_aware
        self._validate()

        self.router = Router(
            channels=in_channels,
            num_experts=sum(self.num_experts_per_section),
            norm_type=norm_type,
            act_type=act_type,
            positional_embedding=positional_embedding,
        )

        self.norm_and_acts: list[nn.Sequential] = nn.ModuleList()
        self.dynamic_convs: list[DynamicConv1d] = nn.ModuleList()
        self.adts: list[ADT] = nn.ModuleList()

        for section_index in range(self.num_sections):
            stride = self.strides[section_index]
            if stride > 1:
                kernel_size = stride * 2
            else:
                kernel_size = 3

            self.norm_and_acts.append(
                nn.Sequential(
                    Norm(norm_type, in_channels),
                    Act(act_type, in_channels),
                )
            )

            self.dynamic_convs.append(
                DynamicConv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    num_experts=self.num_experts_per_section[section_index],
                    padding=0 if stride > 1 else None,
                    stride=stride,
                    router=None,
                )
            )

            self.adts.append(
                ADT.from_kwargs(
                    num_experts=self.num_experts_per_section[section_index],
                )
            )

    def _left_context(
        self,
        x: Tensor,
        section_index: int,
        boundary_index: int,
    ) -> Tensor | None:
        batch_size, channels, _ = x.shape
        stride = self.strides[section_index]
        if stride <= 1:
            return None

        padding = stride // 2
        if self.boundary_aware and boundary_index - padding >= 0:
            return x[..., boundary_index - padding:boundary_index]
        return torch.zeros(batch_size, channels, padding, device=x.device, dtype=x.dtype)

    def _right_context(
        self,
        x: Tensor,
        section_index: int,
        boundary_index: int,
    ) -> Tensor | None:
        batch_size, channels, _ = x.shape
        stride = self.strides[section_index]
        if stride <= 1:
            return None

        padding = stride // 2
        if self.boundary_aware and boundary_index + padding < x.shape[-1]:
            return x[..., boundary_index:boundary_index + padding]
        return torch.zeros(batch_size, channels, padding, device=x.device, dtype=x.dtype)

    @property
    def num_sections(self) -> int:
        return len(self.strides)

    def slice_sections(self, x: Tensor) -> list[Tensor]:
        sections: list[Tensor] = []
        for section_index in range(self.num_sections):
            left_boundary = (
                self.section_boundaries[section_index - 1]
                if section_index > 0
                else 0
            )
            right_boundary = self.section_boundaries[section_index]
            left_context = self._left_context(x, section_index, left_boundary)
            right_context = self._right_context(x, section_index, right_boundary)
            section = _concat_non_none(
                [left_context, x[..., left_boundary:right_boundary], right_context]
            )
            sections.append(section)
        return sections

    def _validate(self) -> None:
        if len(self.section_sizes) == 0:
            raise ValueError("`sections` must not be empty.")
        if len(self.section_sizes) != len(self.strides):
            raise ValueError(
                "`sections` and `strides` must have same length: "
                f"len(sections)={len(self.section_sizes)}, len(strides)={len(self.strides)}."
            )
        if len(self.num_experts_per_section) != len(self.section_sizes):
            raise ValueError(
                "`num_experts_per_section` length mismatch: "
                f"len(num_experts_per_section)={len(self.num_experts_per_section)}, "
                f"len(sections)={len(self.section_sizes)}."
            )

        for section_size, stride in zip(self.section_sizes, self.strides):
            if section_size <= 0:
                raise ValueError(f"Each section size must be positive, got {section_size}.")
            if stride <= 0:
                raise ValueError(f"Each stride must be positive, got {stride}.")
            if stride > 1 and section_size % stride != 0:
                raise ValueError(
                    "Section size must be divisible by stride when stride > 1: "
                    f"section_size={section_size}, stride={stride}."
                )

    def forward(self, x: Tensor) -> list[Tensor]:
        expert_logits = self.router(x)
        section_tensors = self.slice_sections(x)
        outputs: list[Tensor] = []

        start_expert = 0
        for section_index, section_tensor in enumerate(section_tensors):
            num_experts = self.num_experts_per_section[section_index]
            end_expert = start_expert + num_experts

            section_logits = expert_logits[..., start_expert:end_expert]
            section_weights = self.adts[section_index](section_logits)

            section_tensor = self.norm_and_acts[section_index](section_tensor)
            section_output = self.dynamic_convs[section_index].forward_manually(
                section_tensor,
                section_weights,
            )
            outputs.append(section_output)
            start_expert = end_expert

        return outputs


class SpectralUpsampler(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        strides: tuple[int, ...],
        num_experts_per_section: tuple[int, ...] | int = 4,
        *,
        norm_type: NormType = NormType.GROUP,
        act_type: ActType = ActType.RELU,
        positional_embedding: bool = True,
        skip_mode: SkipMode = SkipMode.CONCAT,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.strides = tuple(strides)

        if isinstance(num_experts_per_section, int):
            num_experts_per_section = tuple(
                [num_experts_per_section] * len(self.strides)
            )
        else:
            num_experts_per_section = tuple(num_experts_per_section)
        self.num_experts_per_section = num_experts_per_section
        self.skip_mode = skip_mode

        self.router = Router(
            channels=in_channels,
            num_experts=sum(self.num_experts_per_section),
            norm_type=norm_type,
            act_type=act_type,
            positional_embedding=positional_embedding,
        )

        self.skip_connections = nn.ModuleList()
        self.norm_and_acts: list[nn.Module] = nn.ModuleList()
        self.dynamic_convs: list[DynamicConvTranspose1d] = nn.ModuleList()
        self.adts: list[ADT] = nn.ModuleList()

        for section_index in range(self.num_sections):
            self.skip_connections.append(
                SkipConnection1d(
                    channels=in_channels,
                    # skip_channels=out_channels,
                    skip_mode=skip_mode,
                    norm_type=norm_type,
                    act_type=act_type,
                )
            )

            self.norm_and_acts.append(
                nn.Sequential(
                    Norm(norm_type, in_channels),
                    Act(act_type, in_channels),
                )
            )

            stride = self.strides[section_index]
            if stride > 1:
                kernel_size = stride * 2
                self.dynamic_convs.append(
                    DynamicConvTranspose1d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        num_experts=self.num_experts_per_section[section_index],
                        stride=stride,
                        router=None,
                    ),
                )
            else:
                kernel_size = 3
                self.dynamic_convs.append(
                    DynamicConv1d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=kernel_size,
                        num_experts=self.num_experts_per_section[section_index],
                        stride=stride,
                        router=None,
                    )
                )

            self.adts.append(
                ADT.from_kwargs(
                    num_experts=self.num_experts_per_section[section_index],
                )
            )

    @property
    def num_sections(self) -> int:
        return len(self.strides)

    def forward(
        self,
        section_tensors: list[Tensor],
        skip_tensors: list[Tensor] | None = None,
    ):
        if skip_tensors is None:
            skip_tensors = [None] * len(section_tensors)

        if len(section_tensors) != self.num_sections:
            raise ValueError(
                "Section tensor length mismatch: "
                f"len(section_tensors)={len(section_tensors)}, num_sections={self.num_sections}."
            )
        if len(skip_tensors) != len(section_tensors):
            raise ValueError(
                "Skip tensor length mismatch: "
                f"len(skip_tensors)={len(skip_tensors)}, len(section_tensors)={len(section_tensors)}."
            )

        section_tensors = [
            self.skip_connections[section_index](section_tensor, skip_tensor)
            for section_index, (section_tensor, skip_tensor) in enumerate(
                zip(section_tensors, skip_tensors)
            )
        ]
        expert_logits = self.router(torch.cat(section_tensors, dim=-1))

        outputs: list[Tensor] = []

        start_expert = 0
        for section_index, section_tensor in enumerate(section_tensors):
            num_experts = self.num_experts_per_section[section_index]
            end_expert = start_expert + num_experts

            section_logits = expert_logits[..., start_expert:end_expert]
            section_weights = self.adts[section_index](section_logits)

            section_tensor = self.norm_and_acts[section_index](section_tensor)
            section_output = self.dynamic_convs[section_index].forward_manually(
                section_tensor,
                section_weights,
            )
            outputs.append(section_output)
            start_expert = end_expert

        return outputs
# EOF
