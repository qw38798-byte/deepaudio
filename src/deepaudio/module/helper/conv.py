from abc import ABC, abstractmethod


Size_Nd = int | tuple[int, ...]


class ConvHelper(ABC):
    @staticmethod
    @abstractmethod
    def infer_padding(
        kernel_size: Size_Nd,
        stride: Size_Nd,
        dilation: Size_Nd,
    ):
        raise NotImplementedError