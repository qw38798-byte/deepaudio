from .codec import CodecEvaluator


class SeparatorEvaluator(CodecEvaluator):
    _path_to_df: str = "codec.csv"