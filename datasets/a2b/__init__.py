"""
Paper: A2B: Neural Rendering of Ambisonic Recordings to Binaural
Url: https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10890507
Github: https://github.com/facebookresearch/A2B/tree/main
"""
from .semi_anechoic_speech_10 import A2B as A2B10R1
from .standard_room_speech_10 import A2B as A2B10R2
from .semi_anechoic_music_speech_4 import A2B as A2B4MP
from .semi_anechoic_music_speech_2 import A2B as A2B2MP