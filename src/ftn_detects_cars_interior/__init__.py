"""ftn_detects_cars_interior —cars interior image pipeline.

Qwen3-VL item detection, SAM3 text-only instance segmentation, Qwen3-VL
item attributes, dual colour extraction (glossy k-means / matte JCh
histograms with neon, metallic, true-black and true-white interceptors) and a
Qwen3-VL spatial colour validation pass.

Ported from ``ftn-image-pipelines/colabs/Cars_Interior_Qwen-11/11.ipynb``.
"""

__version__ = "0.1.0"
