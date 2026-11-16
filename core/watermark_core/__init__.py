"""watermark_core - decentralized invisible watermarking engine."""

from .payload import Payload, PayloadError  # noqa: F401
from .image import embed_array, embed_file, embed_bytes, decode_array, decode_bytes, decode_file, DecodeResult  # noqa: F401

__version__ = "0.1.0"
