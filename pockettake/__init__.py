"""PocketTAKE motion networks. Constructors initialize parameters, not pretrained weights."""

from .codec import BodyCodec
from .denoiser import RootBodyDenoiser

__all__ = ["BodyCodec", "RootBodyDenoiser", "build_models"]


def build_models() -> tuple[RootBodyDenoiser, BodyCodec]:
    """Build the paper's 20 Hz denoiser and four-frame codec, in that order."""
    return RootBodyDenoiser(), BodyCodec()
