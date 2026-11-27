class ImageUnavailable(RuntimeError):
    """The image model can't run here (missing packages, no GPU, out of GPU memory)."""


class ImageBackend:
    name = "base"

    def generate(self, prompt: str, seed: int):
        """Return a PIL image for the prompt. The seed makes the picture reproducible."""
        raise NotImplementedError
