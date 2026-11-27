"""How well do the pictures match their recipes? CLIP puts images and text in one space; we compare.

For N dishes we build an N x N matrix of image-vs-caption similarity. A picture that matches its own caption
better than the other captions is evidence that the model drew the right dish. These are three numbers:
the mean similarity of matching pairs, the mean of mismatched pairs, and top-1 accuracy (chance is 1/N).
"""
from statistics import mean


def alignment_report(sim: list[list[float]]) -> dict:
    n = len(sim)
    if n < 2 or any(len(row) != n for row in sim):
        raise ValueError("Need a square similarity matrix with at least 2 rows.")
    matched = [sim[i][i] for i in range(n)]
    mismatched = [sim[i][j] for i in range(n) for j in range(n) if i != j]
    top1 = sum(1 for i in range(n) if max(range(n), key=lambda j: sim[i][j]) == i)
    return {"n": n, "matched": mean(matched), "mismatched": mean(mismatched),
            "gap": mean(matched) - mean(mismatched), "top1": top1 / n, "chance": 1 / n}


class ClipScorer:
    """Image/text similarity with CLIP ViT-B/32 (through sentence-transformers)."""

    def __init__(self, model_name: str = "clip-ViT-B-32"):
        from sentence_transformers import SentenceTransformer, util
        self._util = util
        self._model = SentenceTransformer(model_name)

    def matrix(self, images, captions) -> list[list[float]]:
        img = self._model.encode(images, convert_to_tensor=True)
        txt = self._model.encode(captions, convert_to_tensor=True)
        return self._util.cos_sim(img, txt).tolist()
