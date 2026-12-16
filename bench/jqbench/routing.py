import torch


def make_ids(dist: str, tokens: int, E: int, K: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    key, _, arg = dist.partition(":")
    p = torch.ones(E, dtype=torch.float64)
    if key == "zipf":
        p = torch.arange(1, E + 1, dtype=p.dtype).pow(-float(arg))
    elif key == "hot" and 0 < int(arg) <= E:
        h = int(arg)
        if h < E:
            p[:h] = 0.5 / h
            p[h:] = 0.5 / (E - h)
    elif dist != "uniform":
        raise ValueError(f"unsupported external routing {dist}")
    permutation = torch.randperm(E, generator=generator)
    choices = torch.multinomial(p.expand(tokens, -1), K, replacement=False, generator=generator)
    return permutation[choices].int()
