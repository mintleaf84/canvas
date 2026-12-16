"""Separable natural evolution strategy with streamed candidate evaluation."""

import math

import torch


class SNES:
    """Use a common batch and global or element-specific fitness rankings for all parameters."""

    def __init__(self, model, population, sigma, seed):
        self.mean = model.parameters_flat.detach().clone()
        self.sigma = torch.full_like(self.mean, sigma)
        self.generator = torch.Generator(device=self.mean.device).manual_seed(seed)
        dimension = self.mean.numel() // len(model.types)
        self.rate = (3 + math.log(dimension)) / (10 * math.sqrt(dimension))
        ranks = torch.arange(
            1, population + 1, device=self.mean.device, dtype=self.mean.dtype
        )
        utility = (math.log(population / 2 + 1) - ranks.log()).clamp_min(0)
        self.utility = utility / utility.sum() - 1 / population

    def state_dict(self):
        """Return the full diagonal distribution and its private random stream."""
        return dict(mean=self.mean, sigma=self.sigma, rng=self.generator.get_state())

    def load_state_dict(self, state):
        """Restore the search distribution at a generation boundary."""
        self.mean.copy_(state["mean"])
        self.sigma.copy_(state["sigma"])
        self.generator.set_state(state["rng"].cpu())

    def _noise(self):
        return torch.randn(
            self.mean.shape,
            generator=self.generator,
            device=self.mean.device,
            dtype=self.mean.dtype,
        )

    def step(self, model, objective, chunk_size):
        """Replay noise for the update to avoid a population-by-parameter array."""
        model.eval()
        start = self.generator.get_state()
        scores = []
        for first in range(0, len(self.utility), chunk_size):
            count = min(chunk_size, len(self.utility) - first)
            noise = torch.stack([self._noise() for _ in range(count)])
            scores.append(objective(self.mean + self.sigma * noise))
        fitness = torch.cat(scores)
        if not torch.isfinite(fitness).all():
            raise ValueError("Non-finite SNES fitness")
        if fitness.ndim == 1:
            weights = self._rank(fitness)
            owners = None
        else:
            from canvas.train.nep_loss import parameter_groups

            owners = parameter_groups(model)
            weights = torch.stack([self._rank(col) for col in fitness.T], 1)
        self.generator.set_state(start)
        shift = torch.zeros_like(self.mean)
        scale = torch.zeros_like(self.mean)
        for weight in weights:
            if owners is not None:
                weight = weight[owners]
            noise = self._noise()
            shift.add_(weight * noise)
            scale.add_(weight * (noise.square() - 1))
        self.mean.add_(self.sigma * shift)
        self.sigma.mul_((self.rate * scale).exp()).clamp_(1e-12, 1.0)
        with torch.no_grad():
            model.parameters_flat.copy_(self.mean)

    def _rank(self, fitness):
        """Share rank utility among equal scores, including absent species."""
        if (fitness == fitness[0]).all():
            return torch.zeros_like(fitness)
        ordered, order = fitness.sort()
        # Average utilities for tied candidates to avoid arbitrary updates.
        _, groups, counts = torch.unique_consecutive(
            ordered, return_inverse=True, return_counts=True
        )
        sums = torch.zeros_like(counts, dtype=self.mean.dtype)
        sums.index_add_(0, groups, self.utility)
        weights = torch.empty_like(fitness)
        weights[order] = (sums / counts)[groups]
        return weights
