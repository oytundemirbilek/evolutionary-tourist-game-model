"""Define classes and functions related to the core game logic."""

from typing import Literal

import numpy as np

from touristgame.agents import Agent

Strategy = Literal["TP", "TC", "UP", "UC"]
# 2B > T > B > S > X
benefit, sucker_payoff, temptation, provider_opportunism = 25, 10, 40, 30
BASE_PAYOFF: dict[tuple[Strategy, Strategy], tuple[float, float]] = {
    ("TP", "TC"): (benefit, benefit),
    ("TP", "UC"): (-sucker_payoff, temptation),
    ("UP", "TC"): (provider_opportunism, -provider_opportunism),
    ("UP", "UC"): (provider_opportunism, -provider_opportunism),
}


class SquareLatticeNetwork:
    """Represent a square lattice network."""

    NEIGHBOR_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, size: int = 100) -> None:
        self.size = size  # L
        self.grid: list[list[Agent]] = [
            [
                Agent(location=(row, col), initial_reputation=np.random.randint(0, 21))
                for col in range(size)
            ]
            for row in range(size)
        ]

    def get_agent(self, location: tuple[int, int]) -> Agent:
        """Get the agent at a specific location in the grid."""
        row, col = location
        return self.grid[row][col]

    def get_neighbors(self, agent: Agent) -> list[Agent]:
        """Get the four neighbors of a specific agent in the grid."""
        row, col = agent.location
        return [
            self.grid[(row + row_step) % self.size][(col + col_step) % self.size]
            for row_step, col_step in self.NEIGHBOR_OFFSETS
        ]

    def sample_target_agents(self, n_target_agents: int) -> list[Agent]:
        """Pick distinct random agents from the lattice to interact with external agents."""
        flat_indices = np.random.choice(
            self.size * self.size, size=n_target_agents, replace=False
        )
        return [
            self.grid[index // self.size][index % self.size] for index in flat_indices
        ]


class PayoffMatrix:
    """Represent a payoff matrix."""

    def __init__(self, reputation_threshold: int) -> None:

        self.reputation_threshold = reputation_threshold  # Z
        self.base_matrix = BASE_PAYOFF

    def calculate_reputation_multiplier(self, reputation_score: float) -> float:
        """Calculate the reputation multipleier based on reputation score and threshold."""
        return (
            reputation_score - self.reputation_threshold
        ) / self.reputation_threshold

    def get_payoff(
        self, strategy1: Strategy, strategy2: Strategy, reputation_score: float
    ) -> tuple[float, float] | None:
        """Get the payoff resulting from the interaction of two given strategies."""
        # (R - Z) / Z
        multiplier = self.calculate_reputation_multiplier(reputation_score)
        scores = self.base_matrix.get((strategy1, strategy2))
        if scores is None:
            # provider–provider, consumer–consumer interactions are invalid, so returns None
            return None
        score1, score2 = scores
        return score1 * abs(score1) * multiplier, score2 * abs(score2) * multiplier
