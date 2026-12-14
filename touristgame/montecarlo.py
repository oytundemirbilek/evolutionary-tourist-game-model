"""Run the Monte Carlo simulation of the sharing economy trust game."""

from copy import deepcopy

import numpy as np
import pandas as pd
from tqdm import tqdm  # type: ignore[import-untyped]

from touristgame.agents import MAX_REPUTATION, MIN_REPUTATION, Agent, Strategy
from touristgame.game import PayoffMatrix, SquareLatticeNetwork

STRATEGIES: tuple[Strategy, ...] = ("TP", "TC", "UP", "UC")
# replace with your real strategy labels for plotting
STRATEGY_CODES = {"TP": 0, "TC": 1, "UP": 2, "UC": 3}

# Scenario 1: Equal proportions of the four strategies
# Scenario 2: More consumers than providers
# Scenario 3: More providers than consumers
# Scenario 4: More untrustworthy than trustworthy
# Scenario 5: More trustworthy than untrustworthy
SCENARIOS: dict[str, dict[Strategy, float]] = {
    "equal": {"TP": 0.25, "TC": 0.25, "UP": 0.25, "UC": 0.25},
    "consumer-dominant": {"TP": 0.05, "TC": 0.45, "UP": 0.05, "UC": 0.45},
    "provider-dominant": {"TP": 0.45, "TC": 0.05, "UP": 0.45, "UC": 0.05},
    "untrustworthy-dominant": {"TP": 0.05, "TC": 0.05, "UP": 0.45, "UC": 0.45},
    "trustworthy-dominant": {"TP": 0.45, "TC": 0.45, "UP": 0.05, "UC": 0.05},
}


class MonteCarloSimulation:
    """Run the game on a square lattice until strategy counts and total wealth stabilize."""

    def __init__(
        self,
        size: int = 100,
        scenario: str = "equal",
        reputation_threshold: int = 2,
        max_steps: int = 10000,
        snapshot_steps: tuple[int, ...] = (9, 29, 99, 9999),
        n_target_agents: int = 0,
        ext_agents_per_tgt_agent: int = 0,
        target_agent_selection_period: int = 1,
    ) -> None:
        self.network = SquareLatticeNetwork(size)
        self.payoff_matrix = PayoffMatrix(reputation_threshold)
        self.agents = [agent for row in self.network.grid for agent in row]
        self.initial_proportions = SCENARIOS[scenario]
        self.n_target_agents: int = n_target_agents
        self.ext_agents_per_tgt_agent: int = ext_agents_per_tgt_agent
        self.target_agent_selection_period: int = target_agent_selection_period

        self.max_steps = max_steps
        self.history: list[dict[str, float]] = []
        self.snapshot_steps = snapshot_steps
        self.snapshots: list[SquareLatticeNetwork] = []

    def initialize(self) -> None:
        """Step 2: give each agent a random strategy, a random reputation and zero wealth."""
        strategies = np.array(list(self.initial_proportions))
        probabilities = np.array(list(self.initial_proportions.values()))
        strategy_counts = np.round(probabilities * len(self.agents)).astype(int)
        strategy_pool = np.random.permutation(np.repeat(strategies, strategy_counts))
        for agent, strategy in zip(self.agents, strategy_pool, strict=True):
            agent.current_strategy = strategy
            agent.current_wealth = 0.0
            agent.current_reputation = np.random.randint(
                MIN_REPUTATION, MAX_REPUTATION + 1
            )
        self.history.clear()

    def add_payoffs_from_external_agents(self, agent: "Agent") -> None:
        """Add payoffs from the interactions with external agents to the internal agents' wealth."""
        external_agents = [
            Agent(location=(-1, -1), initial_strategy="TC")
            for _ in range(self.ext_agents_per_tgt_agent)
        ]
        agent.update_wealth(external_agents, self.payoff_matrix)

    def update_agent_payoffs(self, agent: "Agent") -> None:
        """Play a round for a single agent."""
        neighbors = self.network.get_neighbors(agent)
        agent.update_wealth(neighbors, self.payoff_matrix)
        agent.update_reputation()

    def update_agent_strategy(
        self, agent: "Agent", previous_network: "SquareLatticeNetwork"
    ) -> None:
        """Update a single agent's reputation and strategy."""
        # Get neighbor from the last timestep (before the neighbor's strategy is updated)
        neighbors = previous_network.get_neighbors(agent)
        neighbor = neighbors[np.random.randint(len(neighbors))]
        agent.update_strategy(neighbor.current_strategy, neighbor.current_wealth)

    def play_round(self) -> None:
        """Each agent plays its four neighbors and stores its summed payoff."""
        # Copy network to be able to get neighbor strategy from the last timestep.
        previous_network = deepcopy(self.network)
        if self.n_target_agents != 0:
            if len(self.history) % self.target_agent_selection_period == 0:
                self.target_agents = self.network.sample_target_agents(
                    self.n_target_agents
                )
            for tgt_agent in self.target_agents:
                self.add_payoffs_from_external_agents(tgt_agent)

        for agent in self.agents:
            # Step 3: Game Initiation
            self.update_agent_payoffs(agent)
        for agent in self.agents:
            # Step 4: Strategy update
            self.update_agent_strategy(agent, previous_network)

    def calculate_total_revenue(self) -> float:
        """Calculate the total revenue of all agents."""
        return sum(agent.current_wealth for agent in self.agents)

    def save_current_state(self) -> None:
        """Step 5: store strategy counts, total wealth and mean reputation for this round."""
        self.history.append(
            {
                "total_wealth": sum(agent.current_wealth for agent in self.agents),
                "n_players_tp": sum(
                    1 for agent in self.agents if agent.current_strategy == "TP"
                ),
                "n_players_tc": sum(
                    1 for agent in self.agents if agent.current_strategy == "TC"
                ),
                "n_players_up": sum(
                    1 for agent in self.agents if agent.current_strategy == "UP"
                ),
                "n_players_uc": sum(
                    1 for agent in self.agents if agent.current_strategy == "UC"
                ),
            }
        )

    def history_to_dataframe(self) -> "pd.DataFrame":
        """Convert the history of the simulation to a pandas DataFrame."""
        history_df = pd.DataFrame(self.history)
        history_df.index.name = "step"
        return history_df

    def snapshots_to_matrix(self) -> "np.ndarray":
        """Convert the snapshots of the simulation to a numpy array."""
        snapshots_matrix = np.array(
            [
                [
                    [STRATEGY_CODES[agent.current_strategy] for agent in row]
                    for row in snapshot.grid
                ]
                for snapshot in self.snapshots
            ]
        )
        return snapshots_matrix

    def run(
        self, progress_bar_position: int | None = None
    ) -> list[SquareLatticeNetwork]:
        """Run the Monte Carlo simulation until strategy counts and total wealth stabilize."""
        self.initialize()

        for step in tqdm(range(self.max_steps), position=progress_bar_position):
            self.play_round()
            self.save_current_state()
            if step in self.snapshot_steps:
                snapshot_network = deepcopy(self.network)
                self.snapshots.append(snapshot_network)
        return self.snapshots
