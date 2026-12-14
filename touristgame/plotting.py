"""Plotting functions for the Tourist Game simulation."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

PLAYER_COLUMNS = ["n_players_tp", "n_players_uc", "n_players_tc", "n_players_up"]
# STRATEGY_CODES = {"TP": 0, "TC": 1, "UP": 2, "UC": 3}
STRATEGY_COLORS = ["tab:blue", "tab:green", "tab:red", "tab:orange"]


def plot_history(
    history: pd.DataFrame, show: bool = False, save_file_name: str | None = None
) -> Figure:
    """Plot the history of the simulation."""
    figure, (count_axes, wealth_axes) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    history[PLAYER_COLUMNS].plot(ax=count_axes, ylabel="Number of players")
    history["total_wealth"].plot(ax=wealth_axes, ylabel="Total wealth")
    count_axes.set_xscale("symlog", linthresh=1)
    wealth_axes.set_xscale("symlog", linthresh=1)
    count_axes.set_xlim(left=0)
    wealth_axes.set_xlim(left=0)
    figure.tight_layout()
    if save_file_name:
        figure.savefig(save_file_name, dpi=300)
    if show:
        plt.show()
    return figure


def plot_network_snapshot(
    snapshot: np.ndarray,
    show: bool = False,
    save_file_name: str | None = None,
) -> Figure:
    """Plot a snapshot of the network."""
    figure, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(
        snapshot,
        cmap=ListedColormap(STRATEGY_COLORS),
        vmin=-0.5,
        vmax=len(STRATEGY_COLORS) - 0.5,
        interpolation="nearest",
    )
    ax.set_title("Network Snapshot")
    # ax.set_xlabel("Column")
    # ax.set_ylabel("Row")
    if save_file_name:
        figure.savefig(save_file_name, dpi=300)
    if show:
        plt.show()
    return figure
