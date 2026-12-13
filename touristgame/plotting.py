"""Plotting functions for the Tourist Game simulation."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

PLAYER_COLUMNS = ["n_players_tp", "n_players_uc", "n_players_tc", "n_players_up"]


def plot_history(
    history: pd.DataFrame, show: bool = False, save_file_name: str | None = None
) -> Figure:
    """Plot the history of the simulation."""
    figure, (count_axes, wealth_axes) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    history[PLAYER_COLUMNS].plot(ax=count_axes, ylabel="Number of players", logx=True)
    history["total_wealth"].plot(ax=wealth_axes, ylabel="Total wealth", logx=True)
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
    ax.imshow(snapshot, cmap="viridis", interpolation="nearest")
    ax.set_title("Network Snapshot")
    # ax.set_xlabel("Column")
    # ax.set_ylabel("Row")
    if save_file_name:
        figure.savefig(save_file_name, dpi=300)
    if show:
        plt.show()
    return figure
