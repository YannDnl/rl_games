import argparse
import numpy as np
import matplotlib.pyplot as plt


def plot(path: str):
    stats_path = path.replace(".pt", "_stats.npy")
    stats = np.load(stats_path, allow_pickle=True).item()
    steps = stats["steps"] 
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(steps, stats["mean_score"], label="Mean score")
    ax.plot(steps, stats["max_score"],  label="Max score")
    ax.set_xlabel("Steps")
    ax.set_ylabel("Score")
    ax.set_title("Score vs Training Steps")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    plot_path = path.replace(".pt", "_scores.png")
    fig.savefig(plot_path)
    print(f"Plot saved to {plot_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path",          type=str,   default="checkpoints/ppo.pt")
    args = parser.parse_args()

    plot(args.path)
