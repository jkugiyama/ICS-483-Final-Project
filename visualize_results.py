import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("results/final_results.csv")

os.makedirs("results/figures", exist_ok=True)

metrics = [
    ("f1", "F1 Score", True),
    ("idf1", "IDF1 Score", True),
    ("id_switches", "ID Switches", False),
    ("total_time", "Total Runtime (seconds)", False)
]

for metric, label, percentage in metrics:

    plt.figure(figsize=(8, 5))

    for tracker in df["tracker"].unique():

        subset = df[
            df["tracker"] == tracker
        ].sort_values("effective_fps")

        values = subset[metric]

        if percentage:
            values = values * 100

        plt.plot(
            subset["effective_fps"],
            values,
            marker="o",
            linewidth=2,
            label=tracker
        )

    plt.xlabel("Effective Input FPS")
    plt.ylabel(
        label + " (%)" if percentage else label
    )

    plt.title(f"{label} vs. Input FPS")

    if percentage:
        plt.ylim(0, 100)

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        f"results/figures/{metric}.png",
        dpi=300
    )

    plt.close()

print("Graphs saved in results/figures/")