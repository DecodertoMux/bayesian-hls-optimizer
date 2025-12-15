from test_functions import function_1d, function_10d
import matplotlib.pyplot as plt
import numpy as np
import csv
from ax import Client, RangeParameterConfig


def track_optimization_1d(max_trials: int) -> list[float]:
    """
    Run 1D optimization and track the running best value at each trial.

    Args:
        max_trials: Maximum number of trials to run

    Returns:
        List of running best values (one for each trial)
    """

    def objective_1d(parameters):
        x = parameters["x"]
        value = function_1d(x)
        return {"objective": value}

    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name="x", parameter_type="float", bounds=(-10.0, 10.0))
        ],
        name="track_optimization_1d",
    )
    client.configure_optimization(objective="-objective")

    best_values = []
    best_value = float("inf")

    for _ in range(max_trials):
        trials = client.get_next_trials(1)
        for trial_index, trial_params in trials.items():
            result = objective_1d(trial_params)
            client.complete_trial(trial_index, result)

            objective_value = result["objective"]

            best_value = min(objective_value, best_value)
            best_values.append(best_value)

    return best_values


def track_optimization_10d(max_trials: int) -> list[float]:
    """
    Run 10D optimization and track the running best value at each trial.

    Args:
        max_trials: Maximum number of trials to run

    Returns:
        List of running best values (one for each trial)
    """

    def objective_10d(parameters: dict[str, float]) -> dict[str, float]:
        x = [parameters[f"x{i}"] for i in range(10)]
        value = function_10d(x)
        return {"objective": value}

    parameters = []

    for i in range(10):
        param = RangeParameterConfig(
            name=f"x{i}", parameter_type="float", bounds=(-10.0, 10.0)
        )
        parameters.append(param)

    client = Client()
    client.configure_experiment(
        parameters=parameters,
        name="track_optimization_10d",
    )
    client.configure_optimization(objective="-objective")

    best_values = []
    best_value = float("inf")

    for _ in range(max_trials):
        trials = client.get_next_trials(1)
        for trial_index, trial_params in trials.items():
            result = objective_10d(trial_params)
            client.complete_trial(trial_index, result)

            objective_value = result["objective"]
            best_value = min(objective_value, best_value)
            best_values.append(best_value)

    return best_values


def run_multiple_optimizations_1d(max_trials: int, num_reps: int) -> list[list[float]]:
    """
    Run 1D optimization multiple times and collect running best values.

    Args:
        max_trials: Maximum number of trials per run
        num_reps: Number of repetitions

    Returns:
        List of lists, where each sublist contains running best values for one run
    """
    all_runs = []
    for rep in range(num_reps):
        print(f"Running 1D optimization repetition {rep + 1}/{num_reps}")

        # Add rest of the implementation.
        run_values = track_optimization_1d(max_trials)
        all_runs.append(run_values)

    return all_runs


def run_multiple_optimizations_10d(max_trials: int, num_reps: int) -> list[list[float]]:
    """
    Run 10D optimization multiple times and collect running best values.

    Args:
        max_trials: Maximum number of trials per run
        num_reps: Number of repetitions

    Returns:
        List of lists, where each sublist contains running best values for one run
    """
    all_runs = []
    for rep in range(num_reps):
        print(f"Running 10D optimization repetition {rep + 1}/{num_reps}")

        # Add rest of the implementation.
        run_values = track_optimization_10d(max_trials)
        all_runs.append(run_values)

    return all_runs


def plot_convergence(title: str, all_runs: list[list[float]]) -> None:
    """
    Plot the convergence of optimization runs showing mean and standard deviation.

    Args:
        title: Title for the plot
        all_runs: List of lists, where each sublist contains running best values for one run
    """
    runs_array = np.array(all_runs)

    # Calculate mean and standard deviation across runs
    mean_values = np.mean(runs_array, axis=0)
    std_values = np.std(runs_array, axis=0)

    trials = np.arange(1, len(mean_values) + 1)

    plt.figure(figsize=(10, 6))

    # Plot individual runs with low alpha
    for run in all_runs:
        plt.plot(trials, run, alpha=0.3, color="lightblue", linewidth=0.5)

    # Plot mean line
    plt.plot(trials, mean_values, color="blue", linewidth=2, label="Mean")

    # Plot confidence interval (mean ± std)
    plt.fill_between(
        trials,
        mean_values - std_values,
        mean_values + std_values,
        alpha=0.3,
        color="blue",
        label="±1 Std Dev",
    )

    plt.xlabel("Number of Trials")
    plt.ylabel("Best Objective Value")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    filename = title.replace(" ", "_") + ".png"
    plt.savefig(filename)
    print(f"Plot saved as {filename}")

    # Save the mean and std values as a CSV file
    csv_filename = title.replace(" ", "_") + ".csv"
    with open(csv_filename, mode="w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Trial", "Mean", "Std"])
        for i, (mean, std) in enumerate(zip(mean_values, std_values), start=1):
            writer.writerow([i, mean, std])
    print(f"CSV saved as {csv_filename}")


def main():
    """
    Main function to demonstrate convergence tracking and plotting.
    """
    print("Exploring optimization convergence with Ax...")

    # Run 1D optimization multiple times
    print("\n=== 1D Function Optimization ===")
    runs_1d = run_multiple_optimizations_1d(max_trials=30, num_reps=20)
    plot_convergence("1D Function Ax Optimization Convergence", runs_1d)

    # Run 10D optimization multiple times
    print("\n=== 10D Function Optimization ===")
    runs_10d = run_multiple_optimizations_10d(max_trials=50, num_reps=20)
    plot_convergence("10D Function Ax Optimization Convergence", runs_10d)

    # Print final statistics
    final_1d = [run[-1] for run in runs_1d]
    final_10d = [run[-1] for run in runs_10d]

    print(f"\n=== Final Results Summary ===")
    print(f"1D Function - Final best values:")
    print(f"  Mean: {np.mean(final_1d):.6f}")
    print(f"  Std:  {np.std(final_1d):.6f}")
    print(f"  Best: {np.min(final_1d):.6f}")

    print(f"10D Function - Final best values:")
    print(f"  Mean: {np.mean(final_10d):.6f}")
    print(f"  Std:  {np.std(final_10d):.6f}")
    print(f"  Best: {np.min(final_10d):.6f}")


if __name__ == "__main__":
    main()
