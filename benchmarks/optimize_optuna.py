from test_functions import function_1d, function_10d


# --- Goal is to find the minimum of the function_1d and function_10d ---
# function_1d signature:
# def function_1d(x: float) -> float:
# function_10d signature:
# def function_10d(x: list[float]) -> float:
# Domain is defined as (-10, 10) for all dimensions.

# Import optuna.
import optuna


def optimize_1d(n_trials: int) -> dict[str, float | list[float]]:
    """
    Optimize the 1D function using Optuna.
    """

    def objective(trial):
        x = trial.suggest_float("x", -10.0, 10.0)
        return function_1d(x)

    study = optuna.create_study(direction="minimize")

    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_value = study.best_value

    return {
        "best_parameters": [best_params["x"]],
        "best_value": best_value,
    }


def optimize_10d(n_trials: int) -> dict[str, float | list[float]]:
    """
    Optimize the 10D function.
    """

    def objective(trial):
        x = []
        for i in range(10):
            value = trial.suggest_float(f"x{i}", -10.0, 10.0)
            x.append(value)
        return function_10d(x)

    study = optuna.create_study(direction="minimize")

    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_value = study.best_value

    best_parameters = []

    for i in range(10):
        key = f"x{i}"
        value = best_params[key]
        best_parameters.append(value)

    return {
        "best_parameters": best_parameters,
        "best_value": best_value,
    }


def main():
    """
    Main function to run the optimization.
    """
    print("Starting optimization for 1D and 10D functions...")
    result_1d = optimize_1d(n_trials=15)
    print("Starting optimization for 10D function...")
    result_10d = optimize_10d(n_trials=40)
    print("1D Optimization Result:")
    print("Best Parameters:", result_1d["best_parameters"])
    print("Best Value:", result_1d["best_value"])
    print("")
    print("10D Optimization Result:")
    print("Best Parameters:", result_10d["best_parameters"])
    print("Best Value:", result_10d["best_value"])


if __name__ == "__main__":
    main()
