import numpy as np


def function_1d(x: float) -> float:
    """Simple 1 Dimensional test function."""
    return x**2 / 25 - x / 3 + np.sin(x)


def function_10d(
    x: list[float],
) -> float:
    """
    Simple 10 Dimensional test function.
    """
    a0 = (x[0] - 2) ** 2 / 25
    a1 = (x[1] + 1) ** 2 / 25
    a2 = (x[2] - 3) ** 2 / 25
    a3 = (x[3] + 4) ** 2 / 25
    a4 = (x[4] - 5) ** 2 / 25
    a5 = (x[5] + 6) ** 2 / 25
    a6 = (x[6] - 8) ** 2 / 25
    a7 = (x[7] + 7) ** 2 / 25
    a8 = (x[8] - 9) ** 2 / 25
    a9 = (x[9] + 10) ** 2 / 25
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + 1.2


__all__ = [
    "function_1d",
    "function_10d",
]
