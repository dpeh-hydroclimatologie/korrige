import numpy as np
import pandas as pd
import pytest

from korrige import Sites


def synthetic_network(n_stations: int = 30, n_days: int = 150, length_scale: float = 80.0, seed: int = 1, missing: float = 0.1) -> Sites:
    """Synthetic network: the model error is a Gaussian field of exponential correlation, and the measurement adds a noise of standard deviation 0.05."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 300, n_stations), rng.uniform(0, 300, n_stations)
    area = np.exp(rng.normal(6.5, 1.0, n_stations))
    h = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    chol = np.linalg.cholesky(0.09 * np.exp(-h / length_scale) + 1e-9 * np.eye(n_stations))
    error = chol @ rng.normal(size=(n_stations, n_days))
    season = np.sin(np.linspace(0, 3 * np.pi, n_days))[None, :]
    z_bg = -4.0 + 0.8 * season + 0.002 * x[:, None] + rng.normal(0, 0.05, (n_stations, 1))
    z_obs = z_bg + error + rng.normal(0, 0.05, (n_stations, n_days))
    z_obs[rng.uniform(size=z_obs.shape) < missing] = np.nan
    table = pd.DataFrame({
        "log_drainage_area": np.log(area),
        "mean_elevation_m": 200 + 0.5 * y + rng.normal(0, 20, n_stations),
        "f_forest": rng.uniform(0.3, 0.9, n_stations),
        "geology": rng.choice(["a", "b"], n_stations),
    })
    return Sites(ids=np.array([f"S{i:02d}" for i in range(n_stations)]), x=x, y=y, area=area, obs=z_obs, background=z_bg, table=table)


@pytest.fixture
def network() -> Sites:
    return synthetic_network()
