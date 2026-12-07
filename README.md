# korrige

> [Sometimes all you need is 20 seconds of insane korrige](https://youtu.be/p_3uUlwmbKs?si=Y2h0tTh0jT00TGaw&t=70). - We Bought a Zoo, Aline Brosh McKenna and Cameron Crowe, 2011

**Alpha version: the API may still change.**

**korrige reorganises and extends a private package that was mostly written by hand. Most of the reorganization work was AI-assisted.**

Statistical interpolation of observations, with or without a background field, with a common cross-validation to compare methods. The core works on any variable. `korrige.hydro` adds what depends on catchments. `korrige` is a courageous French pun for *krige* (kridge) and *corrige* (correct).

## Installation

`korrige` requires Python 3.11 or later, numpy, scipy and pandas. Install it from GitHub:

```
pip install git+https://github.com/dpeh-hydroclimatologie/korrige.git
```

The `gp` extra adds scikit-learn, whose kernels `KernelInterpolation` uses: `pip install "korrige[gp] @ git+https://github.com/dpeh-hydroclimatologie/korrige.git"`.

To work on the package itself, clone the repository, then run `pixi install` and `pixi run test` (Windows, Linux or macOS on Apple silicon). GitHub runs the tests on Linux and Windows, with Python 3.11 and 3.14 and with the oldest supported versions of numpy, scipy and pandas.

## Example

```python
import numpy as np
import korrige as krg

# 40 stations and 10 targets on a plane in km, 365 days. The background misses an error of exponential correlation (60 km)
rng = np.random.default_rng(0)
x, y = rng.uniform(0, 300, (2, 50))
distance = np.hypot(x[:, None] - x, y[:, None] - y)
error = np.linalg.cholesky(np.exp(-distance / 60) + 1e-9 * np.eye(50)) @ rng.normal(size=(50, 365))
background = rng.normal(size=(50, 365))
obs = background + error + rng.normal(0, 0.5, (50, 365))

stations = krg.Sites(ids=np.arange(40), x=x[:40], y=y[:40], obs=obs[:40], background=background[:40])
targets = krg.Sites(ids=np.arange(40, 50), x=x[40:], y=y[40:], background=background[40:])

oi = krg.OptimalInterpolation(ecf_form="exponential").fit(stations)
prediction = oi.predict(stations, targets)  # prediction.value and prediction.error_var: (targets, days)
table = krg.scores(krg.leave_one_out(oi, stations))
print(table[["rmse", "coverage_90"]].median())
```

## Concepts

A site is a point where the variable is observed or estimated: a gauging or weather station, a river reach, a grid cell. `Sites` holds, for each site, its identifier, projected coordinates `x` and `y`, the series `obs` and `background` of shape (sites, days), an optional `area`, optional dates `time` and an optional pandas DataFrame of metadata and attributes, one row per site. Identifiers must be unique. When stations and targets both carry `time`, `predict` checks that they cover the same dates.

`korrige` neither projects nor transforms. Pass projected coordinates, in any length unit, with areas in the square of that unit. A `GeographicCoordinatesWarning` is raised when the coordinates look like degrees. Pass the values on the scale to be interpolated, for instance ln(Q/A) for streamflow, and transform the estimates back afterwards.

All methods share one interface:

- `fit(stations)` estimates the parameters of the method (variogram, error correlation) from all stations and days. It keeps only the parameters.
- `predict(stations, targets)` estimates the variable at the targets, day by day, with the stations observed that day. Stations, period and targets may differ from those of `fit`, so a fitted method can correct a new background, a new period or new sites.
- `weights(stations, targets, valid)` returns the weight of each station in the estimate of each target, for linear methods.

Each method interpolates one of two fields, chosen by `field`. With `"value"`, it interpolates the observations and ignores the background, like the reference methods of the article. With `"departure"`, it interpolates obs - background and adds it to the background at the target.

## Methods

- `Background`: the background alone (HM, the hydrological model, in the article). It is the baseline that measures what the observations add.
- `NearestNeighbours`: mean of the n nearest observed stations (3NN in the article), uniform or inverse-distance weights.
- `OrdinaryKriging`: local kriging with uncertain data (OK in the article), climatological exponential variogram normalised by the daily variance.
- `OptimalInterpolation`: optimal interpolation of the departures (SI in the article). `ecf_estimator` chooses how the correlation function is estimated. `"variogram"` pools pairs and days; an error shared by all stations on a day then lengthens L. `"daily_centred"` centres the departures day by day first, which removes the shared error but also shortens L: on simulated data of range 80 km over a 400 km network, it finds about 36 km. `"centred_model"` fits the same centred correlations with R(h) centred the same way, and finds about 76 km with or without a shared error. `ecf_params` imposes R0 and L instead, for instance those fitted on a larger network: `OptimalInterpolation(ecf_params=province.ecf_params_)`, with the same `ecf_form` and distance.
- `KernelInterpolation`: Gaussian-process interpolation with any kernel that follows the scikit-learn protocol, for instance `ConstantKernel() + ConstantKernel() * Matern(nu=0.5) + WhiteKernel()`. `fit` maximises the Gaussian likelihood of the departures, summed over days, with one set of hyperparameters for all days. A `WhiteKernel` term is the observation error, which `OptimalInterpolation` sets through `ratio_var_bg`: it is estimated with the other hyperparameters unless it is fixed in the kernel. The arguments and attributes shared with scikit-learn's `GaussianProcessRegressor` (`kernel`, `optimizer`, `n_restarts_optimizer`, `random_state`, `kernel_`, `log_marginal_likelihood_value_`) have the same meaning; `features` adds table columns as inputs, with one length scale each. With a fixed `Matern(nu=0.5)` kernel, it gives the same estimates as `OptimalInterpolation(ecf_form="exponential")`. korrige never imports scikit-learn: install it with the `gp` extra.
- `hydro.TopKriging`: top-kriging (TK in the article, Skøien et al., 2006), point variogram regularised over the catchments. It requires `area`.

`OptimalInterpolation` and `OrdinaryKriging` share one kriging solver (`korrige.methods.krige`). The weight constraint (`"simple"`, zero mean, or `"ordinary"`, weights summing to 1) and the neighbourhood size (`n_neighbours`) are options of both, independent of the correlation model. The default parameters, such as the measurement-error variance of the kriging methods, are those of the streamflow application: set them for another variable.

## Distances

A distance is any callable `distance(a, b) -> np.ndarray` returning the (len(a), len(b)) matrix between two `Sites`. Methods receive it at construction.

- `distances.euclidean`: distance between the site coordinates.
- `distances.gower(ranges)`: Gower distance between site attributes. Numeric or qualitative attributes; missing values are left out pair by pair. `distances.gower_ranges(table, columns)` computes the ranges.
- `distances.weighted_sum(distances, scales)`: sum of distances, each divided by its scale, for instance `distances.median_distance(d, stations)`.
- `DistanceMatrix(values, rows, cols)`: a precomputed numpy matrix looked up by site identifier. Any tool can produce it (scipy, nuee, a river-network distance).
- `hydro.bounding_box`: bounding-box distance, which separates catchments of very different areas. It requires `area`.

Both `euclidean` and `bounding_box` accept `columns=("x_gauge", "y_gauge")` to use two columns of the site table as coordinates, for instance gauges and reach outlets instead of catchment centroids.

With numeric attributes, the Gower distance is a weighted Manhattan distance. The exponential correlation exp(-d/L) then stays positive definite, and so does that of a weighted sum of Euclidean and Gower distances. The SOAR form (1 + d/L) exp(-d/L) of the article has no such guarantee outside Euclidean space, so Gower strategies use the exponential form.

## Validation

`leave_one_out(method, stations)` removes each station in turn and estimates it from the others. It fits a copy of the method and leaves the one passed unchanged, as `cross_val_score` in scikit-learn. The removed station only passes its background. By default the parameters are fitted once with all stations, as in the article; `refit=True` refits them without the removed station. Kriging methods that use all observed stations (`n_neighbours=None`), such as `OptimalInterpolation` by default, compute the leave-one-out estimates in closed form, which gives the same values much faster.

`scores(result)` computes, station by station, the bias, the root mean square and mean absolute errors, the correlation, and the coverage of the 50 % and 90 % predictive intervals for methods that give an error variance. `hydro.scores(result, inverse=np.exp)` computes the KGE' of Kling et al. (2012) used by the article, the KGE of Gupta et al. (2009), its components and the NSE, on discharge after `inverse`, plus the NSE on the interpolated values and the same coverages.

## Layout

The package depends only on numpy, scipy and pandas. The core never imports `korrige.hydro`, which holds `bounding_box`, `TopKriging` and `scores`.

## Examples

`docs/notebooks` holds two Jupyter notebooks, saved with their outputs. Their figures use matplotlib. `pixi run examples` runs them again with nbclient and ipykernel; JupyterLab is not a dependency. The data are public and downloaded once into the pooch cache (`pooch.os_cache("korrige")`).

- `streamflow.ipynb`: corrects a HYDROTEL simulation with gauging stations, on the test data of the optimal interpolation of xhydro (hydrologie/xhydro-testdata). Fit, leave-one-out comparison of methods, correction of all reaches, station weights.
- `temperature_era5.ipynb`: corrects the daily ERA5 temperature (PAVICS, Ouranos) with the stations of Environment and Climate Change Canada (MSC GeoMet API) over southern Québec in 2020. Stations and grid cells as sites, optimal interpolation and Gaussian process, leave-one-out, corrected grid back in xarray.

## Reference tests

- `tests/test_reference_pyhydroclim.py` checks that `OptimalInterpolation` gives the same estimates and variances as `LachanceCloutierInterpolator`, in cross-validation and prediction, and the same R0 and L with the daily centred estimator. It is skipped without pyhydroclim, which is a provate package.
- `tests/test_reference_xhydro.py` compares `OptimalInterpolation` with `xhydro.optimal_interpolation` on the xhydro test data. It is temporary: the optimal interpolation of xhydro is to be deprecated in favour of `korrige`. Run it with `pixi run -e xhydro test-xhydro`; it is skipped without xhydro. With the parameters fitted by xhydro and its haversine distance, `korrige` gives the same discharges in operational mode. The docstring of the file lists the differences found with xhydro 0.9.1 and how the tests work around them.
- `tests/test_rqh_production.py` checks that `korrige` reproduces the R0, L and discharges written by the RQH chain for run 2026-11 (shore Sud, LN24HA), as recomputed on 2026-12-02. It is skipped unless the environment variables `KORRIGE_RQH_RUN` and `KORRIGE_RQH_KITDATA` point to the run and to its configuration files. `tests/rqh_data.py` reads the run.

## Choices and departures from the article

- Kriging with uncertain data. The article writes (K + O) w = k. The code solves the covariance system with +O on the diagonal, or for top-kriging the semivariance system with -O on the diagonal, which is equivalent under sum w = 1. Both forms are checked against each other in the tests.
- Pooled variogram of the optimal interpolation. Station pairs farther apart than the largest distance divided by `hmax_divider` are left out.
- Climatological variogram. The article averages the semivariances per class day by day, then averages the days. The code first averages each pair over its common days, then the pairs of a class, weighted by their number of days.
- Top-kriging. Each catchment is a square of area A centred on its centroid, as in figure 3b of the article. True catchment outlines would better represent nested catchments. The point variogram is fitted by scipy's differential evolution rather than SCE-UA.
- Validation. Only leave-one-out is implemented, not the four subsamples of the article (near, far, smaller and larger stations).

## References

- Gower, J. C. (1971). A general coefficient of similarity and some of its properties. Biometrics 27, 857-871.
- Kling, H., Fuchs, M., Paulin, M. (2012). Runoff conditions in the upper Danube basin under an ensemble of climate change scenarios. Journal of Hydrology 424-425, 264-277.
- Lachance-Cloutier, S., Turcotte, R., Cyr, J.-F. (2017). Combining streamflow observations and hydrologic simulations for the retrospective estimation of daily streamflow for ungauged rivers in southern Quebec (Canada). Journal of Hydrology 550, 294-306. https://doi.org/10.1016/j.jhydrol.2017.05.011
- Skøien, J. O., Merz, R., Blöschl, G. (2006). Top-kriging, geostatistics on stream networks. Hydrology and Earth System Sciences 10, 277-287.
