import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import polars as pl
    import lets_plot as lp

    lp.LetsPlot.setup_html()
    return Path, lp, mo, pl


@app.cell
def _(Path, pl):
    results_dir = Path(__file__).resolve().parents[1] / "results"
    files = sorted(results_dir.glob("scores-*.parquet"))
    scores = pl.concat([pl.read_parquet(f) for f in files]) if files else pl.DataFrame()
    return files, scores


@app.cell
def _(files, mo, pl, scores):
    mo.stop(scores.is_empty(), mo.md("Aucun fichier de scores dans `results/`. Lancer d'abord `pixi run compare`."))
    _n_stations = scores.filter(pl.col("kge_prime").is_not_null()).group_by("shore").agg(pl.col("station").n_unique().alias("n"))
    _per_shore = ", ".join(f"{r} {n}" for r, n in _n_stations.sort("shore").iter_rows())
    mo.md(f"""
    # Comparaison des stratégies d'interpolation en validation croisée

    Chaque station est retirée à tour de rôle et estimée avec les autres, jour par jour. Les scores sont calculés station par station sur le débit spécifique. Les fichiers lus sont {", ".join(f"`{f.name}`" for f in files)}. Stations avec un score, par rive : {_per_shore}. Plateforme : {", ".join(scores["platform"].unique().to_list())}.

    Le KGE' (Kling et al., 2012) est le score de Lachance-Cloutier et al. (2017). Il vaut 1 pour une estimation parfaite. Les stratégies dont le nom contient « erreur », ainsi que SI et HM, utilisent la simulation Hydrotel. Les autres n'utilisent que les observations.
    """)
    return


@app.cell
def _(pl, scores):
    summary = (
        scores.group_by("shore", "method")
        .agg(
            pl.col("kge_prime").median().alias("kge_prime_median"),
            pl.col("kge_prime").quantile(0.25).alias("kge_prime_q1"),
            pl.col("nse_log").median().alias("nse_log_median"),
            pl.col("coverage_90").median().alias("coverage_90_median"),
            pl.col("kge_prime").is_not_null().sum().alias("stations"),
        )
        .sort("shore", "kge_prime_median", descending=[False, True])
    )
    summary.rename({"shore": "rive", "method": "méthode", "kge_prime_median": "KGE' médian", "kge_prime_q1": "KGE' 1er quartile", "nse_log_median": "NSE log médian", "coverage_90_median": "couverture 90 % médiane"})
    return (summary,)


@app.cell
def _(mo, summary):
    _lines = []
    for _shore in summary["shore"].unique().sort():
        _s = summary.filter(summary["shore"] == _shore)
        _best = _s.row(0, named=True)
        _hm = _s.filter(_s["method"] == "HM").row(0, named=True)
        _lines.append(f"- Rive {_shore} : la meilleure stratégie est {_best['method']}, KGE' médian {_best['kge_prime_median']:.3f}. La simulation seule (HM) obtient {_hm['kge_prime_median']:.3f}.")
    mo.md("## Résumé par rive\n\n" + "\n".join(_lines))
    return


@app.cell
def _(lp, pl, scores, summary):
    _order = summary.group_by("method").agg(pl.col("kge_prime_median").mean()).sort("kge_prime_median")["method"].to_list()
    _data = scores.filter(pl.col("kge_prime").is_not_null()).with_columns(pl.col("kge_prime").clip(-1.0, 1.0))
    (
        lp.ggplot(_data, lp.aes(x="method", y="kge_prime"))
        + lp.geom_boxplot(outlier_alpha=0.4)
        + lp.coord_flip()
        + lp.scale_x_discrete(limits=_order)
        + lp.facet_grid(x="shore")
        + lp.labs(x="", y="KGE' par station (borné à −1)", title="KGE' en validation croisée")
        + lp.ggsize(900, 520)
    )
    return


@app.cell
def _(mo):
    reference = mo.ui.dropdown(options=["SI RQH 2026-11", "SI RQH 2026-10", "SI article", "HM", "OK"], value="SI RQH 2026-11", label="Stratégie de référence")
    reference
    return (reference,)


@app.cell
def _(lp, pl, reference, scores):
    _ref = scores.filter(pl.col("method") == reference.value).select("shore", "station", pl.col("kge_prime").alias("ref"))
    paired = scores.join(_ref, on=["shore", "station"]).filter(pl.col("method") != reference.value).with_columns(gain=pl.col("kge_prime") - pl.col("ref")).filter(pl.col("gain").is_not_null())
    _order = paired.group_by("method").agg(pl.col("gain").median()).sort("gain")["method"].to_list()
    (
        lp.ggplot(paired.with_columns(pl.col("gain").clip(-1.0, 1.0)), lp.aes(x="method", y="gain"))
        + lp.geom_hline(yintercept=0, linetype="dashed", color="gray")
        + lp.geom_boxplot(outlier_alpha=0.4)
        + lp.coord_flip()
        + lp.scale_x_discrete(limits=_order)
        + lp.facet_grid(x="shore")
        + lp.labs(x="", y=f"KGE' moins celui de {reference.value}, par station (borné à ±1)", title="Gain apparié par station")
        + lp.ggsize(900, 520)
    )
    return (paired,)


@app.cell
def _(mo, paired, pl, reference):
    _wins = paired.group_by("shore", "method").agg((pl.col("gain") > 0).mean().alias("share"), pl.col("gain").median().alias("gain_median"), pl.len().alias("stations")).sort("shore", "gain_median", descending=[False, True])
    mo.vstack([mo.md(f"Part des stations où chaque stratégie dépasse {reference.value}, et gain médian de KGE'."), _wins.rename({"shore": "rive", "method": "méthode", "share": "part des stations", "gain_median": "gain médian"})])
    return


@app.cell
def _(lp, pl, scores):
    _cov = scores.filter(pl.col("coverage_90").is_not_null()).unpivot(index=["shore", "method", "station"], on=["coverage_50", "coverage_90"], variable_name="level", value_name="coverage").with_columns(pl.col("level").replace({"coverage_50": "50 %", "coverage_90": "90 %"}))
    _nominal = pl.DataFrame({"level": ["50 %", "90 %"], "nominal": [0.5, 0.9]})
    (
        lp.ggplot(_cov, lp.aes(x="method", y="coverage"))
        + lp.geom_hline(lp.aes(yintercept="nominal"), data=_nominal, linetype="dashed", color="gray")
        + lp.geom_boxplot(outlier_alpha=0.4)
        + lp.coord_flip()
        + lp.facet_grid(x="level", y="shore")
        + lp.labs(x="", y="Part des observations dans l'intervalle prédictif", title="Calibration de l'incertitude (trait : niveau nominal)")
        + lp.ggsize(900, 520)
    )
    return


@app.cell
def _(lp, paired, pl):
    _gower = paired.filter(pl.col("method").str.contains("Gower"))
    (
        lp.ggplot(_gower, lp.aes(x="area_station", y="gain"))
        + lp.geom_hline(yintercept=0, linetype="dashed", color="gray")
        + lp.geom_point(alpha=0.6)
        + lp.scale_x_log10()
        + lp.facet_grid(x="method", y="shore")
        + lp.labs(x="Aire drainée de la station (km², échelle log)", y="Gain de KGE'", title="Stratégies de Gower : gain selon la taille du bassin")
        + lp.ggsize(900, 520)
    )
    return


if __name__ == "__main__":
    app.run()
