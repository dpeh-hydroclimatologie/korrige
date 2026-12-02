import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", app_title="Présentation de rainette")


@app.cell(hide_code=True)
def _():
    import warnings

    import marimo as mo
    import numpy as np
    import polars as pl
    import altair as alt

    import rainette
    from rainette import distances, hydro
    from rainette.methods.optimal import ecf

    # Les données des graphiques passent au navigateur en fichiers JSON séparés, hors de la spécification Vega
    from marimo._plugins.ui._impl.charts.altair_transformer import register_transformers

    register_transformers()
    alt.data_transformers.enable("marimo_json")
    INK, MUTED, RULE, ACCENT = "#0b0b0b", "#898781", "#c3c2b7", "#2a78d6"


    @alt.theme.register("rainette", enable=True)
    def _theme():
        return alt.theme.ThemeConfig({
            "config": {
                "locale": {"number": {"decimal": ",", "thousands": " ", "grouping": [3], "currency": ["", " $"]}},
                "view": {"stroke": None},
                "axis": {"gridOpacity": 0.12, "domainColor": RULE, "tickColor": RULE, "labelFontSize": 11, "titleFontSize": 12, "titleFontWeight": "normal"},
                "legend": {"orient": "bottom", "labelLimit": 400, "labelFontSize": 11, "titleFontSize": 11, "titleFontWeight": "normal"},
                "header": {"labelFontSize": 12, "titleFontSize": 12, "titleFontWeight": "normal"},
            }
        })


    def num(value, digits=2):
        return f"{value:.{digits}f}".replace(".", ",")


    def diverging(limit=1.0):
        return alt.Scale(domain=[-limit, 0.0, limit], range=["#e34948", "#f0efec", "#1c5cab"], interpolate="lab")

    return (
        ACCENT,
        INK,
        MUTED,
        RULE,
        alt,
        distances,
        diverging,
        hydro,
        rainette,
        mo,
        np,
        num,
        pl,
        warnings,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # rainette

    rainette interpole des observations vers des sites sans mesure, avec ou sans champ de fond. Cette présentation l'applique au débit journalier des tronçons sans station : il interpole l'erreur d'un modèle hydrologique observée aux stations, ou le débit observé lui-même. Il réunit l'interpolation optimale de la chaîne RQH, dont il reproduit les sorties, et les méthodes de comparaison de Lachance-Cloutier et al. (2017). Une validation croisée commune compare les méthodes.

    Le noyau `rainette` interpole les valeurs qu'il reçoit, et la couche `rainette.hydro` ajoute ce qui dépend des bassins versants. Ici, les valeurs sont le logarithme du débit spécifique, $z = \ln(Q/A)$, où $A$ est l'aire drainée, calculé avant l'appel au paquet. L'écart $d = z^o - z^s = \ln(Q^o/Q^s)$ entre l'observation et la simulation mesure l'erreur du modèle à une station.
    """)
    return


@app.cell(hide_code=True)
def _(rainette, np, pl):
    # Rivière fictive de 500 km le long de l'axe x, avec deux affluents jaugés hors de l'axe
    rng = np.random.default_rng(7)
    n_days = 365
    x_reach = np.arange(0.0, 501.0, 2.0)
    main_x = np.array([20, 60, 95, 130, 175, 210, 250, 300, 340, 380, 420, 470.0])
    trib_x, trib_y, trib_area = np.array([160.0, 290.0]), np.array([15.0, -20.0]), np.array([40.0, 120.0])
    length_scale, error_sd, noise_sd, missing, tributary_correlation = 150.0, 0.35, 0.10, 0.05, 0.5


    def drainage_area(pos):
        return 50.0 + 20.0 * np.asarray(pos)


    def simulation(pos):
        return -3.9 + 0.8 * np.sin(2 * np.pi * np.arange(n_days) / 365.0)[None, :] - 0.0005 * np.asarray(pos)[:, None]


    def attributes(area, elevation, forest):
        # rainette attend une table pandas
        return pl.DataFrame({"log_drainage_area": np.log(area), "mean_elevation_m": elevation, "f_forest": forest}).to_pandas()


    # Erreur du modèle : champ gaussien de corrélation exponentielle le long de la rivière
    _grid = np.concatenate([x_reach, main_x, trib_x])
    _chol = np.linalg.cholesky(error_sd**2 * np.exp(-np.abs(_grid[:, None] - _grid[None]) / length_scale) + 1e-9 * np.eye(len(_grid)))
    _field = _chol @ rng.normal(size=(len(_grid), n_days))
    true_error_reach = _field[: len(x_reach)]
    _error_main = _field[len(x_reach): len(x_reach) + len(main_x)]
    _error_trib = tributary_correlation * _field[-2:] + np.sqrt(1.0 - tributary_correlation**2) * error_sd * rng.normal(size=(2, n_days))
    station_x = np.concatenate([main_x, trib_x])
    _z_bg = simulation(station_x)
    _z_obs = _z_bg + np.vstack([_error_main, _error_trib]) + rng.normal(0, noise_sd, (len(station_x), n_days))
    _z_obs[rng.uniform(size=_z_obs.shape) < missing] = np.nan
    names = [f"S{i + 1}" for i in range(len(station_x))]
    _area = np.concatenate([drainage_area(main_x), trib_area])
    stations = rainette.Sites(
        ids=np.array(names),
        x=station_x,
        y=np.concatenate([np.zeros(len(main_x)), trib_y]),
        area=_area,
        obs=_z_obs,
        background=_z_bg,
        table=attributes(_area, np.concatenate([600 - main_x, [250.0, 280.0]]), np.concatenate([0.8 - 0.0008 * main_x, [0.3, 0.35]])),
    )
    reaches = rainette.Sites(
        ids=np.array([f"T{i:03d}" for i in range(len(x_reach))]),
        x=x_reach,
        y=np.zeros(len(x_reach)),
        area=drainage_area(x_reach),
        background=simulation(x_reach),
        table=attributes(drainage_area(x_reach), 600 - x_reach, 0.8 - 0.0008 * x_reach),
    )
    gower_columns = ("log_drainage_area", "mean_elevation_m", "f_forest")
    order = [names[i] for i in np.argsort(station_x, kind="stable")]
    return (
        error_sd,
        gower_columns,
        length_scale,
        missing,
        n_days,
        names,
        noise_sd,
        order,
        reaches,
        stations,
        trib_area,
        tributary_correlation,
        true_error_reach,
        x_reach,
    )


@app.cell(hide_code=True, expand_output=True)
def _(
    error_sd,
    length_scale,
    missing,
    mo,
    n_days,
    names,
    noise_sd,
    np,
    num,
    pl,
    reaches,
    stations,
    trib_area,
    tributary_correlation,
    x_reach,
):
    mo.vstack([
        mo.md(f"""
    ## Rivière fictive

    La rivière mesure {x_reach[-1]:.0f} km et compte {reaches.n} tronçons, un tous les {x_reach[1] - x_reach[0]:.0f} km. L'aire drainée croît de {reaches.area.min():.0f} km² à la source à {reaches.area.max():.0f} km² à l'embouchure. Les stations S1 à S{stations.n - 2} jaugent la rivière. S13 et S14 jaugent deux affluents de {trib_area[0]:.0f} et {trib_area[1]:.0f} km², situés à {abs(stations.y[-2]):.0f} et {abs(stations.y[-1]):.0f} km de la rivière. La série couvre {n_days} jours.

    L'erreur du modèle suit un champ gaussien d'écart-type {num(error_sd)} le long de la rivière. Sa corrélation entre deux points distants de $h$ km vaut $e^{{-h/{length_scale:.0f}}}$. L'erreur d'un affluent a une corrélation de {num(tributary_correlation, 1)} avec celle de la rivière au même point. La mesure ajoute un bruit d'écart-type {num(noise_sd)}, et {100 * missing:.0f} % des observations manquent, tirées au hasard. L'erreur vraie est connue à chaque tronçon. Elle sert à juger les méthodes ailleurs qu'aux stations.

    Les affluents sont plus bas et moins boisés que la rivière à la même position. La distance de Gower utilise ces attributs.
    """),
        mo.ui.table(
            pl.DataFrame({"station": names, "x (km)": stations.x, "y (km)": stations.y, "aire (km²)": stations.area, "jours observés": np.isfinite(stations.obs).sum(axis=1)})
            .hstack(pl.from_pandas(stations.table.drop(columns="log_drainage_area")))
            .with_columns(pl.col(pl.Float64).round(2)),
            selection=None,
            pagination=False,
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Corrélation entre deux sites

    Soit une station A et un tronçon B, où l'erreur du modèle vaut $d_A$ et $d_B$. La paire suit une loi normale de moyenne nulle, de variance $\sigma^2_b$ à chaque site et de corrélation $\rho$.

    La station mesure $y_A = d_A + \varepsilon$. L'erreur de mesure $\varepsilon$ a une variance $\sigma^2_o$. Sachant $y_A$, l'erreur $d_B$ suit une loi normale de moyenne et de variance

    $$\hat d_B = w\, y_A, \qquad w = \frac{\rho}{1 + \sigma^2_o/\sigma^2_b}, \qquad \operatorname{Var}(d_B \mid y_A) = \sigma^2_b\,(1 - w\rho).$$

    Le poids $w$ est la pente de la régression de $d_B$ sur $y_A$. Il diminue quand la distance entre A et B augmente, parce que $\rho$ diminue, et quand l'erreur de mesure augmente. Dans le nuage de tirages, la droite a pour pente $w$ et le segment couvre 90 % de la loi de $d_B$ sachant la mesure.
    """)
    return


@app.cell(hide_code=True)
def _(ACCENT, MUTED, RULE, alt, error_sd, length_scale, np, pl):


    # Paramètres interactifs
    _distance = alt.param(
        name="distance_ab",
        value=60,
        bind=alt.binding_range(
            min=0, max=400, step=5,
            name="distance entre A et B (km) ",
        ),
    )

    _measure = alt.param(
        name="measure_a",
        value=0.5,
        bind=alt.binding_range(
            min=-1, max=1, step=0.05,
            name="écart mesuré en A ",
        ),
    )

    _ratio = alt.param(
        name="ratio_ab",
        value=0.25,
        bind=alt.binding_range(
            min=0, max=1, step=0.05,
            name="rapport σ²ₒ / σ²_b ",
        ),
    )

    # Équations du modèle
    _L = float(length_scale)
    _S = float(error_sd)

    _rho = alt.param(
        name="rho",
        expr=f"exp(-distance_ab / {_L})",
    )

    _w = alt.param(
        name="weight",
        expr="rho / (1 + ratio_ab)",
    )

    _mean = alt.param(
        name="conditional_mean",
        expr="weight * measure_a",
    )

    _sd = alt.param(
        name="conditional_sd",
        expr=f"{_S} * sqrt(max(0, 1 - weight * rho))",
    )

    # Données invariantes
    _z = np.random.default_rng(3).normal(size=(3, 1500))

    _cloud = pl.DataFrame({
        "z0": _z[0],
        "z1": _z[1],
        "z2": _z[2],
    })

    _grid = pl.DataFrame({
        "v": np.linspace(-1.5, 1.5, 301),
    })

    _single = alt.Data(values=[{"id": 0}])

    _domain = alt.Scale(
        domain=[-1.5, 1.5],
        nice=False,
    )

    _x = alt.X(
        "y_a:Q",
        title="écart mesuré en A, y_A",
        scale=_domain,
    )

    _y = alt.Y(
        "d_b:Q",
        title="erreur du modèle en B, d_B",
        scale=_domain,
    )

    # Distribution conjointe
    _points = (
        alt.Chart(_cloud)
        .transform_calculate(
            y_a=f"{_S} * (datum.z0 + sqrt(ratio_ab) * datum.z2)",
            d_b=f"{_S} * (rho * datum.z0 + sqrt(max(0, 1 - rho*rho)) * datum.z1)",
        )
        .mark_circle(
            color=MUTED,
            opacity=0.25,
            size=5,
            clip=True,
        )
        .encode(x=_x, y=_y)
    )

    _regression = (
        alt.Chart(_grid)
        .transform_calculate(
            y_a="datum.v",
            d_b="weight * datum.v",
        )
        .mark_line(
            color=ACCENT,
            strokeWidth=1,
            clip=True,
        )
        .encode(x=_x, y=_y)
    )

    _vertical = (
        alt.Chart(_single)
        .transform_calculate(y_a="measure_a")
        .mark_rule(
            color=RULE,
            strokeWidth=0.6,
            clip=True,
        )
        .encode(x=_x)
    )

    _band = (
        alt.Chart(_single)
        .transform_calculate(
            y_a="measure_a",
            low="conditional_mean - 1.645 * conditional_sd",
            high="conditional_mean + 1.645 * conditional_sd",
        )
        .mark_rule(
            color=ACCENT,
            strokeWidth=2.5,
            clip=True,
        )
        .encode(
            x=_x,
            y=alt.Y(
                "low:Q",
                scale=_domain,
                title="erreur du modèle en B, d_B",
            ),
            y2="high:Q",
        )
    )

    _point = (
        alt.Chart(_single)
        .transform_calculate(
            y_a="measure_a",
            d_b="conditional_mean",
        )
        .mark_circle(
            color=ACCENT,
            size=50,
            clip=True,
        )
        .encode(x=_x, y=_y)
    )

    _joint = alt.layer(
        _points,
        _regression,
        _vertical,
        _band,
        _point,
    ).properties(
        width=390,
        height=300,
    )

    # Distributions marginale et conditionnelle
    _laws = ["avant la mesure", "après la mesure"]

    _density = pl.DataFrame({
        "d_b": np.tile(
            np.linspace(-1.5, 1.5, 301), 2
        ),
        "law": np.repeat(_laws, 301),
    })

    _color = alt.Color(
        "law:N",
        title=None,
        scale=alt.Scale(
            domain=_laws,
            range=[MUTED, ACCENT],
        ),
        legend=alt.Legend(
            orient="top-left",
            columns=1,
            symbolType="stroke",
        ),
    )

    _curves = (
        alt.Chart(_density)
        .transform_calculate(
            m="datum.law == 'avant la mesure' ? 0 : conditional_mean",
            s=f"datum.law == 'avant la mesure' ? {_S} : conditional_sd",
        )
        .transform_filter("datum.s > 0")
        .transform_calculate(
            density=(
                "exp(-0.5 * pow((datum.d_b - datum.m) / datum.s, 2))"
                " / (datum.s * sqrt(2 * PI))"
            ),
        )
        .mark_line(
            strokeWidth=1,
            clip=True,
        )
        .encode(
            x=alt.X(
                "density:Q",
                title="densité de d_B",
            ),
            y=alt.Y(
                "d_b:Q",
                scale=_domain,
                axis=None,
            ),
            color=_color,
            order="d_b:Q",
        )
    )

    # Cas dégénéré : masse de Dirac, pas de densité gaussienne
    _dirac = (
        alt.Chart(_single)
        .transform_filter("conditional_sd == 0")
        .transform_calculate(
            d_b="conditional_mean",
            law="'après la mesure'",
        )
        .mark_rule(
            strokeWidth=2,
            strokeDash=[4, 3],
        )
        .encode(
            y=alt.Y(
                "d_b:Q",
                scale=_domain,
                axis=None,
            ),
            color=_color,
            tooltip=alt.value(
                "Variance nulle : masse de Dirac"
            ),
        )
    )

    _law = alt.layer(
        _curves,
        _dirac,
    ).properties(
        width=260,
        height=300,
    )

    # Texte dynamique utilisant les mêmes paramètres
    _summary = (
        alt.Chart(_single)
        .transform_calculate(
            line1=(
                f"'Avec la portée de la rivière fictive, {_L:.0f} km, ρ vaut '"
                " + format(rho, '.3f')"
                " + ' à ' + format(distance_ab, '.0f')"
                " + ' km et w vaut ' + format(weight, '.3f') + '.'"
            ),
            line2=(
                "'Pour un écart de ' + format(measure_a, '.3f')"
                " + ' mesuré en A, l’erreur estimée en B vaut '"
                " + format(conditional_mean, '.3f') + ','"
            ),
            line3=(
                "'avec un écart-type de '"
                " + format(conditional_sd, '.3f')"
                f" + ' au lieu de {_S:.3f}.'"
            ),
        )
        .transform_fold(
            ["line1", "line2", "line3"],
            as_=["line", "content"],
        )
        .mark_text(
            align="left",
            baseline="middle",
            fontSize=12,
        )
        .encode(
            x=alt.value(0),
            y=alt.Y(
                "line:O",
                sort=["line1", "line2", "line3"],
                axis=None,
            ),
            text="content:N",
        )
        .properties(
            width=650,
            height=54,
        )
    )

    # Composition
    _chart = (
        alt.vconcat(
            alt.hconcat(
                _joint,
                _law,
                spacing=12,
            ).resolve_scale(y="independent"),
            _summary,
            spacing=12,
        )
        .add_params(
            _distance,
            _measure,
            _ratio,
            _rho,
            _w,
            _mean,
            _sd,
        )
        .configure_view(stroke=None)
        .configure_axis(
            grid=True,
            gridOpacity=0.12,
            labelFontSize=11,
            titleFontSize=12,
            titleFontWeight="normal",
        )
    )

    _chart.to_dict(validate=True)
    _chart
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Interpolation optimale sur la rivière

    Le même calcul s'applique à toutes les stations. La loi normale compte une dimension par site, et l'interpolation optimale la conditionne chaque jour sur les écarts observés. Avec $o$ les stations observées, $e$ les tronçons et $r = \sigma^2_o/\sigma^2_b$, les poids, l'erreur estimée et sa variance valent

    $$W = \rho_{eo}\,(\rho_{oo} + r I)^{-1}, \qquad \hat d_e = W y_o, \qquad \operatorname{Var}(d_e \mid y_o) = \sigma^2_b\,\operatorname{diag}(\rho_{ee} - W \rho_{oe}).$$

    ### Corrélation entre stations

    Les tronçons n'ont pas d'observation. On ne peut donc pas estimer la corrélation de chaque paire de sites. On suppose qu'elle dépend seulement de la distance $h$ entre les deux sites, par une fonction $\rho(h)$ de portée $L$. rainette propose deux formes.

    - SOAR, la forme de l'article, $\rho(h) = (1 + h/L)\,e^{-h/L}$.
    - Exponentielle, la forme de la chaîne RQH, $\rho(h) = e^{-h/L}$.

    La distance est un argument de la méthode.

    - La distance entre centroïdes est celle de l'article.
    - La distance boîte-bornante de la chaîne RQH représente chaque bassin par un carré de côté $\sqrt{A}$. Deux bassins d'aires très différentes sont éloignés même si leurs centroïdes sont proches.
    - La distance de Gower compare l'aire, l'altitude et la part de forêt des bassins. Chaque différence est divisée par l'étendue de la variable entre stations. La distance vaut entre 0 et 1.
    - La somme additionne la distance entre centroïdes $h_e$ et la distance de Gower $h_g$, divisées par leurs médianes entre stations, $s_e$ et $s_g$. Avec la forme exponentielle, la corrélation de la somme est le produit des corrélations des deux distances, $e^{-(h_e/s_e + h_g/s_g)/L} = e^{-h_e/(s_e L)}\,e^{-h_g/(s_g L)}$.

    La matrice de corrélation doit être définie positive. Les deux formes le garantissent avec la distance entre centroïdes. Avec les trois autres distances, seule la forme exponentielle le garantit.

    Les écarts observés contiennent l'erreur de mesure. La corrélation supposée entre les écarts de deux stations distinctes vaut donc $\rho(h)/(1 + r)$. La corrélation empirique est calculée sur les jours communs à chaque paire de stations.

    Dans le nuage, chaque point donne la corrélation empirique d'une paire de stations selon leur distance. La courbe donne la corrélation supposée. Les distances et la portée sont divisées par la distance médiane entre stations, ce qui donne la même échelle aux quatre distances. Les cartes rangent les stations de l'amont vers l'aval. Le survol d'un point ou d'une case fait ressortir la même paire dans le nuage et dans les deux cartes.
    """)
    return


@app.cell
def _(distances, gower_columns, stations):
    # Les étendues de Gower et les médianes de la somme se calculent une fois, sur les stations
    gower = distances.gower(distances.gower_ranges(stations.table, gower_columns))
    combined = distances.weighted_sum([distances.euclidean, gower], [distances.median_distance(distances.euclidean, stations), distances.median_distance(gower, stations)])
    distance_options = {"centroïdes": distances.euclidean, "boîte-bornante": hydro.bounding_box, "Gower": gower, "somme, centroïdes et Gower": combined}
    return combined, distance_options


@app.cell(hide_code=True)
def _(distance_options, distances, rainette, np, stations, warnings):
    # Distances entre stations divisées par leur médiane, pour que la portée ait la même échelle avec toutes les distances
    distance_keys = {"centroïdes": "h_c", "boîte-bornante": "h_b", "Gower": "h_g", "somme, centroïdes et Gower": "h_s"}
    scaled_distance = {k: distance_options[k](stations, stations) / distances.median_distance(distance_options[k], stations) for k in distance_keys}
    fitted_scaled_range = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _k, _f in distance_options.items():
            for _form in ("soar", "exponential"):
                _l = rainette.OptimalInterpolation(distance=_f, ecf_form=_form).fit(stations).ecf_params_["l"]
                fitted_scaled_range[(_k, _form)] = _l / distances.median_distance(_f, stations)

    # Corrélation empirique des écarts, sur les jours communs à chaque paire de stations
    _dep = stations.departures()
    empirical = np.eye(stations.n)
    for _i in range(stations.n):
        for _j in range(_i + 1, stations.n):
            _ok = np.isfinite(_dep[_i]) & np.isfinite(_dep[_j])
            empirical[_i, _j] = empirical[_j, _i] = np.corrcoef(_dep[_i, _ok], _dep[_j, _ok])[0, 1]
    return distance_keys, empirical, fitted_scaled_range, scaled_distance


@app.cell(hide_code=True)
def _(
    ACCENT,
    INK,
    MUTED,
    alt,
    distance_keys,
    diverging,
    empirical,
    fitted_scaled_range,
    names,
    np,
    order,
    pl,
    scaled_distance,
    stations,
):
    _n = stations.n
    _key = np.array([[names[a] if a == b else f"{names[min(a, b)]} et {names[max(a, b)]}" for b in range(_n)] for a in range(_n)])
    _cells = pl.DataFrame({
        "row": np.repeat(names, _n),
        "col": np.tile(names, _n),
        "pair": _key.ravel(),
        "same": np.eye(_n, dtype=bool).ravel(),
        "empirical": empirical.ravel().round(4),
        **{c: scaled_distance[k].ravel().round(4) for k, c in distance_keys.items()},
    })
    _pairs = _cells.filter(pl.col("row") < pl.col("col"), ~pl.col("same")).unique("pair")
    _curve = pl.DataFrame({"hn": np.linspace(0.0, float(max(d.max() for d in scaled_distance.values())), 200).round(4)})

    _form = alt.param(name="form", value="exponentielle", bind=alt.binding_radio(options=["SOAR", "exponentielle"], name="forme de ρ "))
    _dist = alt.param(name="dist", value="centroïdes", bind=alt.binding_select(options=list(distance_keys), name="distance "))
    _range = alt.param(name="range_l", value=round(fitted_scaled_range[("centroïdes", "exponential")], 2), bind=alt.binding_range(min=0.05, max=3, step=0.01, name="portée L, en distances médianes "))
    _ratio = alt.param(name="ratio_r", value=0.25, bind=alt.binding_range(min=0, max=1, step=0.05, name="rapport r = σ²ₒ / σ²_b "))
    _h_expr = " : ".join(f"dist == '{k}' ? datum.{c}" for k, c in list(distance_keys.items())[:-1]) + f" : datum.{list(distance_keys.values())[-1]}"
    _rho = "(form == 'SOAR' ? (1 + datum.h / range_l) * exp(-datum.h / range_l) : exp(-datum.h / range_l))"
    _fit_expr = " : ".join(f"dist == '{k}' && form == '{'SOAR' if f == 'soar' else 'exponentielle'}' ? {v:.3f}" for (k, f), v in fitted_scaled_range.items()) + " : 0"
    _hover = alt.selection_point(fields=["pair"], on="pointerover", clear="pointerout", empty=False)
    _series = alt.Color("series:N", title=None, scale=alt.Scale(domain=["corrélation empirique d’une paire", "corrélation supposée, ρ(h)/(1 + r)"], range=[MUTED, ACCENT]))
    _x = alt.X("h:Q", title="distance h entre deux stations, divisée par la distance médiane")
    _ylim = [min(0.0, float(_pairs["empirical"].min())), 1.0]

    def _y(field):
        return alt.Y(field, title="corrélation des écarts", scale=alt.Scale(domain=_ylim))

    _scatter = alt.layer(
        alt.Chart(_curve)
        .transform_calculate(h="datum.hn", series="'corrélation supposée, ρ(h)/(1 + r)'")
        .transform_calculate(assumed=f"{_rho} / (1 + ratio_r)")
        .mark_line(strokeWidth=2)
        .encode(_x, _y("assumed:Q"), _series),
        alt.Chart(_pairs)
        .transform_calculate(h=_h_expr, series="'corrélation empirique d’une paire'")
        .transform_calculate(assumed=f"{_rho} / (1 + ratio_r)")
        .mark_circle(opacity=0.8, stroke=INK)
        .encode(
            _x,
            _y("empirical:Q"),
            _series,
            size=alt.condition(_hover, alt.value(180), alt.value(45)),
            strokeWidth=alt.condition(_hover, alt.value(2), alt.value(0)),
            tooltip=[alt.Tooltip("pair:N", title="paire"), alt.Tooltip("h:Q", title="distance", format=".2f"), alt.Tooltip("empirical:Q", title="corrélation empirique", format=".2f"), alt.Tooltip("assumed:Q", title="corrélation supposée", format=".2f")],
        )
        .add_params(_hover),
    ).properties(width=640, height=240)

    def _map(field, title):
        return (
            alt.Chart(_cells, title=title)
            .transform_calculate(h=_h_expr)
            .transform_calculate(assumed=f"datum.same ? 1 : {_rho} / (1 + ratio_r)")
            .mark_rect(stroke=INK)
            .encode(
                x=alt.X("col:N", sort=order, title=None),
                y=alt.Y("row:N", sort=order, title=None),
                color=alt.Color(f"{field}:Q", scale=diverging(1.0), title="corrélation des écarts"),
                strokeWidth=alt.condition(_hover, alt.value(2), alt.value(0)),
                tooltip=[alt.Tooltip("pair:N", title="paire"), alt.Tooltip(f"{field}:Q", title=title, format=".2f")],
            )
            .add_params(_hover)
            .properties(width=290, height=290)
        )

    _summary = (
        alt.Chart(_cells)
        .transform_filter("!datum.same")
        .transform_calculate(h=_h_expr)
        .transform_calculate(sq=f"pow({_rho} / (1 + ratio_r) - datum.empirical, 2)")
        .transform_aggregate(mean_sq="mean(sq)")
        .transform_calculate(
            line1=f"'Pour cette forme et cette distance, fit estime une portée de ' + format({_fit_expr}, '.2f') + ' distance médiane.'",
            line2="'Avec L = ' + format(range_l, '.2f') + ' et r = ' + format(ratio_r, '.2f') + ', l’écart quadratique moyen entre la corrélation supposée et la corrélation empirique vaut ' + format(sqrt(datum.mean_sq), '.3f') + '.'",
        )
        .transform_fold(["line1", "line2"], as_=["line", "content"])
        .mark_text(align="left", baseline="middle", fontSize=12)
        .encode(x=alt.value(0), y=alt.Y("line:O", axis=None), text="content:N")
        .properties(width=640, height=40)
    )
    (
        alt.vconcat(_scatter, alt.hconcat(_map("assumed", "corrélation supposée"), _map("empirical", "corrélation empirique")), _summary, spacing=20)
        .add_params(_form, _dist, _range, _ratio)
        .resolve_scale(color="independent")
    )
    return


@app.cell(hide_code=True)
def _(
    rainette,
    names,
    np,
    pl,
    reaches,
    stations,
    true_error_reach,
    warnings,
    x_reach,
):
    # Interpolation optimale de la chaîne RQH, ajustée sur les stations, calculée pour chaque combinaison du formulaire
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _base = rainette.OptimalInterpolation(ecf_form="exponential").fit(stations)
    weights_setup = {"l": _base.ecf_params_["l"], "sigma_b": _base.sigma2_b_ ** 0.5, "ratio": _base.ratio_var_bg}
    _dep = stations.departures()
    full_days = np.flatnonzero(np.isfinite(_dep).all(axis=0))
    _w_rows, _v_rows = [], []
    for _constraint in ("simple", "ordinary"):
        for _k in (0, 3, 5):
            _m = rainette.OptimalInterpolation(ecf_form="exponential", ecf_params={"r0": 1.0, "l": weights_setup["l"]}, constraint=_constraint, n_neighbours=_k or None).fit(stations)
            for _removed in ["aucune", *names]:
                _config = f"{_constraint}|{_k}|{_removed}"
                _w, _v = _m.weights(stations, reaches, valid=np.array(names) != _removed)
                _r, _s = np.nonzero(np.abs(_w) > 1e-4)
                _w_rows.append(pl.DataFrame({"config": _config, "reach": reaches.ids[_r], "x": x_reach[_r], "station": np.array(names)[_s], "weight": _w[_r, _s].round(4)}))
                _v_rows.append(pl.DataFrame({"key": [f"{_config}|{r}" for r in reaches.ids], "sd": np.sqrt(np.clip(_v, 0, None)).round(4)}))
    weight_table = pl.concat(_w_rows)
    sd_table = pl.concat(_v_rows)
    departure_table = pl.DataFrame({
        "key": [f"{s}|{k + 1}" for s in names for k in range(len(full_days))],
        "station": np.repeat(names, len(full_days)),
        "x": np.repeat(stations.x, len(full_days)),
        "k": np.tile(np.arange(1, len(full_days) + 1), stations.n),
        "y": _dep[:, full_days].ravel().round(4),
    })
    truth_table = pl.DataFrame({"key": [f"{r}|{k + 1}" for r in reaches.ids for k in range(len(full_days))], "truth": true_error_reach[:, full_days].ravel().round(4)})
    del _m
    return (
        departure_table,
        full_days,
        sd_table,
        truth_table,
        weight_table,
        weights_setup,
    )


@app.cell(hide_code=True)
def _(full_days, mo, num, weights_setup):
    mo.md(f"""
    ### Poids

    Les poids dépendent des stations observées. La forme simple suppose que l'erreur a une moyenne nulle. Loin des stations, les poids tendent vers 0 et l'estimation revient à la simulation. La forme ordinaire impose une somme des poids égale à 1. Elle estime la moyenne locale de l'erreur et la garde loin des stations. L'argument `n_neighbours` limite le calcul aux stations observées les plus proches de chaque tronçon.

    Cette partie et la suivante utilisent la configuration de la chaîne RQH, avec la forme exponentielle, la distance entre centroïdes, L = {num(weights_setup['l'], 0)} km estimée par `fit` et r = {num(weights_setup['ratio'])}. `fit` estime σ_b = {num(weights_setup['sigma_b'], 3)}. Le curseur des jours parcourt les {len(full_days)} jours où les 14 stations sont observées. Un clic sur un tronçon de la carte des poids détaille son estimation.

    ### Correction et incertitude

    L'erreur estimée à un tronçon est la somme des écarts observés, pondérés par les poids. `predict` l'ajoute à la simulation du tronçon. La bande couvre 90 % de la loi de l'erreur sachant les observations. Le survol du graphique de correction donne les valeurs du tronçon le plus proche.
    """)
    return


@app.cell(hide_code=True, expand_output=True)
def _(
    ACCENT,
    INK,
    MUTED,
    alt,
    departure_table,
    diverging,
    full_days,
    names,
    order,
    sd_table,
    truth_table,
    weight_table,
    x_reach,
):
    _day = alt.param(name="day_k", value=20, bind=alt.binding_range(min=1, max=len(full_days), step=1, name="jour, parmi les jours complets "))
    _removed = alt.param(name="removed", value="aucune", bind=alt.binding_select(options=["aucune", *names], name="station retirée "))
    _constraint = alt.param(name="constraint", value="simple", bind=alt.binding_radio(options=["simple", "ordinary"], labels=["simple", "ordinaire"], name="contrainte "))
    _neighbours = alt.param(name="neighbours", value=0, bind=alt.binding_select(options=[0, 3, 5], labels=["toutes les stations", "3 stations voisines", "5 stations voisines"], name="voisinage "))
    _config = "constraint + '|' + neighbours + '|' + removed"
    _day_number = "[" + ",".join(str(d + 1) for d in full_days) + "][day_k - 1]"
    _pick = alt.selection_point(fields=["reach"], name="reach_pick", on="click", value=[{"reach": "T100"}], clear=False)
    _near = alt.selection_point(fields=["x"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    _half = float(x_reach[1] - x_reach[0]) / 2
    _xscale = alt.Scale(domain=[float(x_reach[0]) - _half, float(x_reach[-1]) + _half], nice=False)
    _lookup_y = alt.LookupData(departure_table.select("key", "y"), key="key", fields=["y"])

    def _weights():
        return alt.Chart(weight_table).transform_filter(f"datum.config == {_config}")

    _map = (
        _weights()
        .transform_calculate(x0=f"datum.x - {_half}", x1=f"datum.x + {_half}")
        .mark_rect()
        .encode(
            x=alt.X("x0:Q", title="position du tronçon le long de la rivière (km)", scale=_xscale),
            x2="x1:Q",
            y=alt.Y("station:N", sort=order, title=None, scale=alt.Scale(domain=order)),
            color=alt.Color("weight:Q", scale=diverging(1.0), title="poids"),
            opacity=alt.condition(_pick, alt.value(1.0), alt.value(0.35)),
            tooltip=[alt.Tooltip("reach:N", title="tronçon"), alt.Tooltip("x:Q", title="position (km)", format=".0f"), alt.Tooltip("station:N"), alt.Tooltip("weight:Q", title="poids", format=".3f")],
        )
        .add_params(_pick)
        .properties(width=640, height=280)
    )
    _contrib_x = alt.X("contribution:Q", title="contribution au tronçon choisi, poids × écart observé")
    _contrib = (
        _weights()
        .transform_filter(_pick)
        .transform_calculate(key="datum.station + '|' + day_k")
        .transform_lookup(lookup="key", from_=_lookup_y)
        .transform_calculate(contribution="datum.weight * datum.y")
        .mark_bar(color=ACCENT, height=12)
        .encode(
            _contrib_x,
            alt.Y("station:N", sort=order, title=None, scale=alt.Scale(domain=order)),
            tooltip=[alt.Tooltip("station:N"), alt.Tooltip("weight:Q", title="poids", format=".3f"), alt.Tooltip("y:Q", title="écart observé", format=".3f"), alt.Tooltip("contribution:Q", format=".3f")],
        )
        .properties(width=640, height=240)
    )
    _contrib_text = (
        _weights()
        .transform_filter(_pick)
        .transform_calculate(key="datum.station + '|' + day_k")
        .transform_lookup(lookup="key", from_=_lookup_y)
        .transform_calculate(contribution="datum.weight * datum.y")
        .transform_aggregate(estimate="sum(contribution)", weight_sum="sum(weight)", groupby=["reach", "x"])
        .transform_calculate(content=f"'Jour ' + {_day_number} + '. Au tronçon ' + datum.reach + ', à ' + format(datum.x, '.0f') + ' km, la somme des poids vaut ' + format(datum.weight_sum, '.2f') + ' et l’erreur estimée vaut ' + format(datum.estimate, '.3f') + '. C’est la somme des contributions des stations.'")
        .mark_text(align="left", fontSize=12)
        .encode(x=alt.value(0), y=alt.value(10), text="content:N")
        .properties(width=640, height=20)
    )
    _estimates = (
        _weights()
        .transform_calculate(key="datum.station + '|' + day_k")
        .transform_lookup(lookup="key", from_=_lookup_y)
        .transform_calculate(contribution="datum.weight * datum.y")
        .transform_aggregate(estimate="sum(contribution)", groupby=["reach", "x"])
        .transform_calculate(truth_key="datum.reach + '|' + day_k", sd_key=f"{_config} + '|' + datum.reach")
        .transform_lookup(lookup="truth_key", from_=alt.LookupData(truth_table, key="key", fields=["truth"]))
        .transform_lookup(lookup="sd_key", from_=alt.LookupData(sd_table, key="key", fields=["sd"]))
        .transform_calculate(low="datum.estimate - 1.645 * datum.sd", high="datum.estimate + 1.645 * datum.sd")
    )
    _x = alt.X("x:Q", title="position le long de la rivière (km)", scale=_xscale)
    _ytitle = "erreur du modèle, ln(Qᵒ/Qˢ)"
    _curves = ["erreur estimée", "erreur vraie"]
    _correction = alt.layer(
        _estimates.mark_area(color=ACCENT, opacity=0.15).encode(_x, alt.Y("low:Q", title=_ytitle), alt.Y2("high:Q")),
        _estimates.transform_fold(["estimate", "truth"], as_=["curve", "d"])
        .transform_calculate(curve="datum.curve == 'estimate' ? 'erreur estimée' : 'erreur vraie'")
        .mark_line(strokeWidth=2)
        .encode(_x, alt.Y("d:Q", title=_ytitle), alt.Color("curve:N", title=None, scale=alt.Scale(domain=_curves, range=[ACCENT, INK]))),
        _estimates.mark_rule(color=MUTED).encode(_x).transform_filter(_near),
        _estimates.mark_point(opacity=0)
        .encode(_x, alt.Y("estimate:Q"), tooltip=[alt.Tooltip("reach:N", title="tronçon"), alt.Tooltip("x:Q", title="position (km)", format=".0f"), alt.Tooltip("estimate:Q", title="erreur estimée", format=".3f"), alt.Tooltip("sd:Q", title="écart-type", format=".3f"), alt.Tooltip("truth:Q", title="erreur vraie", format=".3f")])
        .add_params(_near),
        alt.Chart(departure_table)
        .transform_filter("datum.k == day_k")
        .transform_calculate(status="datum.station == removed ? 'station retirée' : 'station utilisée'")
        .mark_point(filled=True, size=80, stroke=INK, strokeWidth=1.5)
        .encode(_x, alt.Y("y:Q", title=_ytitle), alt.Fill("status:N", title=None, scale=alt.Scale(domain=["station utilisée", "station retirée"], range=[INK, "white"])), tooltip=[alt.Tooltip("station:N"), alt.Tooltip("y:Q", title="écart observé", format=".3f")]),
    ).properties(width=640, height=320)
    _correction_text = (
        _estimates.transform_calculate(sq_est="pow(datum.estimate - datum.truth, 2)", sq_bg="pow(datum.truth, 2)")
        .transform_aggregate(rmse="mean(sq_est)", rmse_bg="mean(sq_bg)", sd_min="min(sd)", sd_max="max(sd)")
        .transform_calculate(
            line1="'L’écart-type de l’erreur estimée va de ' + format(datum.sd_min, '.3f') + ' à ' + format(datum.sd_max, '.3f') + ' selon le tronçon.'",
            line2="'L’écart quadratique moyen entre l’erreur estimée et l’erreur vraie vaut ' + format(sqrt(datum.rmse), '.3f') + ', contre ' + format(sqrt(datum.rmse_bg), '.3f') + ' sans correction.'",
        )
        .transform_fold(["line1", "line2"], as_=["line", "content"])
        .mark_text(align="left", baseline="middle", fontSize=12)
        .encode(x=alt.value(0), y=alt.Y("line:O", axis=None), text="content:N")
        .properties(width=640, height=40)
    )
    (
        alt.vconcat(_map, _contrib, _contrib_text, _correction, _correction_text, spacing=18)
        .add_params(_day, _removed, _constraint, _neighbours)
        .resolve_scale(color="independent")
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Autres méthodes

    Chaque méthode estime $z$ à un tronçon $e$ par une somme pondérée des stations, $\hat z_e = m_e + \sum_i w_i (z_i - m_i)$. L'argument `field` fixe $m$.

    - `field="value"` interpole $z$ observé, avec $m = 0$, sans le modèle hydrologique. Les méthodes de comparaison de l'article fonctionnent ainsi.
    - `field="departure"` interpole l'erreur du modèle, avec $m$ égal à la simulation.

    Le paquet contient cinq méthodes. Quatre sont dans le noyau, et le top-kriging, qui dépend de l'aire des bassins, est dans `rainette.hydro`.

    - `Background` (HM dans l'article) rend la simulation, avec des poids nuls. Il sert de référence.
    - `NearestNeighbours` (3NN, équation 5) fait la moyenne des $n$ stations observées les plus proches, avec des poids $1/n$, ou $1/h^p$ si `weighting="inverse_distance"`.
    - `OrdinaryKriging` (OK, équations 6 à 12) résout le système de la forme ordinaire sur les 5 stations voisines. Sa covariance vient du variogramme $\gamma(h) = c + a\,(1 - e^{-h/b})$, ajusté sur tous les jours après division de chaque jour par sa variance. L'erreur de mesure vaut 0,01, comme dans l'article.
    - `hydro.TopKriging` (TK, équations 13 et 14) résout le même système. La covariance entre deux bassins intègre un variogramme ponctuel sur leurs surfaces, si bien que deux bassins emboîtés sont plus corrélés que deux bassins voisins à la même distance. Chaque bassin est un carré d'aire $A$ centré sur son centroïde.
    - `OptimalInterpolation` (SI, équations 15 à 18) fait le calcul de la section précédente.

    Chaque méthode reçoit une distance à sa construction. La distance est une fonction `distance(a, b)` qui rend la matrice numpy entre deux ensembles de sites. `DistanceMatrix(matrice, identifiants)` accepte une matrice précalculée, par exemple avec scipy, nuee ou un calcul le long du réseau.
    """)
    return


@app.cell
def _(combined, hydro, rainette):
    def strategies():
        return [
            rainette.Background(label="HM"),
            rainette.NearestNeighbours(3, label="3NN"),
            rainette.OrdinaryKriging(5, label="OK"),
            hydro.TopKriging(5, label="TK"),
            rainette.OptimalInterpolation(label="SI article"),
            rainette.OptimalInterpolation(distance=hydro.bounding_box, ecf_form="exponential", ratio_var_bg=0.15, r0_bounds=(0.4, 0.95), l_bounds=(20.0, 1000.0), hmax_divider=3.0, label="SI RQH 2026-10"),
            rainette.OrdinaryKriging(5, field="departure", constraint="simple", label="OK erreur simple"),
            rainette.OptimalInterpolation(distance=combined, ecf_form="exponential", label="SI distance et Gower"),
        ]

    return (strategies,)


@app.cell
def _(rainette, mo, reaches, stations, strategies, warnings):
    # La validation croisée prend environ une minute. Le cache sur disque la rend immédiate aux ouvertures suivantes, tant que le code et les données ne changent pas.
    shown_methods = ["3NN", "OK", "TK", "SI RQH 2026-10"]
    def _summary(m):
        if getattr(m, "ecf_params_", None):
            return f"R₀ = {m.ecf_params_['r0']:.2f}, L = {m.ecf_params_['l']:.3g}, σ_b = {m.sigma2_b_ ** 0.5:.3f}"
        for attribute in ("variogram_", "point_variogram_"):
            if getattr(m, attribute, None):
                return ", ".join(f"{k} = {v:.3g}" for k, v in getattr(m, attribute).items())
        return "aucun"


    def _validate():
        fitted = strategies()
        return (
            {m.name: rainette.leave_one_out(m, stations) for m in fitted},
            {m.name: m.predict(stations, reaches).value for m in fitted},
            {m.name: _summary(m) for m in fitted},
            {m.name: m.weights(stations, reaches)[0] for m in fitted if m.name in shown_methods},
        )


    # Les méthodes ajustées contiennent des fonctions locales que le cache ne sait pas enregistrer. Le cache garde seulement les résultats.
    with mo.persistent_cache(name="validation"):
        with mo.status.spinner(title="Ajustement et validation croisée des méthodes"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loo, reach_z, fitted_params, shown_weights = _validate()
    return fitted_params, loo, reach_z, shown_methods, shown_weights


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    Les cartes donnent les poids de quatre méthodes, un jour où toutes les stations sont observées. Le survol d'une case fait ressortir la même station dans les quatre cartes.
    """)
    return


@app.cell(hide_code=True)
def _(
    alt,
    diverging,
    names,
    np,
    order,
    pl,
    reaches,
    shown_methods,
    shown_weights,
    stations,
    x_reach,
):
    # Une seule colonne par champ affiché, arrondie, pour garder la sortie légère
    _half = float(x_reach[1] - x_reach[0]) / 2
    _all = pl.concat([
        pl.DataFrame({"method": k, "x": np.repeat(x_reach, stations.n), "station": np.tile(names, reaches.n), "weight": w.ravel()})
        for k, w in shown_weights.items()
    ]).with_columns(pl.col("weight").round(4))
    _station = alt.selection_point(fields=["station"], on="pointerover", clear="pointerout")
    (
        alt.Chart(_all)
        .transform_calculate(x0=f"datum.x - {_half}", x1=f"datum.x + {_half}")
        .mark_rect()
        .encode(
            x=alt.X("x0:Q", title="position du tronçon (km)", scale=alt.Scale(domain=[float(x_reach[0]) - _half, float(x_reach[-1]) + _half], nice=False)),
            x2="x1:Q",
            y=alt.Y("station:N", sort=order, title=None),
            color=alt.Color("weight:Q", scale=diverging(float(_all["weight"].abs().max())), title="poids"),
            opacity=alt.condition(_station, alt.value(1.0), alt.value(0.25)),
            tooltip=[alt.Tooltip("method:N", title="méthode"), alt.Tooltip("x:Q", title="position (km)", format=".0f"), alt.Tooltip("station:N"), alt.Tooltip("weight:Q", title="poids", format=".3f")],
        )
        .add_params(_station)
        .properties(width=300, height=200)
        .facet(facet=alt.Facet("method:N", sort=shown_methods, title=None), columns=2)
    )
    return


@app.cell(hide_code=True)
def _(mo, num, shown_weights):
    _lowest = min(shown_weights, key=lambda k: shown_weights[k].min())
    mo.md(f"Une station cachée derrière une station plus proche peut recevoir un poids négatif. Le poids le plus faible vaut {num(shown_weights[_lowest].min())}, pour {_lowest}.")
    return


@app.cell(hide_code=True)
def _(
    fitted_params,
    hydro,
    loo,
    mo,
    np,
    num,
    pl,
    reach_z,
    reaches,
    true_error_reach,
):
    _truth = reaches.background + true_error_reach
    _rows = []
    for _name, _result in loo.items():
        _s = pl.from_pandas(hydro.scores(_result, inverse=np.exp, min_days=100))
        _rows.append({
            "méthode": _name,
            "KGE' médian": _s["kge_prime"].median(),
            "NSE log médian": _s["nse_transformed"].median(),
            "couverture 90 % médiane": _s["coverage_90"].median(),
            "écart quadratique aux tronçons": float(np.sqrt(np.nanmean((reach_z[_name] - _truth) ** 2))),
            "paramètres estimés par fit": fitted_params[_name],
        })
    _validation = pl.DataFrame(_rows).sort("écart quadratique aux tronçons")
    _best = _validation.row(0, named=True)
    _hm = _validation.filter(pl.col("méthode") == "HM").row(0, named=True)
    mo.vstack([
        mo.md(f"""
    ## Validation croisée

    La validation croisée estime chaque station sans elle. Le KGE' et le NSE log sont calculés par station retirée. La couverture est la part des observations dans l'intervalle prédictif à 90 %, et vaut 0,90 pour une méthode bien calibrée. L'écart quadratique aux tronçons compare l'estimation à la valeur vraie, sur tous les tronçons et tous les jours.

    {_best['méthode']} donne l'écart quadratique le plus faible aux tronçons, {num(_best['écart quadratique aux tronçons'], 3)}, contre {num(_hm['écart quadratique aux tronçons'], 3)} pour la simulation seule. L'erreur de la rivière fictive suit une corrélation exponentielle de la distance, ce qui favorise les méthodes qui supposent cette forme.
    """),
        mo.ui.table(_validation.with_columns(pl.col(pl.Float64).round(3)), selection=None, pagination=False),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Code

    Pour une méthode `m`, la comparaison tient en quatre appels.

    ```python
    result = rainette.leave_one_out(m, stations)
    prediction = m.predict(stations, reaches)
    hydro.scores(result, inverse=np.exp)
    w, variance = m.weights(stations, reaches)
    ```

    - `leave_one_out` ajuste `m` par `fit` sur toutes les stations et tous les jours, puis estime chaque station sans elle.
    - `predict` estime $z$ aux tronçons, jour par jour, avec les stations observées ce jour-là. Les stations, la période et les cibles peuvent différer de celles de `fit`. On peut ainsi corriger une autre simulation, une autre période ou d'autres sites. `prediction.value` a la forme (tronçons, jours). `prediction.error_var` donne la variance de l'erreur d'estimation, pour les méthodes qui la calculent.
    - `hydro.scores` calcule le KGE', le NSE et la couverture par station. `inverse=np.exp` revient au débit spécifique. `rainette.scores` donne le biais, les erreurs quadratique et absolue, la corrélation et la couverture sur les valeurs telles qu'interpolées.
    - `weights` rend le poids de chaque station pour chaque tronçon. L'argument `valid` désigne les stations observées.

    ## Stations du RQH

    `pixi run attributes` calcule les propriétés des bassins à partir de la base de meandre. `pixi run compare` lance la validation croisée sur les stations d'une simulation RQH, rive par rive. `comparison.py` présente les résultats.

    ## Références

    - Görtler, J., Kehlbeck, R., Deussen, O. (2019). A Visual Exploration of Gaussian Processes. Distill. https://distill.pub/2019/visual-exploration-gaussian-processes/
    - Lachance-Cloutier, S., Turcotte, R., Cyr, J.-F. (2017). Combining streamflow observations and hydrologic simulations for the retrospective estimation of daily streamflow for ungauged rivers in southern Quebec (Canada). Journal of Hydrology 550, 294-306.
    """)
    return


if __name__ == "__main__":
    app.run()
