"""Subsea pipeline size optimizer.  Run:  streamlit run app.py"""
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier as Classifier
from sklearn.ensemble import HistGradientBoostingRegressor as Regressor
os.chdir(os.path.dirname(os.path.abspath(__file__)))

INPUTS = ["Q", "GOR", "WC", "API", "P_arr", "riser_H", "dz"]
NAMES = {"Q": "Liquid rate", "GOR": "Gas-oil ratio", "WC": "Water cut", "API": "API gravity",
         "P_arr": "Arrival pressure", "riser_H": "Riser height", "dz": "Seabed rise"}
SIZES = [4, 5, 6, 8, 10, 12, 14, 16, 20, 24]
COLS = [f"reach_km_{d}in" for d in SIZES]
st.set_page_config(page_title="Subsea pipeline optimizer", layout="wide")


def features(x):
    f = x[INPUTS].copy()
    f["log_Q"] = np.log(x.Q)
    f["gas"] = np.log(x.Q * (1 - x.WC) * x.GOR / x.P_arr + 1)
    f["head"] = x.riser_H + x.dz
    return f


@st.cache_resource(show_spinner="Training the optimizer (first run only)...")
def load(folder):
    df = pd.read_csv(folder + "optimum_design_dataset.xls")
    test = df.sample(frac=0.15, random_state=0)
    train = df.drop(test.index)
    X, models = features(train), []
    for c in COLS:
        y = train[c]
        models.append((Classifier(max_iter=200, random_state=0).fit(X, y > 0),
                       Regressor(max_iter=600, learning_rate=0.08, random_state=0).fit(X[y > 0], y[y > 0])))
    p, t = predict(models, test), test[COLS].to_numpy()
    ok = t.max(1) > 0
    return (models, np.mean(np.abs(p.max(1) - t.max(1))[ok]),
            np.mean(t[ok, p[ok].argmax(1)] >= t[ok].max(1) - 5), df[INPUTS].agg(["min", "max"]))


def predict(models, x):
    X, out = features(x), np.zeros((len(x), len(SIZES)))
    for j, (clf, reg) in enumerate(models):
        out[:, j] = np.where(clf.predict(X), np.clip(reg.predict(X), 0, 100), 0)
    return out


@st.cache_data
def sections():
    """The project document, split at its main headings."""
    parts = re.split(r"^## ", open("theory.md", encoding="utf-8").read(), flags=re.M)
    out = {"Overview": parts[0]} if len(parts[0].strip()) > 200 else {}
    for part in parts[1:]:
        title, body = part.split("\n", 1)
        out[title.strip()] = body
    return out


def show(markdown):
    """Render markdown, drawing the document's pictures where they appear."""
    pieces = re.split(r'(<img [^>]*>|!\[[^\]]*\]\([^)]*\)(?:\{[^}]*\})?)', markdown)
    for piece in pieces:
        found = re.search(r"(image\d+\.\w+)", piece) if piece.startswith(("<img", "![")) else None
        if found:
            st.image(found.group(1))
        elif piece.strip():
            st.markdown(piece)


AUTHOR = "Sujoy Kumar Lenka"
# Edit this if you generated the PIPESIM outputs with different limits.
PIPESIM_LIMITS = "120 bar backpressure, erosional ratio 1, arrival 25 °C, velocity 1 m/s"


def folder():
    return "pipesim/" if st.session_state.get("source") == "PIPESIM" else ""


def home():
    st.title("Subsea pipeline size optimizer")
    st.caption(f"by {AUTHOR}")
    st.write("Find the pipe diameter and length that deliver oil, water and gas from a subsea source, "
             "along the seabed and up a riser to the platform.")
    a, b, c, d = st.columns(4)
    a.metric("Stand-in design scenarios", "20,000")
    b.metric("PIPESIM runs kept", "2,966")
    c.metric("Diameters compared", len(SIZES))
    d.metric("Design inputs", len(INPUTS))
    st.code("Source  ──  seabed flowline  ──  junction  ──  riser  ──  platform", language=None)
    st.subheader("The problem")
    st.write("A small pipe needs too much pressure and can erode. A large pipe costs more, lets liquid settle "
             "and cools the fluid. The job is to find the size that satisfies every limit.")
    st.subheader("How it works")
    for col, (title, text) in zip(st.columns(4), [
            ("1. Simulate", "Thousands of cases in a Python simulator and in PIPESIM."),
            ("2. Learn", "Machine learning models learn the results."),
            ("3. Check limits", "Backpressure, arrival temperature, erosion and velocity."),
            ("4. Recommend", "The smallest diameter that reaches your length.")]):
        col.markdown(f"**{title}**")
        col.write(text)
    st.subheader("One reference case, two simulators")
    st.table(pd.DataFrame({"Result": ["Source pressure (psia)", "Friction drop (psi)", "Elevation drop (psi)",
                                      "Arrival temperature (°F)", "Max erosional ratio"],
                           "PIPESIM": ["1,480", "434", "756", "78.8", "0.44"],
                           "Python stand-in": ["1,505", "430", "786", "92.2", "0.43"]}).set_index("Result"))
    st.subheader("Explore")
    st.markdown("Choose **Stand-in** or **PIPESIM** in the sidebar, then open a page. **Compare** shows both "
                "side by side.")
    st.info("Preliminary, educational tool. Confirm any design in a full engineering study.")


def study():
    st.title("The PIPESIM study")
    st.subheader("Model")
    st.code("MySource -> FL (seabed, 121 points) -> J1 -> RISER -> MySink", language=None)
    st.markdown("""- PIPESIM 2023.1, black-oil fluid, Beggs and Brill Revised flow correlation.
- Standing for solution gas and oil volume factor; Beggs & Robinson for dead and live oil viscosity.
- Richardson emulsion viscosity: k1 = 2, k2 = 3, inversion at 60% water cut.
- User-supplied heat transfer, film coefficient included.
- Reference case: 10 in, 40 km, 900 m riser, 25,000 STB/d, GOR 500, water cut 35%, API 30, arrival 290 psia.""")
    st.subheader("Model setup in PIPESIM")
    groups = {
        "Network": [("network", "Source, seabed flowline, junction, riser and sink")],
        "Boundaries": [("source", "Source: 25,000 STB/d liquid at 185 °F"), ("sink", "Sink: 290.08 psia")],
        "Flowline": [("flowline", "10 in inside diameter, 0.5 in wall, 0.00177 in roughness, 121-point profile"),
                     ("flowline_heat", "U = 0.7044 Btu/(h·°F·ft²), seawater at 39.2 °F")],
        "Riser": [("riser", "Vertical riser, 2,952.8 ft water depth")],
        "Fluid": [("fluid_properties", "Stock-tank properties"), ("fluid_viscosity", "Viscosity correlations"),
                  ("fluid_calibration", "PVT correlations, no lab calibration"),
                  ("fluid_thermal", "Thermal properties")],
    }
    for tab, shots in zip(st.tabs(list(groups)), groups.values()):
        for file, note in shots:
            tab.image(f"pipesim/setup/{file}.png", caption=note)
    st.caption("These screenshots show the reference case. The batch runner changed the values for each scenario.")
    st.subheader("Automation")
    st.markdown("""The Python Toolkit changed the pipe, seabed profile, fluid and boundary conditions for each
Latin hypercube scenario, ran the network simulation and converted results from field units to bar, °C and m.
The runner checked that height, length, diameter, GOR, water cut and rate had really been applied.""")
    d = pd.read_csv("pipesim/pipesim_dataset.csv")
    st.subheader("Dataset")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(d):,}")
    b.metric("Backpressure up to 120 bar", f"{(d.P_in <= 120).sum():,}")
    c.metric("Passing 120 bar, 25 °C, 1 m/s, erosion 1",
             int(((d.P_in <= 120) & (d.T_arr >= 25) & (d.v_min >= 1) & (d.ero_ratio <= 1)).sum()))
    pick = st.selectbox("Distribution of", ["P_in", "T_arr", "v_min", "ero_ratio", "HL_mean", "dP_fric", "dP_grav"])
    counts, edges = np.histogram(d[pick], bins=30)
    st.bar_chart(pd.DataFrame({"rows": counts}, index=pd.Index(edges[:-1].round(2), name=pick)))
    st.subheader("What it showed")
    st.markdown("""- In the reference case, source pressure differed by 1.7% between the two simulators.
- Arrival temperature differed much more, and many rows arrive colder than the sea. Gas expansion and
  elevation cooling are likely reasons; the stand-in ignores them.
- About 3,000 runs is small for this many inputs, so some curves are noisy.""")


def outputs():
    st.title("Data and outputs")
    st.caption(f"Source: {st.session_state.source}")
    names = ["pipesim_dataset.csv", "optimum_design_dataset.xls", "design_reach_by_rate_and_inputs.xls",
             "design_map_grid.xls", "design_reach_by_rate.xls", "length_envelope.xls",
             "caseB_route_and_size.xls", "backpressure_feature_importance.xls"]
    have = [n for n in names if os.path.exists(folder() + n)]
    name = st.selectbox("File", have)
    d = pd.read_csv(folder() + name)
    st.write(f"{len(d):,} rows, {d.shape[1]} columns. The first 500 rows are shown.")
    st.dataframe(d.head(500), use_container_width=True)
    st.download_button("Download full file", d.to_csv(index=False), name.rsplit(".", 1)[0] + ".csv")


def compare():
    st.title("Stand-in against PIPESIM")
    st.caption("Each design model was built from its own simulator's results.")
    a, b = st.columns(2)
    Q = a.number_input("Total liquid rate (STB/d)", 2000, 60000, 25000, 500, key="cq")
    GOR = b.number_input("Gas-oil ratio (scf/STB)", 50, 2500, 500, 50, key="cg")
    u = pd.DataFrame([dict(Q=Q, GOR=GOR, WC=0.35, API=30, P_arr=20, riser_H=900, dz=150)])
    st.write("Other inputs: water cut 35%, API 30, arrival 20 bar, riser 900 m, seabed rise 150 m.")
    both = pd.DataFrame({name: predict(load(path)[0], u)[0] for name, path in
                         [("Stand-in", ""), ("PIPESIM", "pipesim/")]},
                        index=pd.Index([f"{d:02d} in" for d in SIZES], name="Diameter"))
    st.subheader("Longest reach by diameter (km)")
    st.line_chart(both)
    st.dataframe(both.round(0), use_container_width=True)
    st.subheader("Charts side by side")
    file = st.selectbox("Chart", list(CHARTS), format_func=CHARTS.get)
    for col, name, path in zip(st.columns(2), ["Stand-in", "PIPESIM"], ["", "pipesim/"]):
        col.markdown(f"**{name}**")
        if os.path.exists(path + file):
            col.image(path + file)
        else:
            col.write("Not available.")


def importance():
    st.title("Feature importance")
    d = pd.read_csv(folder() + "backpressure_feature_importance.xls", index_col=0).iloc[:, 0].sort_values(ascending=False)
    st.write("Each input is shuffled in turn on held-out data. The bar is how much the backpressure "
             "model's mean absolute error (MAE) grows, in bar. A bigger rise means the model relies on it more.")
    st.bar_chart(d.rename("MAE increase (bar)"))
    a, b, c = st.columns(3)
    for col, (name, value) in zip((a, b, c), d.head(3).items()):
        col.metric(name, f"+{value:.1f} bar")
    st.dataframe(pd.DataFrame({"MAE increase (bar)": d.round(2), "Share (%)": (100 * d / d.sum()).round(1)}),
                 use_container_width=True)
    st.caption("Importance describes the model, not cause and effect. Related inputs can share or hide influence.")


def physics():
    st.title("Physics behind the simulator")
    parts = sections()
    for tab, body in zip(st.tabs(list(parts)), parts.values()):
        with tab:
            show(body)


def optimizer():
    st.title("Subsea line design")
    st.caption(f"Source: {st.session_state.source}. " + ("Accuracy below is against PIPESIM-trained surrogate "
               "results, not direct PIPESIM runs." if folder() else "Based on the Python stand-in."))
    models, error, hit, limits = load(folder())
    s = st.sidebar
    u = dict(Q=s.number_input("Total liquid rate (STB/d)", 2000, 60000, 25000, 500),
             GOR=s.number_input("Gas-oil ratio (scf/STB)", 50, 2500, 500, 50),
             WC=s.slider("Water cut (%)", 0, 90, 35) / 100,
             API=s.slider("Oil gravity (°API)", 18, 42, 30),
             P_arr=s.slider("Arrival pressure (bar)", 10, 60, 20),
             riser_H=s.slider("Riser height (m)", 100, 1500, 900, 50),
             dz=s.slider("Seabed rise (+) or fall (-) (m)", -300, 500, 150, 10))
    need = s.number_input("Required length (km), 0 = find the longest", 0, 100, 0)
    margin = s.slider("Safety margin on length (km)", 0, 15, 5)

    reach = predict(models, pd.DataFrame([u]))[0]
    safe = np.clip(reach - margin, 0, None)
    if need:
        passing = [d for d, r in zip(SIZES, safe) if r >= need]
        D = passing[0] if passing else None
    else:
        D = SIZES[int(safe.argmax())] if safe.max() > 0 else None

    if D is None:
        st.warning(f"No diameter reaches {need} km with this margin." if need and safe.max() > 0
                   else "No feasible diameter for these inputs.")
        if safe.max() > 0:
            st.write(f"Longest available: {safe.max():.0f} km with {SIZES[int(safe.argmax())]} in.")
    else:
        a, b, c = st.columns(3)
        a.metric("Optimum diameter", f"{D} in")
        b.metric("Pipeline length" if need else "Longest feasible length",
                 f"{need if need else safe[SIZES.index(D)]:.0f} km")
        c.metric("Longest reach of this size", f"{safe[SIZES.index(D)]:.0f} km")

    left, right = st.columns(2)
    left.subheader("Reach by diameter (km)")
    sizes = pd.Index([f"{d:02d} in" for d in SIZES], name="Diameter")
    left.bar_chart(pd.DataFrame({"km": safe}, index=sizes))
    right.subheader("Change one input")
    labels = {v: k for k, v in NAMES.items()}
    name = right.selectbox("Input to vary", list(labels))
    key = labels[name]
    values = np.linspace(limits.loc["min", key], limits.loc["max", key], 40)
    many = pd.DataFrame([u] * len(values)).astype(float)
    many[key] = values
    curve = np.clip(predict(models, many).max(1) - margin, 0, None)
    right.line_chart(pd.DataFrame({"Longest length (km)": curve}, index=pd.Index(values.round(2), name=name)))
    st.caption(f"Held-out test: longest length is off by {error:.1f} km on average, and the chosen size is "
               f"within 5 km of the best in {hit:.0%} of cases. These datasets come from the stand-in model, "
               "not PIPESIM.")

    st.divider()
    t1, t2, t3, t4 = st.tabs(["How we optimize", "Robustness", "Download", "What moves the answer"])
    with t1:
        st.markdown("**In this app:** a model predicts the longest feasible length of every diameter. With a "
                    "required length, the optimum is the smallest diameter that covers it after the margin. "
                    "With 0, it is the diameter that reaches furthest.")
        for title, body in sections().items():
            if "optimiz" in title.lower() or title.lower().startswith("limits"):
                st.subheader(title)
                show(body)
    with t2:
        target = need if need else (safe.max() if D else 0)
        if target:
            st.write(f"500 random cases around your inputs: how often does each size reach {target:.0f} km?")
            spread = st.slider("Uncertainty in rate, GOR, water cut and arrival pressure (±%)", 0, 30, 10) / 100
            trials = pd.DataFrame([u] * 500).astype(float)
            rng = np.random.default_rng(1)
            for k in ["Q", "GOR", "WC", "P_arr"]:
                trials[k] = (trials[k] * rng.uniform(1 - spread, 1 + spread, 500)).clip(*limits[k])
            chance = (predict(models, trials) >= target).mean(0) * 100
            st.bar_chart(pd.DataFrame({"Cases that work (%)": chance}, index=sizes))
        else:
            st.write("There is no feasible design to test for these inputs.")
    with t3:
        table = pd.DataFrame({"Diameter (in)": SIZES, "Reach (km)": reach.round(1),
                              "Reach after margin (km)": safe.round(1)})
        st.dataframe(table, hide_index=True)
        st.download_button("Download as CSV", table.assign(**u, required_km=need, margin_km=margin)
                           .to_csv(index=False), "design.csv")
    with t4:
        st.write("Change in the best reach when one input moves by 10% of its range either way.")
        rows = []
        for k in INPUTS:
            step = 0.1 * (limits.loc["max", k] - limits.loc["min", k])
            pair = pd.DataFrame([u, u]).astype(float)
            pair[k] = np.clip([u[k] - step, u[k] + step], limits.loc["min", k], limits.loc["max", k])
            low, high = predict(models, pair).max(1) - reach.max()
            rows.append({"Input": NAMES[k], "Input lower (km)": low, "Input higher (km)": high})
        st.bar_chart(pd.DataFrame(rows).set_index("Input"))


CHARTS = {
    "chart1_backpressure_vs_length.png": "Backpressure against length",
    "chart2_caseA_size.png": "Case A: size optimization",
    "chart3_caseB_rate_windows.png": "Case B: rate windows",
    "chart4_parity.png": "Parity: ML model against simulator",
    "chart5_friction_vs_length.png": "Friction pressure drop against length",
    "chart6_length_envelope.png": "Length envelope and design limits",
    "chart7_design_map.png": "Design map by rate and length",
    "chart8_inputs_vs_max_length.png": "Inputs against longest feasible length",
    "chart9_inputs_vs_best_diameter.png": "Inputs against best diameter",
}


def charts():
    st.title("Project charts")
    if folder():
        st.caption("PIPESIM-trained results. In charts 1-3 and 5-7, lines or marks labelled simulator are the "
                   "Python stand-in. In chart 4 they are PIPESIM. Limits: " + PIPESIM_LIMITS + ".")
    else:
        st.caption("Results from the Python stand-in study.")
    for file, title in CHARTS.items():
        if os.path.exists(folder() + file):
            st.subheader(title)
            st.image(folder() + file)


pages = {"Home": home, "Optimizer": optimizer, "Charts": charts, "Feature importance": importance,
         "Data and outputs": outputs, "PIPESIM study": study, "Compare": compare, "Physics": physics}
st.sidebar.markdown(f"### Subsea optimizer\nby **{AUTHOR}**")
st.sidebar.radio("Results from", ["Stand-in", "PIPESIM"], key="source")
page = st.sidebar.radio("Page", list(pages))
pages[page]()
st.sidebar.caption(f"© {AUTHOR}")
