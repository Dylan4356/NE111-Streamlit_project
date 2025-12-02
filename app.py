import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats

st.set_page_config(page_title="Histogram Distribution Fitter", layout="wide")

DISTS = {
    "Normal (norm)": stats.norm,
    "Gamma": stats.gamma,
    "Weibull min": stats.weibull_min,
    "Weibull max": stats.weibull_max,
    "Lognormal": stats.lognorm,
    "Exponential": stats.expon,
    "Beta": stats.beta,
    "Uniform": stats.uniform,
    "Student t": stats.t,
    "Chi-square": stats.chi2,
    "Laplace": stats.laplace,
}

def parse_manual(text: str):
    text = text.replace(",", " ")
    return np.fromstring(text, sep=" ")

def get_shape_names(dist):
    if not dist.shapes:
        return []
    return dist.shapes.replace(" ", "").split(",")

def safe_fit(dist, data):
    try:
        return dist.fit(data)
    except Exception as e:
        st.error(f"Fit failed: {e}")
        return None

def hist_fit_errors(data, dist, params, bins):
    y, edges = np.histogram(data, bins=bins, density=True)
    centers = 0.5 * (edges[1:] + edges[:-1])
    pdf = dist.pdf(centers, *params)
    diff = np.abs(y - pdf)
    return float(diff.mean()), float(diff.max())

#UI
st.sidebar.title("Controls")
source = st.sidebar.radio("Data source", ["Manual entry", "CSV upload"])
dist_name = st.sidebar.selectbox("Distribution", list(DISTS.keys()))
dist = DISTS[dist_name]
mode = st.sidebar.radio("Fitting mode", ["Auto fit", "Manual fit"])

st.title("Histogram Distribution Fitter")
st.subheader("Data input")

#Data Input
data = None

if source == "Manual entry":
    txt = st.text_area(
        "Enter numbers (comma / space / newline separated):",
        height=120,
        placeholder="e.g. 1.2, 3.4, 5.6\n7.8 ..."
    )
    if txt.strip():
        data = parse_manual(txt)
        if data.size == 0:
            st.error("Could not parse any numbers. Check formatting.")
            data = None
else:
    file = st.file_uploader("Upload CSV file", type="csv")
    if file:
        df = pd.read_csv(file)
        num_cols = list(df.select_dtypes(include="number").columns)

        if not num_cols:
            st.error("No numeric columns found in CSV.")
            data = None
        else:
            if len(num_cols) == 1:
                col = num_cols[0]
            else:
                col = st.selectbox("CSV column", num_cols)

            data = df[col].dropna().to_numpy(float)
    else:
        data = None

if data is None or len(data) < 2:
    st.info("Provide at least two data points to perform fitting.")
    st.stop()

n = len(data)
st.write(f"Number of data points: **{n}**")

#Bins Calculations
unique_vals = len(np.unique(data))
default_bins = max(3, min(unique_vals, 100)) #Cap at 100 otherwise too many entries for graph and formatting breaks down

bins = st.sidebar.slider(
    "Histogram bins default to # of unique entries; capped at 100",
    min_value=1,
    max_value=int(default_bins),
    value=int(default_bins),
    step=1,
)

#Fit parameters
fit_params = safe_fit(dist, data)
if fit_params is None:
    st.stop()

shape_names = get_shape_names(dist)
n_shapes = len(shape_names)

#Split fitted parameters
shape_vals = list(fit_params[:n_shapes])
loc_val, scale_val = float(fit_params[-2]), float(fit_params[-1])

#Manual fit controls
if mode == "Manual fit":
    st.sidebar.markdown("### Manual parameters")
    dmin, dmax = float(np.min(data)), float(np.max(data))
    span = max(dmax - dmin, 1e-6)

    for i, name in enumerate(shape_names):
        default_pos = float(shape_vals[i])
        base = max(abs(default_pos), 0.5)
        lower, upper = -5 * base, 5 * base
        shape_vals[i] = st.sidebar.slider(name, float(lower), float(upper), float(default_pos))

    loc_val = st.sidebar.slider("loc", dmin - span, dmax + span, loc_val)
    sc_lo = max(1e-6, span * 0.01)
    sc_hi = max(sc_lo * 10, span * 5)
    scale_val = st.sidebar.slider("scale", sc_lo, sc_hi, scale_val)

params = tuple(shape_vals + [loc_val, scale_val])

#Plot + fit quality
data_min, data_max = float(np.min(data)), float(np.max(data))
x_plot = np.linspace(data_min, data_max, 500)
y_plot = dist.pdf(x_plot, *params)

mean_absolute_error_hist, max_error_hist = hist_fit_errors(data, dist, params, bins)

cols = st.columns([2, 1])

#Plot
fig, ax = plt.subplots()
ax.hist(
    data,
    bins=bins,
    density=True,
    alpha=0.6,
    label="Data",
    edgecolor="black",
    linewidth=0.8,
)
ax.plot(x_plot, y_plot, linewidth=2, label=f"Fitted {dist.name}")
ax.set_xlabel("x")
ax.set_ylabel("density")
ax.legend()
cols[0].pyplot(fig, clear_figure=True)

#Parameter table
rows = []
for i, name in enumerate(shape_names):
    rows.append((name, params[i]))
rows.append(("loc", params[-2]))
rows.append(("scale", params[-1]))

cols[1].subheader("Parameters")
cols[1].table(pd.DataFrame(rows, columns=["parameter", "value"]))

#Fit quality
cols[1].subheader("Fit quality")
cols[1].subheader("(histogram vs curve)")
cols[1].write(f"Mean abs. error: **{mean_absolute_error_hist:.6g}**")
cols[1].write(f"Max abs. error: **{max_error_hist:.6g}**")
