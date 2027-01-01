"""Streamlit dashboard: which engines need maintenance, and why."""
import altair as alt
import pandas as pd
import requests
import streamlit as st

API = "http://127.0.0.1:8000"
COLS = ["engine", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
NAMES = {
    "s2": "Low-pressure compressor outlet temperature",
    "s3": "High-pressure compressor outlet temperature",
    "s4": "Low-pressure turbine outlet temperature",
    "s7": "High-pressure compressor outlet pressure",
    "s8": "Fan speed", "s9": "Core speed",
    "s11": "Compressor outlet static pressure",
    "s12": "Fuel flow to pressure ratio",
    "s13": "Corrected fan speed", "s14": "Corrected core speed",
    "s15": "Bypass ratio", "s17": "Bleed enthalpy",
    "s20": "High-pressure turbine coolant bleed",
    "s21": "Low-pressure turbine coolant bleed",
}
# Illustrative thresholds, not an engineering standard
ACTIONS = {
    "Critical": ("🔴", "Schedule maintenance now."),
    "Warning": ("🟡", "Plan maintenance soon and keep watching."),
    "Healthy": ("🟢", "No action needed."),
}


def status_of(rul: float) -> str:
    return "Critical" if rul <= 30 else "Warning" if rul <= 80 else "Healthy"


@st.cache_data
def load_test() -> pd.DataFrame:
    return pd.read_csv("CMaps/test_FD001.txt", sep=r"\s+", header=None,
                       names=COLS)


@st.cache_data(show_spinner="Checking all engines...")
def predict_fleet(df: pd.DataFrame):
    sensors = requests.get(f"{API}/health", timeout=5).json()["sensors"]
    rows = []
    for engine, history in df.groupby("engine"):
        payload = {"cycles": history.tail(30)[sensors].to_dict("records")}
        response = requests.post(f"{API}/predict", json=payload, timeout=30)
        response.raise_for_status()
        rul = response.json()["predicted_rul"]
        rows.append({"Engine": int(engine), "Cycles run": len(history),
                     "Cycles left": rul, "Status": status_of(rul)})
    return pd.DataFrame(rows).sort_values("Cycles left"), sensors


st.set_page_config(page_title="Engine Health", layout="wide")
st.title("✈️ Engine maintenance monitor")
st.write("Estimates how many more **cycles** (roughly, flights) each jet "
         "engine can run before failure, from its last 30 sensor readings. "
         "Data is NASA's simulated C-MAPSS set.")

df = load_test()
try:
    fleet, sensors = predict_fleet(df)
except requests.RequestException as error:
    st.error(f"Start the FastAPI server first. ({error})")
    st.stop()

fleet_tab, engine_tab = st.tabs(["Fleet overview", "Single engine"])

with fleet_tab:
    counts = fleet["Status"].value_counts()
    for col, (name, (icon, action)) in zip(st.columns(3), ACTIONS.items()):
        col.metric(f"{icon} {name}", f"{counts.get(name, 0)} engines")
        col.caption(action)
    st.subheader("Most urgent first")
    st.dataframe(fleet, hide_index=True, width="stretch", column_config={
        "Cycles left": st.column_config.ProgressColumn(
            min_value=0, max_value=125, format="%.0f")})

with engine_tab:
    engine = st.selectbox("Engine (most urgent first)", fleet["Engine"])
    row = fleet[fleet["Engine"] == engine].iloc[0]
    icon, action = ACTIONS[row["Status"]]
    st.header(f"{icon} {row['Status']}: about {row['Cycles left']:.0f} "
              "cycles left")
    st.write(f"{action} It has run {row['Cycles run']} cycles so far. "
             "The model's average test error is about 10 cycles, and "
             "predictions are capped at 125.")

    st.subheader("What the sensors are doing")
    st.caption("Faint line: raw readings. Bold line: 10-cycle average.")
    chosen = st.multiselect("Sensors", sensors, default=["s4", "s11", "s12"],
                            format_func=NAMES.get)
    history = df[df["engine"] == engine]
    for sensor in chosen:
        data = history[["cycle", sensor]].copy()
        data["average"] = data[sensor].rolling(10, min_periods=1).mean()
        base = alt.Chart(data).encode(x=alt.X("cycle", title="Cycle"))
        y = alt.Y(sensor, title=None, scale=alt.Scale(zero=False))
        raw = base.mark_line(opacity=0.35).encode(y=y)
        smooth = base.mark_line(strokeWidth=3).encode(y="average")
        st.markdown(f"**{NAMES[sensor]}**")
        st.altair_chart(raw + smooth, width="stretch")