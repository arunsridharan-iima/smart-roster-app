# app.py
import streamlit as st
import pandas as pd
import numpy as np
from datetime import date, timedelta

import pulp  # make sure to pip install pulp

# -----------------------
# Parameters
# -----------------------
SHIFT_HOURS_DEFAULT = 8
SLA_MINUTES_DEFAULT = 10
PENALTY_PER_BLOCK_DEFAULT = 5
BLOCK_SIZE = 10


# -----------------------
# Data loading helpers
# -----------------------
@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


def load_data(roster_file, events_file, rates_file, dist_file):
    roster = pd.read_csv(roster_file)
    events = pd.read_csv(events_file)
    rates = pd.read_csv(rates_file)
    dist = pd.read_csv(dist_file)
    return roster, events, rates, dist


# -----------------------
# Historical analytics
# -----------------------
def compute_labour_cost(roster, rates, shift_hours):
    roster_cost = roster.merge(rates, on="Employee", how="left")
    roster_cost["ShiftHours"] = shift_hours
    roster_cost["LabourCost"] = roster_cost["Hourly rate"] * roster_cost["ShiftHours"]

    total_labour_cost = roster_cost["LabourCost"].sum()
    labour_by_emp = (
        roster_cost.groupby("Employee")["LabourCost"]
        .sum()
        .reset_index()
        .sort_values("LabourCost", ascending=False)
    )
    labour_by_town = (
        roster_cost.groupby("Town Council")["LabourCost"]
        .sum()
        .reset_index()
        .sort_values("LabourCost", ascending=False)
    )
    return total_labour_cost, labour_by_emp, labour_by_town


def compute_penalty(events, dist, sla_minutes, penalty_per_block):
    events_pen = events.merge(
        dist,
        on=["Town Council", "Maintenance Centre"],
        how="left"
    )
    events_pen["TimeOverSLA"] = (events_pen["Time in minutes"] - sla_minutes).clip(lower=0)
    events_pen["PenaltyBlocks"] = np.ceil(events_pen["TimeOverSLA"] / BLOCK_SIZE).astype(int)
    events_pen["PenaltyPerEvent"] = events_pen["PenaltyBlocks"] * penalty_per_block

    total_penalty_hist = events_pen["PenaltyPerEvent"].sum()
    penalty_by_town = (
        events_pen.groupby("Town Council")["PenaltyPerEvent"]
        .sum()
        .reset_index()
        .sort_values("PenaltyPerEvent", ascending=False)
    )
    penalty_by_centre = (
        events_pen.groupby("Maintenance Centre")["PenaltyPerEvent"]
        .sum()
        .reset_index()
        .sort_values("PenaltyPerEvent", ascending=False)
    )
    return total_penalty_hist, penalty_by_town, penalty_by_centre


# -----------------------
# Demand model
# -----------------------
def build_demand(events, dist, horizon_days=60):
    events_demand = events.copy()
    events_demand["Event Date"] = pd.to_datetime(events_demand["Event Date"])
    events_demand["Shift"] = "Morning"  # simplifying

    hist_demand = (
        events_demand.groupby(["Town Council", "Shift"])["Staff Needed"]
        .mean()
        .reset_index()
        .rename(columns={"Staff Needed": "AvgStaffNeeded"})
    )

    # Adjust to keep demand realistic vs 10 employees
    hist_demand["AdjStaffNeeded"] = (
        (hist_demand["AvgStaffNeeded"] / 2.0).round().clip(lower=1)
    )

    start_date = date.today()
    D = pd.date_range(start_date, periods=horizon_days, freq="D")
    S = ["Morning", "Afternoon", "Night"]
    towns = dist["Town Council"].unique().tolist()

    N = {}
    for d in D:
        for s in S:
            for t in towns:
                if s == "Morning":
                    row = hist_demand[
                        (hist_demand["Town Council"] == t) &
                        (hist_demand["Shift"] == "Morning")
                    ]
                    val = row["AdjStaffNeeded"].iloc[0] if not row.empty else 0
                else:
                    row = hist_demand[
                        (hist_demand["Town Council"] == t) &
                        (hist_demand["Shift"] == "Morning")
                    ]
                    base = row["AdjStaffNeeded"].iloc[0] if not row.empty else 0
                    val = max(0, int(round(base / 2)))
                N[(d, s, t)] = val
    return D, S, towns, hist_demand, N


# -----------------------
# Optimization model
# -----------------------
def run_optimization(rates, dist, N, D, S, towns, shift_hours, sla_minutes, penalty_per_block):
    employees = rates["Employee"].unique().tolist()
    centres = dist["Maintenance Centre"].unique().tolist()

    # Hourly rates
    w = dict(zip(rates["Employee"], rates["Hourly rate"]))

    # Penalty per (centre, town)
    dist_pen = dist.copy()
    dist_pen["TimeOverSLA"] = (dist_pen["Time in minutes"] - sla_minutes).clip(lower=0)
    dist_pen["PenaltyBlocks"] = np.ceil(dist_pen["TimeOverSLA"] / BLOCK_SIZE).astype(int)
    dist_pen["PenaltyUnit"] = dist_pen["PenaltyBlocks"] * penalty_per_block

    penalty_unit = {
        (row["Maintenance Centre"], row["Town Council"]): row["PenaltyUnit"]
        for _, row in dist_pen.iterrows()
    }

    model = pulp.LpProblem("SmartRoster", pulp.LpMinimize)

    x = pulp.LpVariable.dicts(
        "x",
        (employees, D, S, centres, towns),
        lowBound=0,
        upBound=1,
        cat=pulp.LpBinary
    )

    model += pulp.lpSum(
        (w[e] * shift_hours + penalty_unit.get((c, t), 0)) * x[e][d][s][c][t]
        for e in employees
        for d in D
        for s in S
        for c in centres
        for t in towns
    )

    # one assignment per employee per shift
    for e in employees:
        for d in D:
            for s in S:
                model += pulp.lpSum(x[e][d][s][c][t] for c in centres for t in towns) <= 1

    # meet demand
    for d in D:
        for s in S:
            for t in towns:
                model += pulp.lpSum(x[e][d][s][c][t] for e in employees for c in centres) >= N[(d, s, t)]

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    rows = []
    for e in employees:
        for d in D:
            for s in S:
                for c in centres:
                    for t in towns:
                        if pulp.value(x[e][d][s][c][t]) > 0.5:
                            rows.append({
                                "Date": d.date().isoformat(),
                                "Shift": s,
                                "Employee": e,
                                "Town Council": t,
                                "Maintenance Centre": c
                            })
    future_roster = pd.DataFrame(rows)

    # attach costs
    future_roster = future_roster.merge(rates, on="Employee", how="left")
    future_roster = future_roster.merge(
        dist_pen[["Town Council","Maintenance Centre","PenaltyUnit"]],
        on=["Town Council","Maintenance Centre"],
        how="left"
    )
    future_roster["LabourCost"] = future_roster["Hourly rate"] * shift_hours
    future_roster["Penalty"] = future_roster["PenaltyUnit"]
    return future_roster, dist_pen


# -----------------------
# Roster Copilot (GenAI-style)
# -----------------------
def build_context_summary(total_labour_cost, total_penalty_hist,
                          labour_by_town, penalty_by_town,
                          future_roster):
    ctx = []

    ctx.append(f"Historical total labour cost: {total_labour_cost:.2f}")
    ctx.append(f"Historical total penalty: {total_penalty_hist:.2f}")

    ctx.append("\nHistorical labour cost by town (top 3):")
    for _, r in labour_by_town.head(3).iterrows():
        ctx.append(f"- {r['Town Council']}: {r['LabourCost']:.2f}")

    ctx.append("\nHistorical penalty by town (top 3):")
    for _, r in penalty_by_town.head(3).iterrows():
        ctx.append(f"- {r['Town Council']}: {r['PenaltyPerEvent']:.2f}")

    if future_roster is not None and not future_roster.empty:
        proj_labour = future_roster["LabourCost"].sum()
        proj_penalty = future_roster["Penalty"].sum()
        ctx.append(f"\nProjected future labour cost: {proj_labour:.2f}")
        ctx.append(f"Projected future penalty: {proj_penalty:.2f}")

    return "\n".join(ctx)


def roster_copilot_answer(question, context_text):
    ans = []
    ans.append("Here is a management-style explanation based on the current data:\n")
    ans.append(context_text)
    ans.append("\n\nInterpretation and recommendations:\n")
    ans.append("- Penalties are concentrated in a few town councils and centres. "
               "Focusing on these locations gives the highest benefit.")
    ans.append("- Labour cost is driven by higher-rate employees and the total number of shifts allocated.")
    ans.append("- The optimized roster reassigns staff from centres with high travel time to closer centres when possible, "
               "reducing SLA penalties.")
    ans.append(f"\nYour question: {question}")
    ans.append("\nA manager could consider adjusting staffing levels, renegotiating SLAs where structurally impossible, "
               "and monitoring penalties monthly.")
    return "\n".join(ans)


# -----------------------
# Streamlit UI
# -----------------------
st.set_page_config(page_title="Smart Roster App", layout="wide")

st.title("🧠 Smart Roster App")
st.write("Analyse historical rosters, compute labour & penalty costs, "
         "and generate an optimized schedule with a GenAI-style copilot.")

st.sidebar.header("Settings")

sla_minutes = st.sidebar.number_input("SLA (minutes)", min_value=1, max_value=60,
                                      value=SLA_MINUTES_DEFAULT, step=1)
penalty_per_block = st.sidebar.number_input("Penalty per 10 minutes over SLA",
                                            min_value=1, max_value=100,
                                            value=PENALTY_PER_BLOCK_DEFAULT, step=1)
shift_hours = st.sidebar.number_input("Shift hours", min_value=1, max_value=12,
                                      value=SHIFT_HOURS_DEFAULT, step=1)
horizon_days = st.sidebar.slider("Planning horizon (days)", min_value=7, max_value=60,
                                 value=30, step=1)

st.sidebar.markdown("---")
st.sidebar.write("Upload your CSV files or place them in the same folder as this app and type filenames below.")

roster_file = st.sidebar.text_input("Roster CSV filename", "roster.csv")
events_file = st.sidebar.text_input("Events CSV filename", "events.csv")
rates_file = st.sidebar.text_input("Employee hourly rate CSV filename", "employee-hourly-rate.csv")
dist_file = st.sidebar.text_input("Distance CSV filename", "distance.csv")

run_button = st.sidebar.button("Run analysis & optimization")

if run_button:
    try:
        roster, events, rates, dist = load_data(roster_file, events_file, rates_file, dist_file)

        st.success("Data loaded successfully.")

        # --- Tabs ---
        tab_data, tab_hist, tab_future, tab_copilot = st.tabs(
            ["📁 Data preview", "📊 Historical analysis", "📅 Future roster", "🤖 Roster Copilot"]
        )

        # Data tab
        with tab_data:
            st.subheader("Input data preview")
            st.write("**Roster**")
            st.dataframe(roster.head())
            st.write("**Events**")
            st.dataframe(events.head())
            st.write("**Employee hourly rate**")
            st.dataframe(rates.head())
            st.write("**Distance / time**")
            st.dataframe(dist.head())

        # Historical tab
        total_labour_cost, labour_by_emp, labour_by_town = compute_labour_cost(roster, rates, shift_hours)
        total_penalty_hist, penalty_by_town, penalty_by_centre = compute_penalty(
            events, dist, sla_minutes, penalty_per_block
        )

        with tab_hist:
            st.subheader("Historical labour cost & penalties")
            st.metric("Total labour cost", f"{total_labour_cost:.2f}")
            st.metric("Total penalty", f"{total_penalty_hist:.2f}")

            st.write("**Labour cost by employee**")
            st.dataframe(labour_by_emp)

            st.write("**Labour cost by town council**")
            st.dataframe(labour_by_town)

            st.write("**Penalty by town council**")
            st.dataframe(penalty_by_town)

            st.write("**Penalty by maintenance centre**")
            st.dataframe(penalty_by_centre)

        # Future roster / optimization
        D, S, towns, hist_demand, N = build_demand(events, dist, horizon_days=horizon_days)
        future_roster, dist_pen = run_optimization(
            rates, dist, N, D, S, towns,
            shift_hours=shift_hours,
            sla_minutes=sla_minutes,
            penalty_per_block=penalty_per_block
        )

        with tab_future:
            st.subheader("Optimized future roster")
            st.write("Sample of the optimized roster:")
            st.dataframe(
                future_roster[["Date","Shift","Employee","Town Council","Maintenance Centre"]].head(50)
            )

            proj_labour = future_roster["LabourCost"].sum()
            proj_penalty = future_roster["Penalty"].sum()
            st.metric("Projected labour cost", f"{proj_labour:.2f}")
            st.metric("Projected penalty", f"{proj_penalty:.2f}")

        # Roster Copilot
        context_text = build_context_summary(
            total_labour_cost, total_penalty_hist,
            labour_by_town, penalty_by_town,
            future_roster
        )

        with tab_copilot:
            st.subheader("Roster Copilot (GenAI-style explanation)")
            st.write("Ask a natural language question about labour cost, penalties, or the schedule.")

            question = st.text_area("Your question", "Why are my penalties high and how does the new roster help?")
            if st.button("Get explanation"):
                answer = roster_copilot_answer(question, context_text)
                st.text_area("Answer", answer, height=300)

    except FileNotFoundError as e:
        st.error(f"Could not find one of the CSV files: {e}")
    except Exception as e:
        st.error(f"An error occurred: {e}")
else:
    st.info("Set filenames in the sidebar and click 'Run analysis & optimization' to start.")