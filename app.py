
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Silicon Supply Chain Risk Dashboard", layout="wide")
st.title("Integrated Supply Chain Risk Management – Silicon Commodity")

df = pd.read_csv("silicon_supply_chain_10yr.csv")

st.sidebar.header("Controls")
year = st.sidebar.slider("Select Year", int(df.Year.min()), int(df.Year.max()), int(df.Year.max()))

col1, col2, col3 = st.columns(3)
col1.metric("Silicon Price (USD/t)", int(df[df.Year == year].Silicon_Price.values[0]))
col2.metric("Imports (tons)", int(df[df.Year == year].Imports.values[0]))
col3.metric("Consumption (tons)", int(df[df.Year == year].Consumption.values[0]))

st.subheader("Silicon Price Trend")
fig, ax = plt.subplots()
ax.plot(df.Year, df.Silicon_Price)
ax.set_xlabel("Year")
ax.set_ylabel("USD / ton")
st.pyplot(fig)

st.subheader("Commodity Correlation")
st.dataframe(df[['Silicon_Price','Crude_Oil_Price','Copper_Price']].corr())

df["Price_Risk"] = df.Silicon_Price.pct_change().rolling(3).std()
df["Supply_Risk"] = df.Imports / df.Consumption
df["Market_Risk"] = abs(df.Silicon_Price.corr(df.Crude_Oil_Price))
df["Total_Risk"] = 0.4*df.Price_Risk.fillna(0) + 0.3*df.Supply_Risk + 0.3*df.Market_Risk

def classify(val):
    if val < 0.25:
        return "Low"
    elif val < 0.45:
        return "Medium"
    return "High"

df["Risk_Level"] = df.Total_Risk.apply(classify)

st.subheader("Supply Chain Risk Level")
st.success(df[df.Year == year].Risk_Level.values[0])

features = ["Production","Imports","Consumption","Crude_Oil_Price","Copper_Price"]
X = df[features]
y = df["Silicon_Price"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_scaled, y)

future = np.array([[310000,67000,390000,100,9200]])
pred = model.predict(scaler.transform(future))[0]

st.subheader("Predicted Silicon Price (Next Year)")
st.info(f"USD {int(pred)} per ton")
