# ------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates

import xgboost as xgb
from sklearn.metrics import mean_squared_error

sns.set_style("whitegrid") # Sets the graph background style.

# ------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------
path = r"C:\Users\HP\OneDrive\Pictures\Desktop\jaihanuman\data\Nov2021_Nov2022_hourly.csv"

df = pd.read_csv(path)

# Create datetime column
df["Datetime"] = pd.to_datetime(df[["year","month","day","hour"]], errors="coerce")

# Clean datetime
df = df.dropna(subset=["Datetime"])
df = df.set_index("Datetime")
df = df.sort_index()

print("Dataset loaded:", df.shape)

# ------------------------------------------------
# 3. CLEAN ELECTRIC LOAD DATA
# ------------------------------------------------
threshold = 5

load = df["electric_load"]
load_clean = load.mask(load < threshold)

df["electric_load"] = load_clean.interpolate(method="time")

# ------------------------------------------------
# 4. PLOT INPUT LOAD
# ------------------------------------------------
plt.figure(figsize=(14,4))
plt.plot(df.index, df["electric_load"], color="steelblue")
plt.title("Electric Load (Input power)")
plt.ylabel("MW")
plt.show()

# ------------------------------------------------
# 5. CREATE TIME FEATURES
# ------------------------------------------------
df["hour"] = df.index.hour
df["month"] = df.index.month
df["dayofweek"] = df.index.dayofweek

# cyclic encoding
df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)

df["month_sin"] = np.sin(2*np.pi*df["month"]/12)
df["month_cos"] = np.cos(2*np.pi*df["month"]/12)

# ------------------------------------------------
# 6. CREATE LAG FEATURES
# ------------------------------------------------
lags = [1,2,3,24,168]

# Creates columns:contain past load values.
for lag in lags:
    df[f"lag_{lag}"] = df["electric_load"].shift(lag)

df = df.dropna()

# ------------------------------------------------
# 7. DEFINE FEATURES
# ------------------------------------------------
features = [
    "hour","month","dayofweek",
    "irradiance","temperature","dewpoint",
    "specific_h","wind_speed",
    "hour_sin","hour_cos","month_sin","month_cos"
] + [f"lag_{l}" for l in lags]

X = df[features]
y = df["electric_load"]

# ------------------------------------------------
# 8. TRAIN TEST SPLIT
# ------------------------------------------------
split = int(len(df)*0.8)

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ------------------------------------------------
# 9. TRAIN MODEL
# ------------------------------------------------
model = xgb.XGBRegressor(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror"
)

model.fit(X_train, y_train)

# ------------------------------------------------
# 10. MODEL EVALUATION
# ------------------------------------------------
pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, pred))
print("RMSE:", rmse)

# ------------------------------------------------
# 11. PLOT PREDICTIONS
# ------------------------------------------------
plt.figure(figsize=(15,5))

plt.plot(y_test.index, y_test, label="Actual")
plt.plot(y_test.index, pred, label="Predicted")

plt.title("Electric Load Prediction")
plt.legend()

plt.gca().xaxis.set_major_locator(mdates.MonthLocator())
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%b"))

plt.show()

# ------------------------------------------------
# 12. FUTURE FORECAST (2022 Nov → 2023 Nov)
# ------------------------------------------------
future_index = pd.date_range(
    start="2022-11-01",
    end="2023-11-01 23:00:00",
    freq="H"
)

future = pd.DataFrame(index=future_index)

future["hour"] = future.index.hour
future["month"] = future.index.month
future["dayofweek"] = future.index.dayofweek

future["hour_sin"] = np.sin(2*np.pi*future["hour"]/24)
future["hour_cos"] = np.cos(2*np.pi*future["hour"]/24)

future["month_sin"] = np.sin(2*np.pi*future["month"]/12)
future["month_cos"] = np.cos(2*np.pi*future["month"]/12)

# Weather seasonal averages
weather_cols = ["irradiance","temperature","dewpoint","specific_h","wind_speed"]

for col in weather_cols:
    pattern = df.groupby([df.index.month, df.index.hour])[col].mean()
    future[col] = [
        pattern.loc[(t.month, t.hour)] for t in future.index
    ]
 # Assigns seasonal averages to future data.

# ------------------------------------------------
# 13. RECURSIVE FORECAST
# ------------------------------------------------
history = df.copy()
predictions = []

for t in future.index:

    for lag in lags:
        future.loc[t,f"lag_{lag}"] = history["electric_load"].iloc[-lag]

    Xf = future.loc[[t], model.feature_names_in_]

    yhat = model.predict(Xf)[0]

    predictions.append(yhat)

    history.loc[t,"electric_load"] = yhat

future["predicted_load"] = predictions

# ------------------------------------------------
# 14. FUTURE LOAD PLOT
# ------------------------------------------------
plt.figure(figsize=(14,6))

plt.plot(future.index, future["predicted_load"], color="purple")

plt.title("Predicted Load (2022 Nov → 2023 Nov)")
plt.ylabel("MW")

plt.gca().xaxis.set_major_locator(mdates.MonthLocator())
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%b"))

plt.show()

# ------------------------------------------------
# 15. SAVE PREDICTIONS
# ------------------------------------------------
future_save = future.copy()

future_save["YEAR"] = future_save.index.year
future_save["MO"] = future_save.index.month
future_save["DY"] = future_save.index.day
future_save["HR"] = future_save.index.hour

future_save = future_save[["YEAR","MO","DY","HR","predicted_load"]]

future_save.to_csv(
    r"C:\Users\HP\OneDrive\Pictures\Desktop\jaihanuman\data\predicted_load_2022_2023.csv",
    index=False
)

print("Prediction CSV saved")

# ----------------------------------------------------------
# OPTIMIZATION (3 GENERATORS)
# ----------------------------------------------------------

# import pandas as pd
from pyomo.environ import *

# ----------------------------------------------------------
# 1. LOAD PREDICTED LOAD DATA
# ----------------------------------------------------------

path = r"C:\Users\HP\OneDrive\Pictures\Desktop\jaihanuman\predicted_load_2022-23.csv"

df = pd.read_csv(path)

# system demand
P_demand = df["predicted_load"].mean()

print("System Demand (MW):", P_demand)

# ----------------------------------------------------------
# 2. CREATE PYOMO MODEL
# ----------------------------------------------------------

model = ConcreteModel()

# generator set
model.G = RangeSet(1,3)

# ----------------------------------------------------------
# 3. GENERATOR DATA
# ----------------------------------------------------------

# cost coefficients ($/MW)
b = {1:6.5, 2:7.0, 3:7.5}

# fixed cost
c = {1:100, 2:120, 3:150}

# generator minimum limits
Pmin = {1:1000, 2:800, 3:500}

# generator maximum limits
Pmax = {1:30000, 2:25000, 3:20000}

# ----------------------------------------------------------
# 4. DECISION VARIABLES
# ----------------------------------------------------------

model.P = Var(model.G, within=NonNegativeReals)

# ----------------------------------------------------------
# 5. OBJECTIVE FUNCTION
# ----------------------------------------------------------

def cost_rule(model):

    return sum(
        b[g]*model.P[g] + c[g]
        for g in model.G
    )

model.cost = Objective(rule=cost_rule, sense=minimize)

# ----------------------------------------------------------
# 6. POWER BALANCE CONSTRAINT
# ----------------------------------------------------------

def balance_rule(model):

    return sum(model.P[g] for g in model.G) >= P_demand

model.balance = Constraint(rule=balance_rule)

# ----------------------------------------------------------
# 7. GENERATOR LIMITS
# ----------------------------------------------------------

model.limits = ConstraintList()

for g in model.G:

    model.limits.add(model.P[g] >= Pmin[g])
    model.limits.add(model.P[g] <= Pmax[g])

# ----------------------------------------------------------
# 8. SOLVER
# ----------------------------------------------------------

solver = SolverFactory(
    "cbc",
    executable=r"C:\CBC\bin\cbc.exe"
)

results = solver.solve(model)

# ----------------------------------------------------------
# 9. CHECK SOLVER STATUS
# ----------------------------------------------------------

if (results.solver.status == SolverStatus.ok) and \
   (results.solver.termination_condition == TerminationCondition.optimal):

    print("\nOptimal Generator Dispatch\n")

    for g in model.G:

        print(
            "Generator", g,
            "=",
            value(model.P[g]), # Displays power produced by each generator.
            "MW"
        )

    total_cost = value(model.cost)

    USD_TO_INR = 83

    print("\nTotal Cost (USD):", total_cost)
    print("Total Cost (INR): ₹", total_cost*USD_TO_INR)

else:

    print("Optimization failed")
    # print(results.solver.status)
    # print(results.solver.termination_condition)