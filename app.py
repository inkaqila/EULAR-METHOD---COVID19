from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = "covid_19_indonesia_time_series_all.csv"
DATA_PATH = os.path.join(BASE_DIR, DATA_FILE)


def load_series():
    """
    Ambil time-series kasus aktif Indonesia dari dataset Kaggle Hendratno.
    Kolom yang dipakai: Date, Location, Total Active Cases
    """
    df = pd.read_csv(DATA_PATH)

    # filter nasional
    df = df[df["Location"] == "Indonesia"].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")

    # kasus aktif (I_data)
    y = df["Total Active Cases"].fillna(0).astype(float).values
    t_labels = df["Date"].dt.strftime("%Y-%m-%d").values
    return t_labels, y


def euler_logistic(t0, y0, h, steps, r, K):
    """
    Model logistik: dP/dt = r P (1 - P/K)
    Euler: P_{n+1} = P_n + h * r*P_n*(1 - P_n/K)
    """
    t_vals = [t0]
    y_vals = [y0]

    t = t0
    y = float(y0)

    # biar aman dari K=0 dan nilai negatif
    K = max(float(K), 1.0)

    for _ in range(steps):
        dydt = r * y * (1.0 - (y / K))
        y = y + h * dydt

        # clamp biar tidak negatif & tidak lewat jauh
        if y < 0:
            y = 0.0
        # kalau lewat K, boleh clamp ke K (opsional, biar stabil)
        if y > K:
            y = K

        t = t + h
        t_vals.append(t)
        y_vals.append(y)

    return np.array(t_vals), np.array(y_vals)


def calc_mse(y_true, y_pred):
    n = min(len(y_true), len(y_pred))
    y_true = np.array(y_true[:n], dtype=float)
    y_pred = np.array(y_pred[:n], dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


@app.route("/", methods=["GET", "POST"])
def index():
    t_labels, y_true = load_series()

    # default params
    r = 0.05
    h = 1.0
    K = max(float(np.max(y_true) * 1.2), 1.0)  # default K sedikit di atas puncak data

    if request.method == "POST":
        try:
            r = float(request.form.get("r", r))
            h = float(request.form.get("h", h))
            K = float(request.form.get("K", K))
        except ValueError:
            pass

    steps = max(len(y_true) - 1, 1)

    # Euler Logistic
    _, y_sim = euler_logistic(t0=0, y0=y_true[0], h=h, steps=steps, r=r, K=K)

    # samakan panjang
    n = min(len(y_true), len(y_sim))
    t_plot = t_labels[:n].tolist()
    y_true_plot = y_true[:n].tolist()
    y_sim_plot = y_sim[:n].tolist()

    mse = calc_mse(y_true_plot, y_sim_plot)
    rmse = float(np.sqrt(mse))

    if request.method == "POST":
        return render_template(
            "result.html",
            t=t_plot,
            y_true=y_true_plot,
            y_sim=y_sim_plot,
            r=r,
            h=h,
            K=K,
            mse=mse,
            rmse=rmse
        )

    return render_template(
        "index.html",
        t=t_plot,
        y_true=y_true_plot,
        r=r,
        h=h,
        K=K
    )


if __name__ == "__main__":
    app.run(debug=True)
