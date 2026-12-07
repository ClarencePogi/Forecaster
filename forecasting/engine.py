import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import RobustScaler
from tensorflow import keras
from tensorflow.keras import layers


def clean_numeric(series: pd.Series) -> pd.Series:
    """Strip currency symbols/commas and convert text numbers to floats."""
    return pd.to_numeric(
        series.astype(str).str.replace(r"[$,₱,]", "", regex=True),
        errors="coerce",
    )


def prepare_dataframe(df: pd.DataFrame, target_col: str, date_col: str | None, extra_cols: list[str]):
    """Clean numeric columns, parse dates (DD/MM/YYYY or ISO), and add time-of-day features."""
    cols = [target_col] + list(extra_cols)
    work_df = df.copy()

    for c in cols:
        work_df[c] = clean_numeric(work_df[c])

    dates = None
    if date_col:
        raw_dates = work_df[date_col].astype(str).str.strip()
        if raw_dates.str.contains("/").any():
            work_df[date_col] = pd.to_datetime(raw_dates, dayfirst=True, errors="coerce")
        else:
            work_df[date_col] = pd.to_datetime(raw_dates, errors="coerce")

        work_df = work_df.dropna(subset=[date_col]).sort_values(date_col)

    work_df = work_df.dropna(subset=cols).reset_index(drop=True)

    # Add cyclical time-of-day features automatically for sub-daily data (e.g. 5-min or hourly)
    time_features = []
    if date_col and len(work_df) > 1:
        dates = work_df[date_col]
        median_step = dates.diff().median()
        if pd.notna(median_step) and median_step < pd.Timedelta(days=1):
            minutes_in_day = dates.dt.hour * 60 + dates.dt.minute
            work_df["_sin_tod"] = np.sin(2 * np.pi * minutes_in_day / 1440.0)
            work_df["_cos_tod"] = np.cos(2 * np.pi * minutes_in_day / 1440.0)
            time_features = ["_sin_tod", "_cos_tod"]

    all_cols = cols + time_features
    values = work_df[all_cols].astype("float32").to_numpy()
    return values, dates, len(time_features)


def make_future_dates(dates: pd.Series, steps: int) -> pd.DatetimeIndex:
    """Generate future timestamps matching the historical frequency."""
    freq = pd.infer_freq(dates.iloc[-min(len(dates), 50):])
    if freq is None:
        freq = dates.diff().median()
    return pd.date_range(start=dates.iloc[-1], periods=steps + 1, freq=freq)[1:]


def make_windows(data: np.ndarray, lookback: int, horizon: int):
    """Build sliding input windows (X) and multi-step targets (y)."""
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + horizon, 0])
    return np.array(X), np.array(y)


def build_model(lookback: int, horizon: int, n_feat: int) -> keras.Model:
    """Build and compile the two-layer LSTM with Huber loss (spike-resistant)."""
    model = keras.Sequential([
        layers.Input(shape=(lookback, n_feat)),
        layers.LSTM(96, return_sequences=True),
        layers.Dropout(0.1),
        layers.LSTM(48),
        layers.Dropout(0.1),
        layers.Dense(32, activation="relu"),
        layers.Dense(horizon),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.Huber(delta=1.5),
    )
    return model


def accuracy_pct(actual: np.ndarray, pred: np.ndarray, eps: float = 1e-8):
    """Return 4 metrics: (wape_acc, wape, smape, mape) so near-zero values don't explode."""
    denom_wape = np.sum(np.abs(actual))
    wape = (np.sum(np.abs(actual - pred)) / max(denom_wape, eps)) * 100
    wape_acc = max(0.0, 100.0 - wape)

    denom_smape = (np.abs(actual) + np.abs(pred)) / 2.0
    mask_s = denom_smape > eps
    smape = (
        np.mean(np.abs(actual[mask_s] - pred[mask_s]) / denom_smape[mask_s]) * 100
        if np.any(mask_s)
        else wape
    )

    mask_m = np.abs(actual) > 1.0
    mape = (
        np.mean(np.abs((actual[mask_m] - pred[mask_m]) / actual[mask_m])) * 100
        if np.any(mask_m)
        else wape
    )
    return float(wape_acc), float(wape), float(smape), float(mape)


def directional_accuracy_pct(actual: np.ndarray, pred: np.ndarray, last: np.ndarray) -> float:
    """Calculate how often predicted direction matches actual direction."""
    return float(np.mean(np.sign(pred - last) == np.sign(actual - last)) * 100)


def run_forecast(
    df: pd.DataFrame,
    target_col: str,
    date_col: str | None = None,
    extra_cols: list[str] | None = None,
    lookback: int = 26,
    horizon: int = 12,
    epochs: int = 50,
    batch_size: int = 32,
    train_ratio: float = 0.8,
) -> dict:
    """Hold out the last `horizon` points, train on earlier data, compare real vs predicted, and forecast ahead."""
    extra_cols = extra_cols or []

    # Unpack all 3 returned values cleanly
    series, dates, n_time_feat = prepare_dataframe(df, target_col, date_col, extra_cols)
    n_feat = series.shape[1]

    if len(series) <= horizon + lookback:
        raise ValueError(
            f"Not enough rows ({len(series)}) to hold out {horizon} steps with lookback={lookback}."
        )

    # 1. Cut the last `horizon` rows as unseen real values to compare against predictions
    train_series = series[:-horizon]
    holdout_actual = series[-horizon:, 0]

    n_windows = len(train_series) - lookback - horizon + 1
    if n_windows < 50:
        raise ValueError(
            f"Not enough training rows ({len(train_series)}) after holding out {horizon} steps. "
            "Reduce lookback/horizon or upload a larger dataset."
        )

    split = int(n_windows * train_ratio)
    train_end = split + lookback + horizon - 1

    # Fit RobustScaler ONLY on the training portion
    scaler = RobustScaler()
    scaler.fit(train_series[:train_end])
    scaled_train = scaler.transform(train_series)
    scaled_full = scaler.transform(series)

    # Preserve cyclical sin/cos time features without rescaling
    if n_time_feat > 0:
        scaled_train[:, -n_time_feat:] = train_series[:, -n_time_feat:]
        scaled_full[:, -n_time_feat:] = series[:, -n_time_feat:]

    target_center = scaler.center_[0]
    target_scale = scaler.scale_[0] if scaler.scale_[0] > 1e-8 else 1.0

    def inv(arr):
        return arr * target_scale + target_center

    X, y = make_windows(scaled_train, lookback, horizon)

    # Relative scaling per window using median baseline & IQR (spike-resistant)
    n_signal_feat = n_feat - n_time_feat
    base = np.median(X[:, :, :n_signal_feat], axis=1)

    X_rel = X.copy()
    X_rel[:, :, :n_signal_feat] = X[:, :, :n_signal_feat] - base[:, None, :]

    q75 = np.percentile(X_rel[:split, :, :n_signal_feat], 75, axis=(0, 1))
    q25 = np.percentile(X_rel[:split, :, :n_signal_feat], 25, axis=(0, 1))
    dscale = np.maximum(q75 - q25, 1e-3)

    X_rel[:, :, :n_signal_feat] /= dscale
    y_rel = (y - base[:, :1]) / dscale[0]

    test_first = split + horizon
    X_train, y_train = X_rel[:split], y_rel[:split]
    X_test_rel, base_test = X_rel[test_first:], base[test_first:, 0]
    y_test = y[test_first:]

    model = build_model(lookback, horizon, n_feat)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4),
    ]
    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=0,
    )

    def predict(Xr, b):
        return inv(model.predict(Xr, verbose=0) * dscale[0] + b[:, None])

    # Evaluate on internal test split (unpack all 4 metrics)
    pred = predict(X_test_rel, base_test)
    actual = inv(y_test)
    last_actual = inv(X[test_first:, -1, 0])[:, None]

    rmse = float(np.sqrt(mean_squared_error(actual.ravel(), pred.ravel())))
    mae = float(mean_absolute_error(actual.ravel(), pred.ravel()))
    acc, wape, smape, mape = accuracy_pct(actual, pred)
    dir_acc = directional_accuracy_pct(actual, pred, last_actual)

    # 2. Predict the held-out last `horizon` steps (using the window right before the cut)
    w_holdout = scaled_train[-lookback:].copy()
    b_holdout = np.median(w_holdout[:, :n_signal_feat], axis=0)
    w_holdout[:, :n_signal_feat] = (w_holdout[:, :n_signal_feat] - b_holdout) / dscale
    holdout_pred = inv(
        model.predict(w_holdout[None], verbose=0) * dscale[0] + b_holdout[0]
    )[0]

    holdout_acc, holdout_wape, holdout_smape, holdout_mape = accuracy_pct(holdout_actual, holdout_pred)

    # 3. Predict true future steps beyond the full dataset
    w_future = scaled_full[-lookback:].copy()
    b_future = np.median(w_future[:, :n_signal_feat], axis=0)
    w_future[:, :n_signal_feat] = (w_future[:, :n_signal_feat] - b_future) / dscale
    future_values = inv(
        model.predict(w_future[None], verbose=0) * dscale[0] + b_future[0]
    )[0]

    if dates is not None:
        train_dates = dates.iloc[:-horizon]
        holdout_dates = dates.iloc[-horizon:]
        future_dates = make_future_dates(dates, horizon)
    else:
        train_dates = np.arange(len(train_series))
        holdout_dates = np.arange(len(train_series), len(series))
        future_dates = np.arange(len(series), len(series) + horizon)

    holdout_df = pd.DataFrame({
        "Date": holdout_dates.values if dates is not None else holdout_dates,
        f"Actual_{target_col}": holdout_actual,
        f"Predicted_{target_col}": holdout_pred,
    })

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        f"Predicted_{target_col}": future_values,
    })

    return {
        "train_dates": train_dates,
        "train_series": train_series[:, 0],
        "holdout_df": holdout_df,
        "forecast_df": forecast_df,
        "metrics": {
            "accuracy": acc,
            "wape": wape,
            "smape": smape,
            "mape": mape,
            "holdout_accuracy": holdout_acc,
            "holdout_mape": holdout_mape,
            "directional_accuracy": dir_acc,
            "rmse": rmse,
            "mae": mae,
        },
    }