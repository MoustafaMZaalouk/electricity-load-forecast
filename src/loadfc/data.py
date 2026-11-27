"""Download, verify and load UCI Individual Household Electric Power Consumption (one French household)."""
import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
SHA256 = "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"
TXT = "household_power_consumption.txt"
DATA_DIR = Path("data")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_data(data_dir=DATA_DIR):
    data_dir = Path(data_dir)
    if (data_dir / TXT).exists():
        return data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    zpath = data_dir / "power.zip"
    urllib.request.urlretrieve(URL, zpath)
    got = sha256_of(zpath)
    if got != SHA256:
        zpath.unlink()
        raise RuntimeError(f"checksum mismatch: expected {SHA256}, got {got}")
    with zipfile.ZipFile(zpath) as zf:
        if zf.namelist() != [TXT]:
            raise RuntimeError(f"unexpected archive members: {zf.namelist()}")
        zf.extract(TXT, data_dir)
    return data_dir


def load_hourly(data_dir=DATA_DIR):
    """Hourly mean of Global_active_power (kW). Hours with no valid minute stay NaN."""
    df = pd.read_csv(
        Path(data_dir) / TXT, sep=";", usecols=["Date", "Time", "Global_active_power"],
        na_values=["?"], dtype={"Global_active_power": "float32"},
    )
    ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    s = pd.Series(df["Global_active_power"].to_numpy(), index=ts, name="kw")
    hourly = s.resample("h").mean()
    return hourly.astype("float64")
