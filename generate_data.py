"""Historical traffic data banata hai (90 din x 24 ghante x har city).
Real dataset mil jaye to bas traffic_data.csv replace kar dena (same columns rakhna)."""
import numpy as np
import pandas as pd

CITIES = {  # city: (lat, lon, base vehicles/hour)
    "Lucknow": (26.8467, 80.9462, 5000), "Kanpur": (26.4499, 80.3319, 4500),
    "Varanasi": (25.3176, 82.9739, 3800), "Prayagraj": (25.4358, 81.8463, 3500),
    "Agra": (27.1767, 78.0081, 3600), "Meerut": (28.9845, 77.7064, 3300),
    "Ghaziabad": (28.6692, 77.4538, 4800), "Noida": (28.5355, 77.3910, 5200),
    "Gorakhpur": (26.7606, 83.3732, 2800), "Bareilly": (28.3670, 79.4304, 2700),
    "Aligarh": (27.8974, 78.0880, 2500), "Mathura": (27.4924, 77.6737, 2300),
    "Jhansi": (25.4484, 78.5685, 2200), "Moradabad": (28.8386, 78.7733, 2600),
    "Ayodhya": (26.7922, 82.1998, 2000), "Saharanpur": (29.9680, 77.5510, 2100),
}

def hour_pattern(h):
    # subah 9 aur shaam 6 baje peak
    return 0.25 + 0.9*np.exp(-((h-9)**2)/6) + 1.0*np.exp(-((h-18)**2)/6) + 0.3*np.exp(-((h-13)**2)/10)

def level(ratio):
    return np.where(ratio < 0.45, "Low", np.where(ratio < 0.8, "Medium", "High"))

def main():
    rng = np.random.default_rng(42)
    days = pd.date_range("2026-09-01", periods=90, freq="D")
    rows = []
    for city, (lat, lon, base) in CITIES.items():
        for d in days:
            rainy = int(rng.random() < 0.2)
            for h in range(24):
                weekend = 0.8 if d.dayofweek >= 5 else 1.0
                v = base * hour_pattern(h) * weekend * (1.15 if rainy else 1.0)
                v *= rng.normal(1, 0.07)
                rows.append((city, lat, lon, d.date(), h, d.dayofweek, rainy, int(v)))
    df = pd.DataFrame(rows, columns=["city","lat","lon","date","hour","dayofweek","rainy","vehicles"])
    df.to_csv("traffic_data.csv", index=False)
    print("traffic_data.csv ban gayi:", len(df), "rows")

if __name__ == "__main__":
    main()
