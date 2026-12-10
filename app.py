import os
import datetime as dt
import numpy as np
import pandas as pd
import requests
import streamlit as st
import folium
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

from generate_data import AREA_DF, main as make_data

st.set_page_config(page_title="Traffic Prediction - Street Coders", page_icon="🚦", layout="wide")
UA = {"User-Agent": "street-coders-traffic-college-project"}
AREAS = AREA_DF["area"].tolist()
LAT, LON = AREA_DF["lat"].values, AREA_DF["lon"].values
CAP = AREA_DF["base"].values * 1.5           # area ki peak capacity (ratio nikalne ke liye)
CITIES = sorted(AREA_DF["city"].unique())

# ---------- DATA + MODEL ----------
@st.cache_data
def load_data():
    if not os.path.exists("traffic_data.csv") or "area" not in pd.read_csv("traffic_data.csv", nrows=1).columns:
        make_data()
    return pd.read_csv("traffic_data.csv")

@st.cache_resource
def train_model(df):
    idx = {a: i for i, a in enumerate(AREAS)}
    agg = df.groupby(["area", "hour", "dayofweek", "rainy"], as_index=False)["vehicles"].mean()  # historical average
    X = pd.DataFrame({"a": agg["area"].map(idx), "hour": agg["hour"], "dayofweek": agg["dayofweek"], "rainy": agg["rainy"]})
    Xtr, Xte, ytr, yte = train_test_split(X, agg["vehicles"], test_size=0.2, random_state=1)
    m = RandomForestRegressor(n_estimators=100, random_state=1, n_jobs=-1).fit(Xtr, ytr)
    return m, r2_score(yte, m.predict(Xte))

df = load_data()
model, score = train_model(df)

def ratio_matrix(hours, dow, rain):
    """Har hour ke liye har area ka traffic ratio (AI prediction / capacity). Shape: (hours, areas)"""
    n = len(AREAS)
    X = pd.DataFrame({"a": np.tile(np.arange(n), len(hours)), "hour": np.repeat(hours, n), "dayofweek": dow, "rainy": int(rain)})
    return (model.predict(X).reshape(len(hours), n)) / CAP

def level(r):
    return ("Low", "green") if r < 0.35 else (("Medium", "orange") if r < 0.65 else ("High", "red"))

# ---------- ROUTING ----------
@st.cache_data(ttl=3600, show_spinner=False)
def get_routes(lat1, lon1, lat2, lon2):
    url = f"https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}"
    r = requests.get(url, params={"alternatives": "3", "overview": "full", "geometries": "geojson"}, headers=UA, timeout=25)
    r.raise_for_status()
    return r.json().get("routes", [])

@st.cache_data(ttl=86400, show_spinner=False)
def geocode(q):
    r = requests.get("https://nominatim.openstreetmap.org/search", headers=UA, timeout=15,
                     params={"q": q + ", Uttar Pradesh, India", "format": "json", "limit": 1})
    j = r.json()
    return (float(j[0]["lat"]), float(j[0]["lon"])) if j else None

def hav(lon1, lat1, lon2, lat2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))

def prep_route(r):
    pts = np.array(r["geometry"]["coordinates"])
    pts = pts[np.linspace(0, len(pts) - 1, min(len(pts), 90)).astype(int)]
    a, b = pts[:-1], pts[1:]
    mid = (a + b) / 2
    seg_km = hav(a[:, 0], a[:, 1], b[:, 0], b[:, 1])
    d = hav(mid[:, 0][:, None], mid[:, 1][:, None], LON[None, :], LAT[None, :])
    return dict(pts=pts, seg_km=seg_km + 1e-9, ai=d.argmin(1), dist=d.min(1), dur=r["duration"], km=r["distance"] / 1000)

def seg_ratio(R, ratios):
    w = np.exp(-R["dist"] / 3.0)                      # area se door ho to free-flow (0.25) maan lo
    return w * ratios[R["ai"]] + (1 - w) * 0.25

def ai_minutes(R, ratios):
    sr = seg_ratio(R, ratios)
    share = R["dur"] * R["seg_km"] / R["seg_km"].sum()
    return float((share * (1 + 1.2 * np.clip(sr - 0.25, 0, None))).sum() / 60)

# ---------- SIDEBAR ----------
st.sidebar.title("🚦 Street Coders")
st.sidebar.caption("Mohit Verma & Saquib Kausar (CSE AI)")
page = st.sidebar.radio("Menu", ["🏠 Historical Data", "🔮 Traffic Predictor", "🗺️ Route Planner",
                                 "🚨 Emergency Dashboard", "💬 Chatbot"])
st.sidebar.info(f"Model accuracy (R²): {score:.3f}")
today = dt.date.today()

# ---------- PAGE 1 ----------
if page == "🏠 Historical Data":
    st.title("🚦 Traffic Prediction using Historical Data")
    st.caption("Saara historical traffic data ek jagah. Isi data se AI model upcoming traffic predict karta hai.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records", f"{len(df):,}"); c2.metric("Cities", len(CITIES))
    c3.metric("Areas", len(AREAS)); c4.metric("Days of data", df["date"].nunique())
    sel = st.multiselect("City chuno", CITIES, default=["Lucknow", "Kanpur"])
    if sel:
        sub = df[df["city"].isin(sel)]
        st.subheader("Average traffic by hour")
        st.line_chart(sub.groupby(["hour", "city"])["vehicles"].mean().unstack())
        st.subheader("Sabse busy areas")
        top = sub.groupby("area")["vehicles"].mean().sort_values(ascending=False).head(10)
        st.bar_chart(top)
    st.subheader("Raw data")
    st.dataframe(df.head(500), width="stretch")
    st.download_button("⬇️ CSV download", df.to_csv(index=False), "traffic_data.csv")

# ---------- PAGE 2 ----------
elif page == "🔮 Traffic Predictor":
    st.title("🔮 AI Traffic Predictor")
    c1, c2, c3, c4, c5 = st.columns(5)
    city = c1.selectbox("City", CITIES, index=CITIES.index("Lucknow"))
    areas_c = AREA_DF[AREA_DF["city"] == city]["area"].tolist()
    area = c2.selectbox("Area", areas_c)
    date = c3.date_input("Date", today)
    hour = c4.slider("Hour (0-23)", 0, 23, 9)
    rainy = c5.checkbox("Baarish?")
    if st.button("Predict karo", type="primary"):
        i = AREAS.index(area)
        rm = ratio_matrix(list(range(24)), date.weekday(), rainy)[:, i]
        lvl, col = level(rm[hour])
        st.success(f"{area} me {date} ko {hour}:00 baje approx **{int(rm[hour] * CAP[i])} vehicles/hour** — Traffic: **{lvl}**")
        st.subheader("Poore din ka forecast")
        st.line_chart(pd.DataFrame({"vehicles": rm * CAP[i]}, index=range(24)))
        st.info(f"✅ Sabse kam traffic: {int(rm.argmin())}:00 baje   |   ⚠️ Sabse zyada: {int(rm.argmax())}:00 baje")

# ---------- PAGE 3 : ROUTE PLANNER ----------
elif page == "🗺️ Route Planner":
    st.title("🗺️ AI Route Planner")
    st.caption("Google Maps jaisa route, par traffic historical data se AI predict karta hai. Internet chahiye.")

    def picker(col, label, ci, ai, key):
        with col:
            st.markdown(f"**{label}**")
            mode = st.radio("Tareeka", ["Area list se", "Koi bhi jagah search karo"], horizontal=True, key=key + "m", label_visibility="collapsed")
            if mode == "Area list se":
                city = st.selectbox("City", CITIES, index=ci, key=key + "c")
                names = AREA_DF[AREA_DF["city"] == city]["area"].tolist()
                a = st.selectbox("Area", names, index=min(ai, len(names) - 1), key=key + "a")
                return a, (float(LAT[AREAS.index(a)]), float(LON[AREAS.index(a)]))
            q = st.text_input("Jagah ka naam (jaise: Lulu Mall Lucknow)", key=key + "q")
            try:
                return q, (geocode(q) if q else None)
            except Exception:
                st.error("Search nahi ho paya (internet check karo)."); return q, None

    c1, c2 = st.columns(2)
    (sname, spt) = picker(c1, "📍 Start", CITIES.index("Lucknow"), 0, "s")
    (ename, ept) = picker(c2, "🏁 Destination", CITIES.index("Lucknow"), 1, "e")
    d1, d2, d3 = st.columns(3)
    date = d1.date_input("Date", today); hour = d2.slider("Kitne baje nikalna hai?", 0, 23, dt.datetime.now().hour)
    rainy = d3.checkbox("Baarish?")

    if st.button("🚗 Route dikhao", type="primary"):
        if not spt or not ept:
            st.warning("Start aur destination dono sahi se chuno.")
        else:
            try:
                routes = get_routes(round(spt[0], 5), round(spt[1], 5), round(ept[0], 5), round(ept[1], 5))
                st.session_state["rt"] = dict(routes=routes, s=sname, e=ename, sp=spt, ep=ept)
            except Exception as ex:
                st.session_state.pop("rt", None); st.error(f"Route nahi mila (internet ya server dikkat): {ex}")

    rt = st.session_state.get("rt")
    if rt and rt["routes"]:
        R = [prep_route(r) for r in rt["routes"]]
        RM = ratio_matrix(list(range(24)), date.weekday(), rainy)
        mins = [ai_minutes(x, RM[hour]) for x in R]
        best = int(np.argmin(mins))
        if best != 0:
            st.warning(f"⚠️ Sabse chhota (normal) route par traffic zyada hai. AI ne **Route {best + 1}** suggest kiya — "
                       f"ye lagbhag **{mins[0] - mins[best]:.0f} min** bachayega.")
        elif len(R) > 1:
            st.success("✅ Main route sabse achha hai. Baaki routes alternate hain.")
        sr_best = seg_ratio(R[best], RM[hour]); avg = float((sr_best * R[best]["seg_km"]).sum() / R[best]["seg_km"].sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Distance", f"{R[best]['km']:.1f} km"); m2.metric("AI ETA", f"{mins[best]:.0f} min")
        m3.metric("Bina traffic", f"{R[best]['dur'] / 60:.0f} min"); m4.metric("Traffic", level(avg)[0])

        mid = [(rt["sp"][0] + rt["ep"][0]) / 2, (rt["sp"][1] + rt["ep"][1]) / 2]
        m = folium.Map(location=mid, zoom_start=11, tiles=None)
        folium.TileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", attr="&copy; OpenStreetMap contributors", name="OSM", max_zoom=19).add_to(m)
        for k, x in enumerate(R):                       # alternate routes (grey)
            if k != best:
                folium.PolyLine([[p[1], p[0]] for p in x["pts"]], color="#94a3b8", weight=5, opacity=0.8, dash_array="8",
                                tooltip=f"Route {k + 1}: {x['km']:.1f} km, {mins[k]:.0f} min").add_to(m)
        x = R[best]                                     # recommended route (traffic colours)
        for k in range(len(x["pts"]) - 1):
            folium.PolyLine([[x["pts"][k][1], x["pts"][k][0]], [x["pts"][k + 1][1], x["pts"][k + 1][0]]],
                            color=level(sr_best[k])[1], weight=8, opacity=0.95,
                            tooltip=f"Traffic: {level(sr_best[k])[0]}").add_to(m)
        folium.Marker(rt["sp"], tooltip="Start: " + rt["s"], icon=folium.Icon(color="green", icon="play")).add_to(m)
        folium.Marker(rt["ep"], tooltip="End: " + rt["e"], icon=folium.Icon(color="red", icon="flag")).add_to(m)
        if st.checkbox("Saare areas ka traffic bhi dikhao"):
            for i, a in enumerate(AREAS):
                folium.CircleMarker([LAT[i], LON[i]], radius=6, color=level(RM[hour][i])[1], fill=True, tooltip=a).add_to(m)
        allp = np.vstack([y["pts"] for y in R]); m.fit_bounds([[allp[:, 1].min(), allp[:, 0].min()], [allp[:, 1].max(), allp[:, 0].max()]])
        st_folium(m, height=520, width=None, returned_objects=[])
        st.caption("🟢 kam   🟠 medium   🔴 zyada traffic (recommended route par). Grey dashed = alternate routes.")

        tbl = pd.DataFrame([{"Route": f"Route {k + 1}" + (" ⭐ AI pick" if k == best else ""), "Distance (km)": round(y["km"], 1),
                             "Normal (min)": round(y["dur"] / 60), "AI ETA (min)": round(mins[k]),
                             "Traffic": level(float((seg_ratio(y, RM[hour]) * y["seg_km"]).sum() / y["seg_km"].sum()))[0]} for k, y in enumerate(R)])
        st.dataframe(tbl, width="stretch", hide_index=True)
        per_hour = [ai_minutes(R[best], RM[h]) for h in range(24)]
        st.subheader("Kis time nikalna best hai? (is route ke liye)")
        st.line_chart(pd.DataFrame({"Minutes": per_hour}, index=range(24)))
        st.info(f"✅ Sabse jaldi pahunchne ke liye {int(np.argmin(per_hour))}:00 baje nikalo (~{min(per_hour):.0f} min).")
    elif rt:
        st.error("In dono jagah ke beech road route nahi mila.")

# ---------- PAGE 4 ----------
elif page == "🚨 Emergency Dashboard":
    st.title("🚨 AI Emergency Dashboard")
    now = dt.datetime.now()
    c1, c2, c3 = st.columns(3)
    hour = c1.slider("Time (hour)", 0, 23, now.hour); rainy = c2.checkbox("Baarish")
    scope = c3.selectbox("Dekhna hai", ["Poora UP"] + CITIES)
    rm = ratio_matrix([hour], now.weekday(), rainy)[0]
    res = AREA_DF.assign(ratio=rm, Level=[level(r)[0] for r in rm], col=[level(r)[1] for r in rm])
    if scope != "Poora UP":
        res = res[res["city"] == scope]
    m = folium.Map(location=[res["lat"].mean(), res["lon"].mean()], zoom_start=6 if scope == "Poora UP" else 12, tiles=None)
    folium.TileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", attr="&copy; OpenStreetMap contributors", name="OSM", max_zoom=19).add_to(m)
    for r in res.itertuples():
        folium.CircleMarker([r.lat, r.lon], radius=9, color=r.col, fill=True, fill_opacity=0.75,
                            popup=f"{r.area}: {r.Level} ({int(r.ratio * 100)}% capacity)", tooltip=r.area).add_to(m)
    st_folium(m, height=450, width=None, returned_objects=[])
    high = res[res["Level"] == "High"]
    if len(high):
        st.error("🔴 High traffic areas: " + ", ".join(high["area"].tolist()))
    else:
        st.success("Abhi kisi area me High traffic nahi hai.")
    st.dataframe(res.sort_values("ratio", ascending=False)[["area", "type", "Level", "ratio"]].rename(columns={"ratio": "capacity used"}).head(15),
                 width="stretch", hide_index=True)
    st.info("🚑 Ambulance / Fire / Police ke liye best route chahiye to **Route Planner** page use karo — wo traffic se bachne wala route batata hai.")

# ---------- PAGE 5 ----------
else:
    st.title("💬 Multilingual Traffic Chatbot")
    lang = st.radio("Language", ["English", "हिन्दी", "Hinglish"], horizontal=True)
    T = {"English": "Traffic in {c} at {h}:00 is **{l}** (~{v} vehicles/hour).",
         "हिन्दी": "{c} में {h}:00 बजे ट्रैफिक **{l}** है (लगभग {v} वाहन/घंटा)।",
         "Hinglish": "{c} me {h}:00 baje traffic **{l}** hai (approx {v} vehicles/hour)."}
    LV = {"English": {"Low": "Low", "Medium": "Medium", "High": "High"}, "हिन्दी": {"Low": "कम", "Medium": "मध्यम", "High": "ज़्यादा"},
          "Hinglish": {"Low": "kam", "Medium": "medium", "High": "zyada"}}
    HI = {"लखनऊ": "Lucknow", "कानपुर": "Kanpur", "वाराणसी": "Varanasi", "बनारस": "Varanasi", "प्रयागराज": "Prayagraj", "आगरा": "Agra",
          "मेरठ": "Meerut", "गाज़ियाबाद": "Ghaziabad", "नोएडा": "Noida", "गोरखपुर": "Gorakhpur", "बरेली": "Bareilly", "अलीगढ़": "Aligarh",
          "मथुरा": "Mathura", "झांसी": "Jhansi", "मुरादाबाद": "Moradabad", "अयोध्या": "Ayodhya", "सहारनपुर": "Saharanpur"}
    NOCITY = {"English": "Please mention a UP city or area, e.g. 'traffic in Hazratganj'.", "हिन्दी": "कृपया UP का शहर या इलाका बताइए।",
              "Hinglish": "Kisi UP city ya area ka naam batao, jaise 'Hazratganj me traffic kaisa hai'."}
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, msg in st.session_state.chat:
        st.chat_message(role).markdown(msg)
    q = st.chat_input("Poocho: Hazratganj me traffic kaisa hai?")
    if q:
        st.session_state.chat.append(("user", q))
        text = q.lower()
        hour = dt.datetime.now().hour
        for tok in text.replace(":", " ").split():
            if tok.isdigit() and 0 <= int(tok) <= 23:
                hour = int(tok)
        rm = ratio_matrix([hour], dt.datetime.now().weekday(), False)[0]
        hits = AREA_DF[[n.lower() in text for n in AREA_DF["name"]]]
        place, idxs = None, []
        if len(hits):
            first = hits.iloc[0]; place = first["name"]; idxs = [AREAS.index(first["area"])]
        else:
            city = next((c for c in CITIES if c.lower() in text), None) or next((en for hi, en in HI.items() if hi in q), None)
            if city:
                place = city; idxs = AREA_DF.index[AREA_DF["city"] == city].tolist()
        if place:
            r = float(rm[idxs].mean()); v = int((rm[idxs] * CAP[idxs]).mean())
            ans = T[lang].format(c=place, h=hour, l=LV[lang][level(r)[0]], v=v)
        else:
            ans = NOCITY[lang]
        st.session_state.chat.append(("assistant", ans))
        st.rerun()
