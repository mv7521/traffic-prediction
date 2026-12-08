import os
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

from generate_data import CITIES, main as make_data

st.set_page_config(page_title="Traffic Prediction - Street Coders", page_icon="🚦", layout="wide")

# ---------- AI THEME (colorful, light = sab kuch saaf dikhega) ----------
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 10% 5%, #c7d2fe 0%, transparent 40%),
                radial-gradient(circle at 90% 15%, #fbcfe8 0%, transparent 40%),
                radial-gradient(circle at 50% 100%, #a5f3fc 0%, transparent 45%),
                #f5f3ff;
    background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }
.stApp, .stApp p, .stApp label, .stApp li,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] p { color: #1e1b4b; }

/* Sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #4338ca 0%, #7c3aed 55%, #db2777 100%); }
[data-testid="stSidebar"] * { color: #ffffff !important; }
.side-card { background: rgba(255,255,255,0.18); border-radius: 12px; padding: 10px 14px; margin-top: 12px; }

/* Headings */
h1, h2, h3 { color: #3730a3 !important; font-weight: 800 !important; }

/* Hero banner */
.hero {
    padding: 28px 32px; border-radius: 20px; margin-bottom: 18px;
    background: linear-gradient(120deg, #06b6d4, #7c3aed, #ec4899);
    box-shadow: 0 8px 28px rgba(124,58,237,0.35);
}
.hero h1 { margin: 0; font-size: 2.2rem; color: #ffffff !important; -webkit-text-fill-color: #ffffff; }
.hero p { margin: 6px 0 0; color: #ffffff !important; font-size: 1.05rem; }

/* Metric cards */
[data-testid="stMetric"] {
    background: #ffffff; border: 2px solid #a78bfa; border-radius: 16px; padding: 16px;
    box-shadow: 0 6px 18px rgba(124,58,237,0.20);
}
[data-testid="stMetricValue"] { color: #7c3aed !important; }
[data-testid="stMetricLabel"] p { color: #475569 !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #06b6d4, #7c3aed, #ec4899);
    border: none; border-radius: 12px; font-weight: 700; padding: 0.5rem 1.4rem;
    box-shadow: 0 4px 14px rgba(124,58,237,0.45);
}
.stButton > button, .stButton > button p, .stDownloadButton > button, .stDownloadButton > button p { color: #ffffff !important; }
.stButton > button:hover { transform: scale(1.05); }

/* Chat */
[data-testid="stChatMessage"] { background: #ffffff; border: 1px solid #c4b5fd; border-radius: 14px; }
</style>
""", unsafe_allow_html=True)

def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)

# ---------- DATA + MODEL ----------
@st.cache_data
def load_data():
    if not os.path.exists("traffic_data.csv"):
        make_data()
    return pd.read_csv("traffic_data.csv")

@st.cache_resource
def train_model(df):
    city_list = sorted(df["city"].unique())
    X = pd.DataFrame({
        "city": df["city"].map({c: i for i, c in enumerate(city_list)}),
        "hour": df["hour"], "dayofweek": df["dayofweek"], "rainy": df["rainy"]})
    y = df["vehicles"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=1)
    model = RandomForestRegressor(n_estimators=120, random_state=1, n_jobs=-1).fit(Xtr, ytr)
    return model, city_list, r2_score(yte, model.predict(Xte))

df = load_data()
model, city_list, score = train_model(df)

def predict(city, hour, dow, rainy):
    X = pd.DataFrame([[city_list.index(city), hour, dow, int(rainy)]],
                     columns=["city", "hour", "dayofweek", "rainy"])
    return float(model.predict(X)[0])

def level_of(city, vehicles):
    ratio = vehicles / (CITIES[city][2] * 1.9)  # peak ke mukable ratio
    if ratio < 0.45: return "Low", "green"
    if ratio < 0.8: return "Medium", "orange"
    return "High", "red"

# ---------- SIDEBAR ----------
st.sidebar.title("🚦 Street Coders")
st.sidebar.caption("Mohit Verma & Saquib Kausar (CSE AI)")
page = st.sidebar.radio("Menu", ["🏠 Historical Data", "🔮 Traffic Predictor",
                                 "🚨 Emergency Dashboard", "💬 Chatbot"])
st.sidebar.markdown(f'<div class="side-card">🤖 Model accuracy (R²): <b>{score:.3f}</b></div>', unsafe_allow_html=True)

# ---------- PAGE 1 ----------
if page == "🏠 Historical Data":
    hero("🚦 Traffic Prediction using Historical Data", "🤖 AI-powered • Uttar Pradesh • Historical data se upcoming traffic ki prediction")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total records", f"{len(df):,}")
    c2.metric("Cities (UP)", df["city"].nunique())
    c3.metric("Days of data", df["date"].nunique())

    sel = st.multiselect("City chuno", city_list, default=["Lucknow", "Kanpur"])
    if sel:
        hourly = df[df["city"].isin(sel)].groupby(["hour", "city"])["vehicles"].mean().unstack()
        st.subheader("Average traffic by hour")
        st.line_chart(hourly)
        daily = df[df["city"].isin(sel)].groupby(["date", "city"])["vehicles"].sum().unstack()
        st.subheader("Daily total traffic")
        st.area_chart(daily)
    st.subheader("Raw data")
    st.dataframe(df.head(500), width="stretch")
    st.download_button("⬇️ CSV download", df.to_csv(index=False), "traffic_data.csv")

# ---------- PAGE 2 ----------
elif page == "🔮 Traffic Predictor":
    hero("🔮 AI Traffic Predictor", "City, time aur mausam chuno — AI batayega traffic kaisa rahega")
    c1, c2, c3, c4 = st.columns(4)
    city = c1.selectbox("City", city_list, index=city_list.index("Lucknow"))
    date = c2.date_input("Date", dt.date.today())
    hour = c3.slider("Hour (0-23)", 0, 23, 9)
    rainy = c4.checkbox("Baarish ho rahi hai?")
    if st.button("Predict karo", type="primary"):
        v = predict(city, hour, date.weekday(), rainy)
        lvl, col = level_of(city, v)
        st.success(f"{city} me {date} ko {hour}:00 baje approx **{int(v)} vehicles/hour** — Traffic: **{lvl}**")
        hours = list(range(24))
        preds = [predict(city, h, date.weekday(), rainy) for h in hours]
        st.subheader("Poore din ka forecast")
        st.line_chart(pd.DataFrame({"vehicles": preds}, index=hours))
        best = hours[int(np.argmin(preds))]
        worst = hours[int(np.argmax(preds))]
        st.info(f"✅ Sabse kam traffic: {best}:00 baje   |   ⚠️ Sabse zyada traffic: {worst}:00 baje")

# ---------- PAGE 3 ----------
elif page == "🚨 Emergency Dashboard":
    hero("🚨 AI Emergency Dashboard", "Live-style traffic map aur emergency vehicles ke liye smart alerts")
    now = dt.datetime.now()
    c1, c2 = st.columns(2)
    hour = c1.slider("Time (hour)", 0, 23, now.hour)
    rainy = c2.checkbox("Baarish", key="r2")

    rows = []
    for city in city_list:
        v = predict(city, hour, now.weekday(), rainy)
        lvl, col = level_of(city, v)
        rows.append((city, int(v), lvl, col))
    res = pd.DataFrame(rows, columns=["City", "Vehicles/hr", "Level", "col"])

    m = folium.Map(location=[26.8, 80.9], zoom_start=6, tiles=None)
    folium.TileLayer(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr="&copy; OpenStreetMap contributors", name="OpenStreetMap", max_zoom=19,
    ).add_to(m)
    for city, v, lvl, col in rows:
        lat, lon, _ = CITIES[city]
        folium.CircleMarker([lat, lon], radius=12, color=col, fill=True, fill_opacity=0.7,
                            popup=f"{city}: {lvl} ({v} veh/hr)", tooltip=city).add_to(m)
    st_folium(m, height=450, width=None, returned_objects=[])

    high = res[res["Level"] == "High"]["City"].tolist()
    if high:
        st.error("🔴 High traffic alert: " + ", ".join(high))
    else:
        st.success("Abhi kisi city me High traffic nahi hai.")
    st.dataframe(res.drop(columns="col").sort_values("Vehicles/hr", ascending=False), width="stretch")

    st.subheader("🚑 Emergency vehicle ke liye best time")
    ecity = st.selectbox("City", city_list, key="ec")
    etype = st.selectbox("Emergency type", ["Ambulance", "Fire Brigade", "Police"])
    preds = {h: predict(ecity, h, now.weekday(), rainy) for h in range(24)}
    if st.button("Suggest route timing"):
        v_now = preds[hour]
        lvl, _ = level_of(ecity, v_now)
        nxt = sorted(range(hour, 24), key=lambda h: preds[h])[:1] or [hour]
        if lvl == "High":
            st.warning(f"{etype}: {ecity} me abhi traffic High hai. Main road avoid karo, side/bypass route lo. "
                       f"Agar planned movement hai to {nxt[0]}:00 baje traffic kam hoga.")
        else:
            st.success(f"{etype}: {ecity} me abhi traffic {lvl} hai — main route clear lag raha hai.")

# ---------- PAGE 4 ----------
else:
    hero("💬 Multilingual Traffic Chatbot", "English • हिन्दी • Hinglish — traffic ke baare me kuch bhi poochho")
    lang = st.radio("Language", ["English", "हिन्दी", "Hinglish"], horizontal=True)
    T = {
        "English": "Traffic in {c} at {h}:00 is **{l}** (~{v} vehicles/hour).",
        "हिन्दी": "{c} में {h}:00 बजे ट्रैफिक **{l}** है (लगभग {v} वाहन/घंटा)।",
        "Hinglish": "{c} me {h}:00 baje traffic **{l}** hai (approx {v} vehicles/hour).",
    }
    LV = {"English": {"Low": "Low", "Medium": "Medium", "High": "High"},
          "हिन्दी": {"Low": "कम", "Medium": "मध्यम", "High": "ज़्यादा"},
          "Hinglish": {"Low": "kam", "Medium": "medium", "High": "zyada"}}
    HI = {"लखनऊ": "Lucknow", "कानपुर": "Kanpur", "वाराणसी": "Varanasi", "बनारस": "Varanasi",
          "प्रयागराज": "Prayagraj", "आगरा": "Agra", "मेरठ": "Meerut", "गाज़ियाबाद": "Ghaziabad",
          "नोएडा": "Noida", "गोरखपुर": "Gorakhpur", "बरेली": "Bareilly", "अलीगढ़": "Aligarh",
          "मथुरा": "Mathura", "झांसी": "Jhansi", "मुरादाबाद": "Moradabad", "अयोध्या": "Ayodhya",
          "सहारनपुर": "Saharanpur"}
    NOCITY = {"English": "Please mention a UP city, e.g. 'traffic in Lucknow'.",
              "हिन्दी": "कृपया UP का शहर बताइए, जैसे 'लखनऊ में ट्रैफिक'।",
              "Hinglish": "Kisi UP city ka naam batao, jaise 'Lucknow me traffic kaisa hai'."}

    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, msg in st.session_state.chat:
        st.chat_message(role).markdown(msg)

    q = st.chat_input("Poocho: Lucknow me traffic kaisa hai?")
    if q:
        st.session_state.chat.append(("user", q))
        text = q.lower()
        city = next((c for c in city_list if c.lower() in text), None)
        if not city:
            city = next((en for hi, en in HI.items() if hi in q), None)
        hour = dt.datetime.now().hour
        for tok in text.replace(":", " ").split():
            if tok.isdigit() and 0 <= int(tok) <= 23:
                hour = int(tok)
        if city:
            v = predict(city, hour, dt.datetime.now().weekday(), False)
            lvl, _ = level_of(city, v)
            ans = T[lang].format(c=city, h=hour, l=LV[lang][lvl], v=int(v))
        else:
            ans = NOCITY[lang]
        st.session_state.chat.append(("assistant", ans))
        st.rerun()
