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

# ---------- AI THEME (colorful) ----------
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 15% 10%, #1b2a6b 0%, transparent 40%),
                radial-gradient(circle at 85% 20%, #5b1a7a 0%, transparent 40%),
                radial-gradient(circle at 50% 100%, #0a4a6e 0%, transparent 45%),
                #0b1026;
    background-attachment: fixed;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #151b3d 0%, #2a1458 100%);
    border-right: 1px solid rgba(0,229,255,0.35);
}
h1, h2, h3 {
    background: linear-gradient(90deg, #00e5ff, #a855f7, #ff4ecd);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-weight: 800 !important;
}
[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(0,229,255,0.15), rgba(168,85,247,0.18));
    border: 1px solid rgba(0,229,255,0.45);
    border-radius: 16px; padding: 16px;
    box-shadow: 0 0 18px rgba(0,229,255,0.25);
}
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #00c6ff, #7b2ff7, #ff4ecd);
    color: white; border: none; border-radius: 12px; font-weight: 700;
    padding: 0.5rem 1.4rem; box-shadow: 0 0 16px rgba(123,47,247,0.6);
    transition: transform .15s;
}
.stButton > button:hover { transform: scale(1.05); color: white; }
[data-testid="stChatMessage"] {
    background: rgba(21,27,61,0.8); border: 1px solid rgba(168,85,247,0.4);
    border-radius: 14px;
}
.hero {
    padding: 28px 32px; border-radius: 20px; margin-bottom: 18px;
    background: linear-gradient(120deg, rgba(0,198,255,0.25), rgba(123,47,247,0.3), rgba(255,78,205,0.25));
    border: 1px solid rgba(0,229,255,0.5); box-shadow: 0 0 30px rgba(123,47,247,0.4);
}
.hero h1 { margin: 0; font-size: 2.4rem; }
.hero p { margin: 6px 0 0; color: #c9d6ff; font-size: 1.05rem; }

/* ---- text hamesha saaf dikhe (config.toml na bhi ho) ---- */
.stApp, .stApp p, .stApp label, .stApp li, .stApp span, .stApp div,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] p,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {
    color: #eaf0ff;
}
[data-testid="stHeader"] { background: transparent; }
[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"], input, textarea {
    background-color: #151b3d !important; color: #eaf0ff !important;
}
[data-baseweb="popover"] ul, [data-baseweb="menu"] { background-color: #151b3d !important; }
[data-baseweb="popover"] li { color: #eaf0ff !important; }
[data-testid="stChatInput"] textarea { color: #eaf0ff !important; }
[data-testid="stDataFrame"] { background: #151b3d; border-radius: 12px; }
.stButton > button, .stDownloadButton > button, .stButton > button p { color: white !important; }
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
st.sidebar.info(f"Model accuracy (R²): {score:.3f}")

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

    m = folium.Map(location=[26.8, 80.9], zoom_start=6, tiles="CartoDB dark_matter")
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
