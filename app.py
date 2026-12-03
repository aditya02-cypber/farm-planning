# ============ STEP 1: LOAD MODULES ============
import difflib
import json
import logging
import re

import pandas as pd
import streamlit as st

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

# langchain>=1.0 provides create_agent; fall back to the older langgraph helper if needed.
try:
    from langchain.agents import create_agent

    def make_agent(llm, tools, system_prompt):
        return create_agent(model=llm, tools=tools, system_prompt=system_prompt)
except ImportError:  # pragma: no cover
    from langgraph.prebuilt import create_react_agent

    def make_agent(llm, tools, system_prompt):
        return create_react_agent(model=llm, tools=tools, prompt=system_prompt)

# Tried in this order. If one is busy or failing, the next one is used.
MODEL_CANDIDATES = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]

# Only the last N messages are sent to the model (keeps requests small; starts on a user turn).
MAX_HISTORY_MESSAGES = 19

# =============STEP 2: PAGE CONFIG & BACKGROUND=====================
st.set_page_config(
    page_title="Farm Planning & Profit Estimator",
    page_icon="🌾",
    layout="wide"
)

st.sidebar.title("SET API CONFIG")

# --- Background: sunrise over crop rows (free, Unsplash License, no attribution required) ---
BACKGROUND_IMAGE_URL = "https://images.unsplash.com/photo-1663263687797-c0d079b662b7?fm=jpg&q=80&w=2400&auto=format&fit=crop"

st.markdown(
    f"""
    <style>
    [data-testid="stAppViewContainer"] {{
        background-color: #1b2a1b;
        background-image: linear-gradient(rgba(10, 20, 10, 0.55), rgba(10, 20, 10, 0.65)),
                           url("{BACKGROUND_IMAGE_URL}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    [data-testid="stHeader"] {{ background: rgba(0, 0, 0, 0); }}
    [data-testid="stSidebar"] {{
        background-color: rgba(20, 30, 20, 0.75);
        backdrop-filter: blur(4px);
    }}
    .stApp, .stApp p, .stApp label, .stApp span {{ color: #f2f2ea; }}
    [data-testid="stChatMessage"] {{
        background-color: rgba(255, 255, 255, 0.9);
        border-radius: 12px;
    }}
    [data-testid="stChatMessage"] * {{ color: #1a1a1a !important; }}
    [data-testid="stChatMessage"] a {{ color: #0b5c1f !important; text-decoration: underline; }}
    [data-testid="stChatMessage"] code {{
        background-color: rgba(0, 0, 0, 0.06);
        color: #1a1a1a !important;
        padding: 1px 4px;
        border-radius: 4px;
    }}
    [data-testid="stAlert"] {{
        background-color: rgba(255, 255, 255, 0.92);
        border-radius: 12px;
    }}
    [data-testid="stAlert"] * {{ color: #1a1a1a !important; }}
    [data-testid="stMetric"] {{
        background-color: rgba(0, 0, 0, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 12px;
        padding: 12px;
    }}
    [data-testid="stMetric"] label,
    [data-testid="stMetric"] div,
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] *,
    [data-testid="stMetricDelta"] * {{
        color: #f2f2ea !important;
    }}
    [data-testid="stTabs"] button p {{ color: #f2f2ea; font-weight: 600; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌾 Farm Planning & Profit Estimator (AGR-02)")
st.caption("Agent + Calculator Tool · Season/Location Crop Recommendation · Profit Estimation")

GOOGLE_API_KEY = st.sidebar.text_input("GOOGLE_API_KEY", type="password").strip()

if st.sidebar.button("🗑️ Clear chat"):
    st.session_state.chat_history = []

# ==================== STEP 3: STATIC KNOWLEDGE BASE ====================
# Simple season/location -> crop suitability table.
CROP_DATA = {
    "kharif": {
        "north":  ["Rice", "Maize", "Cotton", "Soybean", "Arhar (Tur)", "Urad"],
        "south":  ["Rice", "Groundnut", "Sugarcane", "Millet", "Ragi", "Chilli"],
        "east":   ["Rice", "Jute", "Maize", "Urad"],
        "west":   ["Cotton", "Groundnut", "Bajra", "Arhar (Tur)", "Sesame"],
    },
    "rabi": {
        "north":  ["Wheat", "Mustard", "Barley", "Gram", "Potato", "Peas"],
        "south":  ["Sorghum (Jowar)", "Sunflower", "Gram", "Tomato"],
        "east":   ["Wheat", "Lentil", "Mustard", "Potato"],
        "west":   ["Wheat", "Gram", "Mustard", "Onion"],
    },
    "zaid": {
        "north":  ["Watermelon", "Cucumber", "Moong Dal"],
        "south":  ["Vegetables", "Fodder Crops"],
        "east":   ["Vegetables", "Moong Dal"],
        "west":   ["Watermelon", "Fodder Crops"],
    },
}

# Rough average market price (Rs/quintal) and yield (quintal/acre) reference table.
# NOTE: demo figures — update against current MSP / mandi prices before real use.
CROP_ECONOMICS = {
    "rice":        {"yield_per_acre": 22, "price_per_quintal": 2100},
    "maize":       {"yield_per_acre": 25, "price_per_quintal": 1900},
    "cotton":      {"yield_per_acre": 8,  "price_per_quintal": 6800},
    "soybean":     {"yield_per_acre": 10, "price_per_quintal": 4500},
    "groundnut":   {"yield_per_acre": 12, "price_per_quintal": 5500},
    "sugarcane":   {"yield_per_acre": 350,"price_per_quintal": 340},
    "millet":      {"yield_per_acre": 9,  "price_per_quintal": 2300},
    "jute":        {"yield_per_acre": 10, "price_per_quintal": 4800},
    "bajra":       {"yield_per_acre": 11, "price_per_quintal": 2100},
    "wheat":       {"yield_per_acre": 20, "price_per_quintal": 2275},
    "mustard":     {"yield_per_acre": 8,  "price_per_quintal": 5400},
    "barley":      {"yield_per_acre": 16, "price_per_quintal": 1850},
    "gram":        {"yield_per_acre": 9,  "price_per_quintal": 5335},
    "sorghum (jowar)": {"yield_per_acre": 10, "price_per_quintal": 3180},
    "sunflower":   {"yield_per_acre": 7,  "price_per_quintal": 6400},
    "lentil":      {"yield_per_acre": 7,  "price_per_quintal": 6425},
    "watermelon":  {"yield_per_acre": 90, "price_per_quintal": 800},
    "cucumber":    {"yield_per_acre": 60, "price_per_quintal": 900},
    "moong dal":   {"yield_per_acre": 6,  "price_per_quintal": 8500},
    "vegetables":  {"yield_per_acre": 70, "price_per_quintal": 1200},
    "fodder crops":{"yield_per_acre": 120,"price_per_quintal": 400},
    "potato":      {"yield_per_acre": 90, "price_per_quintal": 1100},
    "tomato":      {"yield_per_acre": 100,"price_per_quintal": 1500},
    "onion":       {"yield_per_acre": 90, "price_per_quintal": 1500},
    "peas":        {"yield_per_acre": 25, "price_per_quintal": 3000},
    "chilli":      {"yield_per_acre": 8,  "price_per_quintal": 12000},
    "arhar (tur)": {"yield_per_acre": 5,  "price_per_quintal": 7500},
    "urad":        {"yield_per_acre": 5,  "price_per_quintal": 7400},
    "ragi":        {"yield_per_acre": 8,  "price_per_quintal": 4300},
    "sesame":      {"yield_per_acre": 3,  "price_per_quintal": 9000},
}

# Common alternative names -> key in CROP_ECONOMICS.
CROP_ALIASES = {
    "paddy": "rice", "dhan": "rice",
    "corn": "maize", "makka": "maize",
    "peanut": "groundnut", "moongphali": "groundnut",
    "pearl millet": "bajra", "finger millet": "ragi", "mandua": "ragi",
    "chana": "gram", "chickpea": "gram", "bengal gram": "gram",
    "sorghum": "sorghum (jowar)", "jowar": "sorghum (jowar)",
    "sarson": "mustard", "rapeseed": "mustard",
    "masoor": "lentil", "masur": "lentil",
    "moong": "moong dal", "green gram": "moong dal", "mung": "moong dal",
    "tur": "arhar (tur)", "arhar": "arhar (tur)", "pigeon pea": "arhar (tur)", "toor": "arhar (tur)",
    "black gram": "urad", "urad dal": "urad",
    "soya": "soybean", "soyabean": "soybean", "soya bean": "soybean",
    "kapas": "cotton", "ganna": "sugarcane", "til": "sesame", "gehu": "wheat",
    "pea": "peas", "matar": "peas", "chili": "chilli", "mirch": "chilli",
    "aloo": "potato", "pyaz": "onion", "tamatar": "tomato",
    "sunflower seeds": "sunflower", "fodder": "fodder crops", "vegetable": "vegetables",
    "watermelons": "watermelon", "cucumbers": "cucumber",
}


def resolve_crop(name: str):
    """Map a user-typed crop name to a key in CROP_ECONOMICS (exact, alias, plural, or close spelling)."""
    key = re.sub(r"\s+", " ", name.strip().lower())
    if key in CROP_ECONOMICS:
        return key
    if key in CROP_ALIASES:
        return CROP_ALIASES[key]
    if key.endswith("s") and key[:-1] in CROP_ECONOMICS:
        return key[:-1]
    # Match against the name without brackets too, e.g. "arhar" -> "arhar (tur)".
    for k in CROP_ECONOMICS:
        if re.sub(r"\s*\(.*?\)", "", k).strip() == key:
            return k
    close = difflib.get_close_matches(key, list(CROP_ECONOMICS) + list(CROP_ALIASES), n=1, cutoff=0.8)
    if close:
        return CROP_ALIASES.get(close[0], close[0])
    return None

# ==================== STEP 4: CORE LOGIC (plain functions, reused by tools + UI) ====================
def estimate_profit(crop: str, land_acres: float, total_cost_rs: float,
                     yield_per_acre_override: float = 0, price_per_quintal_override: float = 0) -> dict:
    """Core profit-estimation logic.

    Raises ValueError for invalid inputs, or if the crop is unknown and both overrides
    are not supplied. An override only applies when it is greater than 0.
    """
    if land_acres <= 0:
        raise ValueError("land_acres must be greater than 0.")
    if total_cost_rs < 0:
        raise ValueError("total_cost_rs cannot be negative.")

    crop_key = resolve_crop(crop)
    econ = CROP_ECONOMICS.get(crop_key) if crop_key else None
    has_yield_override = yield_per_acre_override > 0
    has_price_override = price_per_quintal_override > 0
    if not econ and not (has_yield_override and has_price_override):
        raise ValueError(
            f"No default economic data for '{crop}'. Supply yield_per_acre_override (quintal/acre) and "
            f"price_per_quintal_override (Rs/quintal) for this crop, or pick one of: "
            f"{', '.join(c.title() for c in CROP_ECONOMICS)}."
        )

    yield_per_acre = yield_per_acre_override if has_yield_override else econ["yield_per_acre"]
    price_per_quintal = price_per_quintal_override if has_price_override else econ["price_per_quintal"]

    total_yield = yield_per_acre * land_acres
    gross_revenue = total_yield * price_per_quintal
    net_profit = gross_revenue - total_cost_rs
    # ROI is undefined when there is no cost.
    roi_pct = round(net_profit / total_cost_rs * 100, 2) if total_cost_rs > 0 else None

    return {
        "crop": crop,
        "matched_crop": crop_key if econ else "custom (user-supplied numbers)",
        "land_acres": land_acres,
        "assumed_yield_per_acre_quintal": yield_per_acre,
        "assumed_price_per_quintal_rs": price_per_quintal,
        "total_expected_yield_quintal": round(total_yield, 2),
        "gross_revenue_rs": round(gross_revenue, 2),
        "total_cost_rs": total_cost_rs,
        "net_profit_rs": round(net_profit, 2),
        "roi_percent": roi_pct,
    }


def _first_mention(candidates, text, pattern_fn):
    """Return the candidate that appears earliest in text (or None)."""
    best, best_pos = None, None
    for c in candidates:
        m = re.search(pattern_fn(c), text)
        if m and (best_pos is None or m.start() < best_pos):
            best, best_pos = c, m.start()
    return best


def offline_answer(question: str) -> str:
    """Answer simple questions from the local tables when Gemini is unavailable."""
    q = question.lower()
    parts = []

    season = _first_mention(CROP_DATA, q, lambda s: rf"(?<![\w-]){s}(?![\w-])")
    region = _first_mention(["north", "south", "east", "west"], q,
                            lambda r: rf"(?<![\w-]){r}(?:ern)?(?![\w-])")
    if season and region:
        parts.append(f"Recommended crops for **{season}** season in the **{region}**: "
                     f"{', '.join(CROP_DATA[season][region])}.")

    crop = _first_mention(list(CROP_ECONOMICS) + list(CROP_ALIASES), q,
                          lambda c: rf"\b{re.escape(c)}(?!\w)")
    acres = re.search(r"(\d+(?:\.\d+)?)\s*acres?\b", q)
    cost = (re.search(r"(?:₹|\brs\.?|\binr)\s*([\d,]+(?:\.\d+)?)", q)
            or re.search(r"\b(?:cost|budget|investment|invest)\s*(?:of|is|:)?\s*([\d,]+(?:\.\d+)?)", q))
    cost_value = cost.group(1).replace(",", "") if cost else ""
    if crop and acres and cost_value:
        try:
            r = estimate_profit(crop, float(acres.group(1)), float(cost_value))
            roi_text = f"{r['roi_percent']}%" if r["roi_percent"] is not None else "N/A"
            parts.append(f"Estimate for **{crop}** on {r['land_acres']} acres: revenue ₹{r['gross_revenue_rs']:,.0f}, "
                         f"net profit **₹{r['net_profit_rs']:,.0f}** (ROI {roi_text}). "
                         f"Based on average data, not a guarantee.")
        except ValueError as e:
            parts.append(str(e))

    if not parts:
        return ("I couldn't read that offline. Mention a season (kharif/rabi/zaid) and region "
                "(north/south/east/west), or a crop, acres and cost (e.g. rice, 3 acres, ₹40000).")
    return "\n\n".join(parts)


# ==================== STEP 5: LANGCHAIN TOOLS ====================
@tool
def crop_recommendation_tool(season: str, region: str) -> str:
    """Recommend suitable crops for a given cropping season and region.
    season must be one of: kharif, rabi, zaid.
    region must be one of: north, south, east, west."""
    season = season.strip().lower()
    region = region.strip().lower()
    crops = CROP_DATA.get(season, {}).get(region)
    if not crops:
        return f"No data found for season='{season}', region='{region}'. Valid seasons: kharif, rabi, zaid. Valid regions: north, south, east, west."
    return f"Recommended crops for {season} season in the {region} region: {', '.join(crops)}."


@tool
def profit_calculator_tool(crop: str, land_acres: float, total_cost_rs: float,
                            yield_per_acre_override: float = 0,
                            price_per_quintal_override: float = 0) -> str:
    """Estimate profit for growing a crop.
    crop: crop name (e.g. 'wheat', 'rice', 'cotton').
    land_acres: land area in acres.
    total_cost_rs: total estimated farming cost in rupees (seeds, labour, fertilizer, irrigation etc).
    yield_per_acre_override: optional, override default yield (quintal/acre).
    price_per_quintal_override: optional, override default market price (Rs/quintal)."""
    try:
        result = estimate_profit(crop, land_acres, total_cost_rs,
                                  yield_per_acre_override, price_per_quintal_override)
    except ValueError as e:
        return str(e)
    return json.dumps(result, indent=2)


TOOLS = [crop_recommendation_tool, profit_calculator_tool]


def extract_text(content) -> str:
    """Gemini 3.x can return message.content as a plain string OR a list of
    content blocks like {"type": "text", "text": "...", "extras": {...}}.
    Normalize either shape down to plain text for display."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p)
    return str(content)

# ==================== STEP 6: BUILD THE AGENT ====================
SYSTEM_PROMPT = """You are an agricultural planning assistant for Indian farmers.
You help with two things:
1. Recommending suitable crops for a season (kharif/rabi/zaid) and region (north/south/east/west) using crop_recommendation_tool.
2. Estimating farming profit using profit_calculator_tool (needs crop name, land in acres, total estimated cost in rupees).

Always use the tools for factual/numeric answers instead of guessing. The profit tool knows many common crops and
alternative names (e.g. paddy, jowar, chana). If it says a crop is unknown, ask the farmer for their expected yield
(quintal per acre) and selling price (Rs per quintal) and call the tool again with the override fields. If the user hasn't given enough
details ask a short clarifying question before calling a tool. Explain results in simple, farmer-friendly
language, and mention profit figures are estimates based on average data, not a guarantee."""

# No leading underscore on api_key: a changed key must build a new agent.
@st.cache_resource(show_spinner=False, max_entries=8)
def build_agent(api_key: str, model_name: str):
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        max_retries=2,
        timeout=45,
    )
    return make_agent(llm, TOOLS, SYSTEM_PROMPT)


def ask_agent(api_key: str, messages: list):
    """Return (answer, None) on success, or (None, error_text) if every model fails."""
    errors = []
    for model_name in MODEL_CANDIDATES:
        try:
            response = build_agent(api_key, model_name).invoke({"messages": messages})
            answer = extract_text(response["messages"][-1].content)
            if answer.strip():
                return answer, None
            errors.append(f"{model_name}: empty reply")
        except Exception as e:  # keep the app alive whatever the API does
            message = str(e).replace(api_key, "***")
            logging.warning("Gemini call failed for %s: %s", model_name, type(e).__name__)
            errors.append(f"{model_name}: {type(e).__name__}: {message[:300]}")
            if "API_KEY_INVALID" in message or "API key not valid" in message:
                break  # another model will not fix a bad key
    return None, "\n\n".join(errors)

# ==================== STEP 7: TABBED LAYOUT ====================
tab_chat, tab_calc = st.tabs(["💬 Chat Advisor", "🧮 Profit Calculator"])

# ---------- TAB 1: CHAT ADVISOR ----------
with tab_chat:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(extract_text(msg.content))

    user_question = st.chat_input(
        "e.g. What should I grow in kharif season in the north, and what's the profit on 3 acres of rice with ₹40000 cost?"
    )

    if user_question:
        if not GOOGLE_API_KEY:
            st.warning("Please add your GOOGLE_API_KEY in the sidebar first.")
        else:
            with st.chat_message("user"):
                st.write(user_question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    history_msgs = (st.session_state.chat_history
                                    + [HumanMessage(content=user_question)])[-MAX_HISTORY_MESSAGES:]
                    answer, error = ask_agent(GOOGLE_API_KEY, history_msgs)
                if error:
                    st.warning("Gemini is unavailable right now, so this answer comes from the built-in tables.")
                    answer = offline_answer(user_question)
                st.write(answer)
                if error:
                    with st.expander("Error details"):
                        st.code(error)

            st.session_state.chat_history.append(HumanMessage(content=user_question))
            st.session_state.chat_history.append(AIMessage(content=answer))

# ---------- TAB 2: PROFIT CALCULATOR (metrics + sensitivity chart + CSV export) ----------
with tab_calc:
    st.subheader("Profit Estimator")
    c1, c2, c3 = st.columns(3)
    with c1:
        calc_crop = st.text_input("Crop", value="wheat", key="calc_crop")
    with c2:
        calc_land = st.number_input("Land (acres)", min_value=0.1, value=2.0, step=0.5, key="calc_land")
    with c3:
        calc_cost = st.number_input("Total Cost (₹)", min_value=0.0, value=25000.0, step=1000.0, key="calc_cost")

    with st.expander("Crop not in the list? Enter your own yield & price (optional)"):
        o1, o2 = st.columns(2)
        with o1:
            calc_yield = st.number_input("Yield (quintal/acre) — 0 = use default", min_value=0.0, value=0.0, step=1.0, key="calc_yield")
        with o2:
            calc_price = st.number_input("Price (₹/quintal) — 0 = use default", min_value=0.0, value=0.0, step=100.0, key="calc_price")

    if st.button("Calculate Profit", type="primary"):
        try:
            result = estimate_profit(calc_crop, calc_land, calc_cost, calc_yield, calc_price)
            st.session_state["last_estimate"] = result
        except ValueError as e:
            st.error(str(e))

    if "last_estimate" in st.session_state:
        result = st.session_state["last_estimate"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Expected Yield", f"{result['total_expected_yield_quintal']} qtl")
        m2.metric("Gross Revenue", f"₹{result['gross_revenue_rs']:,.0f}")
        m3.metric("Net Profit", f"₹{result['net_profit_rs']:,.0f}")
        roi = result["roi_percent"]
        m4.metric("ROI", f"{roi:.1f}%" if roi is not None else "N/A")

        st.markdown("##### Profit Sensitivity to Market Price (±20%)")
        price = result["assumed_price_per_quintal_rs"]
        rows = []
        for pct in range(-20, 21, 5):
            adj_price = price * (1 + pct / 100)
            adj = estimate_profit(
                result["crop"], result["land_acres"], result["total_cost_rs"],
                yield_per_acre_override=result["assumed_yield_per_acre_quintal"],
                price_per_quintal_override=adj_price,
            )
            rows.append({"price_change_%": pct, "net_profit_rs": adj["net_profit_rs"]})
        sens_df = pd.DataFrame(rows).set_index("price_change_%")
        st.line_chart(sens_df)

        st.markdown("##### Download Report")
        report_df = pd.DataFrame([result])
        csv_bytes = report_df.to_csv(index=False).encode("utf-8")
        safe_name = re.sub(r"[^\w\-]+", "_", str(result["crop"]).strip()).strip("_") or "crop"
        st.download_button(
            "Download Estimate as CSV",
            data=csv_bytes,
            file_name=f"{safe_name}_profit_estimate.csv",
            mime="text/csv",
        )
    else:
        st.info("Enter your crop, land size, and cost above, then click Calculate Profit.")
