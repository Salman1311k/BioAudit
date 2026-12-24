import random
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Hi Khadija ✨",
    page_icon="🎀",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Initialize session state
if "note_idx" not in st.session_state:
    st.session_state.note_idx = 0
if "magic_burst" not in st.session_state:
    st.session_state.magic_burst = 0
if "selected_treat" not in st.session_state:
    st.session_state.selected_treat = None

NOTES = [
    "Sending you a pocket full of sunshine, pink skies, and endless sparkles today 🌸💖",
    "Reminder: You're pure magic, sweetness, and grace wrapped into one ✨🎀",
    "Hope your day is as bright, lovely, and wonderful as your smile 🌷🍓",
    "Sprinkling extra fairy dust and happy vibes your way, Khadija 🦋💕",
    "Main character energy, always! Keep shining like the star you are 🌟💗",
]

TREATS = {
    "🎁 Mystery Gift": "Unwrapping all the love, surprises, and best wishes just for you! 🎁💖",
    "🎂 Birthday Cake": "Make the biggest wish, Khadija! Extra pink frosting included! 🎂✨",
    "🍓 Strawberries": "Sweet, fresh, and berry adorable — just like you! 🍓💕",
    "🧸 Plush Teddy": "Sending you the biggest, warmest virtual bear hug today! 🧸🌸",
}

burst_id = st.session_state.magic_burst

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Pacifico&family=Quicksand:wght@600;700&display=swap');

    /* Hide default Streamlit header/footer chrome */
    [data-testid="stHeader"], footer, #MainMenu {{
        visibility: hidden;
        height: 0;
    }}

    /* Animated pastel gradient backdrop */
    .stApp {{
        background: linear-gradient(-45deg, #ffd6e7, #ffeef6, #f3d9fa, #ffdeeb);
        background-size: 400% 400%;
        animation: bgShift 12s ease infinite;
        font-family: 'Quicksand', sans-serif;
    }}

    @keyframes bgShift {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}

    /* Frosted glass coquette card — widened to comfortably showcase BIG text */
    [data-testid="stMainBlockContainer"] {{
        max-width: 680px !important;
        margin: 2rem auto !important;
        padding: 2.8rem 2.4rem 2.4rem !important;
        background: rgba(255, 255, 255, 0.88) !important;
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        border-radius: 38px !important;
        border: 3.5px solid #ffffff !important;
        outline: 2.5px dashed rgba(240, 101, 149, 0.45);
        outline-offset: -14px;
        box-shadow:
            0 22px 55px rgba(214, 51, 108, 0.18),
            0 0 0 10px rgba(255, 222, 235, 0.55);
        color: #862e59 !important;
    }}

    [data-testid="stMainBlockContainer"] p,
    [data-testid="stMainBlockContainer"] span,
    [data-testid="stMainBlockContainer"] label {{
        font-family: 'Quicksand', sans-serif !important;
    }}

    /* Top floating bow badge */
    .bow-wrap {{
        text-align: center;
        margin-bottom: 10px;
    }}
    .bow-badge {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 74px;
        height: 74px;
        border-radius: 50%;
        background: linear-gradient(135deg, #ff85b3, #f06595);
        font-size: 38px;
        border: 4px solid #ffffff;
        box-shadow: 0 10px 24px rgba(240, 101, 149, 0.38);
        animation: bounceBow 2.6s ease-in-out infinite;
    }}
    @keyframes bounceBow {{
        0%, 100% {{ transform: translateY(0) rotate(-5deg); }}
        50% {{ transform: translateY(-7px) rotate(5deg); }}
    }}

    /* Sweet pill tag — BIG */
    .pill-tag {{
        text-align: center;
        margin: 12px 0 8px;
    }}
    .pill-tag span {{
        display: inline-block;
        background: #ffdeeb;
        color: #d6336c !important;
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 1.6px;
        text-transform: uppercase;
        padding: 8px 22px;
        border-radius: 999px;
        box-shadow: 0 4px 12px rgba(240, 101, 149, 0.16);
    }}

    /* EXTRA BIG cursive gradient title */
    .hero-title {{
        font-family: 'Pacifico', cursive !important;
        font-size: clamp(3.6rem, 9vw, 4.7rem);
        line-height: 1.22;
        text-align: center;
        margin: 10px 0 18px;
        background: linear-gradient(135deg, #e64980 0%, #f783ac 48%, #be4bdb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        filter: drop-shadow(0 4px 8px rgba(230, 73, 128, 0.22));
        animation: floatTitle 3.4s ease-in-out infinite;
    }}
    @keyframes floatTitle {{
        0%, 100% {{ transform: translateY(0); }}
        50% {{ transform: translateY(-5px); }}
    }}

    /* BIG Birthday Highlight Banner */
    .birthday-banner {{
        background: linear-gradient(135deg, #ffdeeb 0%, #f3d9fa 100%);
        border: 2.5px solid #f06595;
        border-radius: 26px;
        padding: 22px 24px;
        text-align: center;
        margin: 12px 0 18px;
        box-shadow:
            0 10px 24px rgba(240, 101, 149, 0.18),
            inset 0 0 16px rgba(255, 255, 255, 0.8);
    }}
    .birthday-emoji {{
        font-size: 2rem;
        margin-bottom: 6px;
        letter-spacing: 6px;
    }}
    .birthday-text {{
        color: #b5175c !important;
        font-size: clamp(1.5rem, 4vw, 1.85rem);
        font-weight: 700;
        line-height: 1.4;
        margin: 0;
    }}

    /* BIG Sweet note box */
    .note-card {{
        background: linear-gradient(135deg, #fff5f9, #fdf2ff);
        border: 2px solid #fcc2d7;
        border-radius: 24px;
        padding: 20px 24px;
        text-align: center;
        color: #862e59 !important;
        font-size: clamp(1.3rem, 3.2vw, 1.5rem);
        font-weight: 700;
        line-height: 1.5;
        margin: 12px 0 20px;
        box-shadow: inset 0 0 14px rgba(255, 222, 235, 0.65);
    }}

    /* BIG Decorative divider */
    .cute-divider {{
        text-align: center;
        color: #f06595;
        font-size: 1.5rem;
        letter-spacing: 10px;
        margin: 8px 0 20px;
    }}

    /* BIG Section label */
    .section-label {{
        text-align: center;
        color: #a61e4d !important;
        font-weight: 700;
        font-size: 1.35rem;
        margin: 22px 0 12px;
    }}

    /* Style Streamlit buttons into BIG cute pink pills */
    div.stButton > button {{
        width: 100%;
        border-radius: 999px !important;
        font-family: 'Quicksand', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.25rem !important;
        padding: 0.85rem 1.4rem !important;
        min-height: 58px !important;
        transition: all 0.2s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
    }}
    div.stButton > button p {{
        font-size: 1.25rem !important;
        font-weight: 700 !important;
    }}

    /* Primary button */
    div.stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #ff7eb3 0%, #f06595 50%, #e64980 100%) !important;
        color: #ffffff !important;
        border: none !important;
        box-shadow: 0 10px 24px rgba(230, 73, 128, 0.35) !important;
    }}
    div.stButton > button[kind="primary"]:hover {{
        transform: translateY(-3px) scale(1.02) !important;
        box-shadow: 0 14px 28px rgba(230, 73, 128, 0.48) !important;
    }}

    /* Secondary buttons */
    div.stButton > button[kind="secondary"] {{
        background: #fff0f6 !important;
        color: #d6336c !important;
        border: 2px solid #faa2c1 !important;
    }}
    div.stButton > button[kind="secondary"]:hover {{
        background: #ffdeeb !important;
        border-color: #f06595 !important;
        transform: translateY(-2px) !important;
    }}

    /* BIG Treat reaction banner */
    .treat-box {{
        background: #fff0f6;
        border: 2px dashed #f06595;
        border-radius: 22px;
        padding: 18px 20px;
        text-align: center;
        color: #a61e4d !important;
        font-weight: 700;
        font-size: 1.35rem;
        line-height: 1.45;
        margin-top: 16px;
    }}

    /* Floating ambient + burst particles */
    .particle-layer {{
        position: fixed;
        inset: 0;
        pointer-events: none;
        overflow: hidden;
        z-index: 9999;
    }}
    .burst-item-{burst_id} {{
        position: absolute;
        bottom: -45px;
        animation: riseMagic_{burst_id} ease-out forwards;
        opacity: 0;
    }}
    @keyframes riseMagic_{burst_id} {{
        0% {{
            transform: translateY(0) scale(0.7) rotate(0deg);
            opacity: 0;
        }}
        15% {{
            opacity: 1;
        }}
        85% {{
            opacity: 0.95;
        }}
        100% {{
            transform: translateY(-108vh) scale(1.3) rotate(360deg);
            opacity: 0;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Particle shower
icons = ["💖", "✨", "🎀", "🌸", "🎂", "🎁", "💕", "🦋", "🌷", "🍓"]
count = 16 if burst_id == 0 else 36
particles_html = '<div class="particle-layer">'
for _ in range(count):
    icon = random.choice(icons)
    left = random.randint(2, 96)
    size = random.randint(22, 40)
    duration = round(random.uniform(3.2, 6.5), 2)
    delay = round(random.uniform(0.0, 1.4), 2)
    particles_html += (
        f'<div class="burst-item-{burst_id}" '
        f'style="left:{left}vw; font-size:{size}px; '
        f'animation-duration:{duration}s; animation-delay:{delay}s;">'
        f"{icon}</div>"
    )
particles_html += "</div>"
st.markdown(particles_html, unsafe_allow_html=True)

# Hero Card Content
st.markdown(
    """
    <div class="bow-wrap"><div class="bow-badge">🎀</div></div>
    <div class="pill-tag"><span>✨ Sweet Birthday Vibes ✨</span></div>
    <div class="hero-title">Hi Khadija!</div>
    <div class="birthday-banner">
        <div class="birthday-emoji">🎂 🎁 🎀</div>
        <p class="birthday-text">Hope you have figured out what you giving me for my birthday</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="note-card">{NOTES[st.session_state.note_idx]}</div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="cute-divider">🍓 🦋 🌷 🎂 🎁</div>', unsafe_allow_html=True)

# Main action buttons
col1, col2 = st.columns(2)
with col1:
    if st.button("Tap for Magic ✨", type="primary"):
        st.session_state.magic_burst += 1
        st.toast("Sending extra sparkles & birthday magic to Khadija! 💖🎂")
        st.rerun()

with col2:
    if st.button("New Sweet Note 💌", type="secondary"):
        st.session_state.note_idx = (st.session_state.note_idx + 1) % len(NOTES)
        st.session_state.magic_burst += 1
        st.rerun()

# Cute virtual treat picker
st.markdown(
    '<div class="section-label">Pick a virtual treat for Khadija 💕</div>',
    unsafe_allow_html=True,
)

t_cols = st.columns(2)
for idx, (label, message) in enumerate(TREATS.items()):
    with t_cols[idx % 2]:
        if st.button(label, key=f"treat_{idx}", type="secondary"):
            st.session_state.selected_treat = message
            st.session_state.magic_burst += 1
            st.rerun()

if st.session_state.selected_treat:
    st.markdown(
        f'<div class="treat-box">{st.session_state.selected_treat}</div>',
        unsafe_allow_html=True,
    )
