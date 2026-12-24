import random
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Hi Khadija ✨",
    page_icon="🎀",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Initialize session state cleanly
if "note_idx" not in st.session_state:
    st.session_state.note_idx = 0
if "magic_burst" not in st.session_state:
    st.session_state.magic_burst = 0
if "selected_treat_title" not in st.session_state:
    st.session_state.selected_treat_title = None
if "selected_treat_msg" not in st.session_state:
    st.session_state.selected_treat_msg = None

NOTES = [
    "Sending you a pocket full of sunshine, pink skies, and endless sparkles today 🌸💖",
    "Reminder: You're pure magic, sweetness, and grace wrapped into one ✨🎀",
    "Hope your day is as bright, lovely, and wonderful as your smile 🌷🍓",
    "Sprinkling extra fairy dust and happy vibes your way, Khadija 🦋💕",
    "Main character energy, always! Keep shining like the star you are 🌟💗",
]

TREATS = [
    (
        "🎁 Mystery Gift",
        "🎁 Surprise Gift Unlocked!",
        "Unwrapping all the love, surprises, and best wishes just for you, Khadija! 🎁💖",
    ),
    (
        "🎂 Birthday Cake",
        "🎂 Sweetest Birthday Cake!",
        "Make the biggest wish, Khadija! Extra pink frosting and sprinkles included! 🎂✨",
    ),
    (
        "🍓 Strawberries",
        "🍓 Berry Sweet Treat!",
        "Sweet, fresh, and berry adorable — just like you! 🍓💕",
    ),
    (
        "🧸 Plush Teddy",
        "🧸 Warmest Bear Hug!",
        "Sending you the biggest, coziest virtual teddy bear hug today! 🧸🌸",
    ),
]


def trigger_magic():
    st.session_state.magic_burst += 1
    st.toast("Sending extra sparkles & birthday magic to Khadija! 💖✨")


def next_sweet_note():
    st.session_state.note_idx = (st.session_state.note_idx + 1) % len(NOTES)
    st.session_state.magic_burst += 1
    st.toast("New sweet note for Khadija! 💌🌸")


def pick_treat(title: str, message: str):
    st.session_state.selected_treat_title = title
    st.session_state.selected_treat_msg = message
    st.session_state.magic_burst += 1
    st.toast(f"{title} 💖")


burst_id = st.session_state.magic_burst

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Pacifico&family=Quicksand:wght@600;700&display=swap');

    /* Hide default Streamlit chrome */
    [data-testid="stHeader"], footer, #MainMenu {{
        visibility: hidden;
        height: 0;
    }}

    /* Dreamy pastel mesh base */
    .stApp {{
        background: radial-gradient(circle at 15% 20%, #ff9ebb 0%, transparent 45%),
                    radial-gradient(circle at 85% 25%, #d8b4fe 0%, transparent 48%),
                    radial-gradient(circle at 25% 85%, #ffc2d1 0%, transparent 50%),
                    radial-gradient(circle at 80% 80%, #f3c4fb 0%, transparent 45%),
                    linear-gradient(135deg, #ffe5ec 0%, #f8edeb 50%, #f3d5ff 100%);
        font-family: 'Quicksand', sans-serif;
        overflow-x: hidden;
    }}

    /* Heavy background bokeh blobs so the frosted glass visibly blurs rich colors */
    .bokeh-canvas {{
        position: fixed;
        inset: 0;
        pointer-events: none !important;
        overflow: hidden;
        z-index: 0;
    }}
    .bokeh-orb {{
        position: absolute;
        border-radius: 50%;
        filter: blur(55px);
        opacity: 0.78;
        animation: driftOrb 14s ease-in-out infinite alternate;
    }}
    .orb-1 {{
        width: 360px;
        height: 360px;
        background: #ff5d9e;
        top: -60px;
        left: -40px;
        animation-duration: 13s;
    }}
    .orb-2 {{
        width: 400px;
        height: 400px;
        background: #c77dff;
        top: 12%;
        right: -70px;
        animation-duration: 16s;
    }}
    .orb-3 {{
        width: 380px;
        height: 380px;
        background: #ff85a1;
        bottom: -80px;
        left: 12%;
        animation-duration: 15s;
    }}
    .orb-4 {{
        width: 320px;
        height: 320px;
        background: #ffacc5;
        top: 45%;
        left: 38%;
        animation-duration: 11s;
    }}
    .orb-5 {{
        width: 350px;
        height: 350px;
        background: #e0aaff;
        bottom: -40px;
        right: 8%;
        animation-duration: 14s;
    }}

    @keyframes driftOrb {{
        0% {{ transform: translate(0px, 0px) scale(1); }}
        50% {{ transform: translate(35px, -30px) scale(1.12); }}
        100% {{ transform: translate(-25px, 25px) scale(0.95); }}
    }}

    /* SUPER BLUR Main Frosted Glass Container */
    [data-testid="stMainBlockContainer"] {{
        max-width: 720px !important;
        margin: 1.8rem auto !important;
        padding: 2.8rem 2.5rem 2.5rem !important;
        background: rgba(255, 255, 255, 0.36) !important;
        backdrop-filter: blur(46px) saturate(190%) !important;
        -webkit-backdrop-filter: blur(46px) saturate(190%) !important;
        border-radius: 42px !important;
        border: 2px solid rgba(255, 255, 255, 0.82) !important;
        box-shadow:
            0 28px 70px rgba(190, 24, 93, 0.22),
            inset 0 2px 3px rgba(255, 255, 255, 0.95),
            inset 0 -4px 18px rgba(255, 182, 213, 0.35) !important;
        color: #701a45 !important;
        position: relative;
        z-index: 5;
    }}

    [data-testid="stMainBlockContainer"] p,
    [data-testid="stMainBlockContainer"] span,
    [data-testid="stMainBlockContainer"] label {{
        font-family: 'Quicksand', sans-serif !important;
    }}

    /* Top Frosted Glass Header Strip */
    .glass-top-bar {{
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
        margin-bottom: 10px;
    }}
    .glass-emblem {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 68px;
        height: 68px;
        border-radius: 24px;
        background: rgba(255, 255, 255, 0.52);
        backdrop-filter: blur(28px);
        -webkit-backdrop-filter: blur(28px);
        border: 2px solid rgba(255, 255, 255, 0.9);
        font-size: 36px;
        box-shadow:
            0 10px 24px rgba(214, 51, 108, 0.2),
            inset 0 1px 2px rgba(255, 255, 255, 0.95);
        animation: gentleTilt 3s ease-in-out infinite;
    }}
    @keyframes gentleTilt {{
        0%, 100% {{ transform: rotate(-4deg) translateY(0); }}
        50% {{ transform: rotate(4deg) translateY(-5px); }}
    }}

    .glass-chip {{
        background: rgba(255, 255, 255, 0.48);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        border: 1.5px solid rgba(255, 255, 255, 0.85);
        color: #b5175c !important;
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 1.8px;
        text-transform: uppercase;
        padding: 10px 22px;
        border-radius: 999px;
        box-shadow: 0 8px 20px rgba(214, 51, 108, 0.14);
    }}

    /* EXTRA BIG Glowing Cursive Title */
    .hero-title {{
        font-family: 'Pacifico', cursive !important;
        font-size: clamp(3.8rem, 9.5vw, 5.1rem);
        line-height: 1.22;
        text-align: center;
        margin: 8px 0 20px;
        background: linear-gradient(135deg, #c9184a 0%, #ff4d8d 50%, #9d4edd 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        filter: drop-shadow(0 4px 12px rgba(255, 255, 255, 0.85))
                drop-shadow(0 6px 16px rgba(201, 24, 74, 0.25));
        animation: floatTitle 3.6s ease-in-out infinite;
    }}
    @keyframes floatTitle {{
        0%, 100% {{ transform: translateY(0); }}
        50% {{ transform: translateY(-5px); }}
    }}

    /* SUPER BLUR Frosted Birthday Spotlight Card */
    .birthday-glass-card {{
        background: rgba(255, 255, 255, 0.44);
        backdrop-filter: blur(34px) saturate(180%);
        -webkit-backdrop-filter: blur(34px) saturate(180%);
        border: 2px solid rgba(255, 255, 255, 0.88);
        border-radius: 30px;
        padding: 24px 26px;
        text-align: center;
        margin: 14px 0 18px;
        box-shadow:
            0 16px 36px rgba(201, 24, 74, 0.18),
            inset 0 2px 3px rgba(255, 255, 255, 0.95);
    }}
    .birthday-icons {{
        font-size: 2.1rem;
        letter-spacing: 8px;
        margin-bottom: 8px;
    }}
    .birthday-text {{
        color: #9d174d !important;
        font-size: clamp(1.55rem, 4vw, 1.95rem);
        font-weight: 700;
        line-height: 1.38;
        margin: 0;
        text-shadow: 0 1px 12px rgba(255, 255, 255, 0.9);
    }}

    /* SUPER BLUR Frosted Sweet Note Card */
    .note-glass-card {{
        background: rgba(255, 255, 255, 0.38);
        backdrop-filter: blur(30px) saturate(170%);
        -webkit-backdrop-filter: blur(30px) saturate(170%);
        border: 1.5px solid rgba(255, 255, 255, 0.8);
        border-radius: 26px;
        padding: 20px 24px;
        text-align: center;
        color: #701a45 !important;
        font-size: clamp(1.32rem, 3.3vw, 1.55rem);
        font-weight: 700;
        line-height: 1.5;
        margin: 12px 0 22px;
        box-shadow:
            0 10px 26px rgba(190, 24, 93, 0.12),
            inset 0 1px 2px rgba(255, 255, 255, 0.9);
        text-shadow: 0 1px 10px rgba(255, 255, 255, 0.85);
    }}

    /* Frosted Section Header */
    .section-glass-header {{
        background: rgba(255, 255, 255, 0.35);
        backdrop-filter: blur(22px);
        -webkit-backdrop-filter: blur(22px);
        border: 1.5px solid rgba(255, 255, 255, 0.78);
        border-radius: 999px;
        padding: 10px 22px;
        text-align: center;
        color: #9d174d !important;
        font-weight: 700;
        font-size: 1.38rem;
        margin: 24px 0 16px;
        box-shadow: 0 6px 18px rgba(190, 24, 93, 0.1);
        text-shadow: 0 1px 8px rgba(255, 255, 255, 0.85);
    }}

    /* BIG Frosted Glass Pill Buttons */
    div.stButton {{
        position: relative !important;
        z-index: 20 !important;
    }}
    div.stButton > button {{
        width: 100% !important;
        border-radius: 999px !important;
        font-family: 'Quicksand', sans-serif !important;
        font-weight: 700 !important;
        font-size: 1.25rem !important;
        padding: 0.9rem 1.4rem !important;
        min-height: 62px !important;
        cursor: pointer !important;
        pointer-events: auto !important;
        backdrop-filter: blur(26px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(26px) saturate(180%) !important;
        transition: all 0.22s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
    }}
    div.stButton > button p {{
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        margin: 0 !important;
    }}

    /* Primary Frosted Rose-Glow Button */
    div.stButton > button[kind="primary"],
    div.stButton > button[data-testid="stBaseButton-primary"] {{
        background: linear-gradient(135deg, rgba(255, 77, 141, 0.82), rgba(214, 51, 108, 0.88)) !important;
        color: #ffffff !important;
        border: 2px solid rgba(255, 255, 255, 0.85) !important;
        box-shadow:
            0 12px 28px rgba(214, 51, 108, 0.34),
            inset 0 1px 2px rgba(255, 255, 255, 0.8) !important;
    }}
    div.stButton > button[kind="primary"] p,
    div.stButton > button[data-testid="stBaseButton-primary"] p {{
        color: #ffffff !important;
    }}
    div.stButton > button[kind="primary"]:hover,
    div.stButton > button[data-testid="stBaseButton-primary"]:hover {{
        transform: translateY(-3px) scale(1.02) !important;
        box-shadow: 0 16px 34px rgba(214, 51, 108, 0.45) !important;
    }}

    /* Secondary Frosted Milky Glass Buttons */
    div.stButton > button[kind="secondary"],
    div.stButton > button[data-testid="stBaseButton-secondary"] {{
        background: rgba(255, 255, 255, 0.48) !important;
        color: #9d174d !important;
        border: 2px solid rgba(255, 255, 255, 0.88) !important;
        box-shadow:
            0 8px 22px rgba(190, 24, 93, 0.14),
            inset 0 1px 2px rgba(255, 255, 255, 0.95) !important;
    }}
    div.stButton > button[kind="secondary"] p,
    div.stButton > button[data-testid="stBaseButton-secondary"] p {{
        color: #9d174d !important;
    }}
    div.stButton > button[kind="secondary"]:hover,
    div.stButton > button[data-testid="stBaseButton-secondary"]:hover {{
        background: rgba(255, 255, 255, 0.72) !important;
        border-color: #ffffff !important;
        transform: translateY(-2px) scale(1.02) !important;
        box-shadow: 0 12px 26px rgba(214, 51, 108, 0.22) !important;
    }}

    /* SUPER BLUR Treat Reveal Card */
    .treat-glass-reveal {{
        background: rgba(255, 255, 255, 0.55);
        backdrop-filter: blur(36px) saturate(190%);
        -webkit-backdrop-filter: blur(36px) saturate(190%);
        border: 2px solid rgba(255, 255, 255, 0.92);
        border-radius: 28px;
        padding: 20px 24px;
        text-align: center;
        margin: 12px 0 18px;
        box-shadow:
            0 14px 32px rgba(214, 51, 108, 0.2),
            inset 0 2px 3px rgba(255, 255, 255, 0.95);
        animation: popGlass 0.35s cubic-bezier(0.34, 1.56, 0.64, 1);
    }}
    .treat-reveal-title {{
        color: #c9184a !important;
        font-size: 1.6rem;
        font-weight: 700;
        margin-bottom: 6px;
        text-shadow: 0 1px 10px rgba(255, 255, 255, 0.9);
    }}
    .treat-reveal-msg {{
        color: #701a45 !important;
        font-size: 1.32rem;
        font-weight: 700;
        line-height: 1.45;
        margin: 0;
        text-shadow: 0 1px 10px rgba(255, 255, 255, 0.85);
    }}
    @keyframes popGlass {{
        0% {{ transform: scale(0.92); opacity: 0; }}
        100% {{ transform: scale(1); opacity: 1; }}
    }}

    /* Non-blocking floating sparkle particles */
    .particle-layer {{
        position: fixed;
        inset: 0;
        pointer-events: none !important;
        overflow: hidden;
        z-index: 9999;
    }}
    .burst-item-{burst_id} {{
        position: absolute;
        bottom: -45px;
        pointer-events: none !important;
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

    <!-- Glowing Blurred Bokeh Orbs Behind the Frosted Glass -->
    <div class="bokeh-canvas">
        <div class="bokeh-orb orb-1"></div>
        <div class="bokeh-orb orb-2"></div>
        <div class="bokeh-orb orb-3"></div>
        <div class="bokeh-orb orb-4"></div>
        <div class="bokeh-orb orb-5"></div>
    </div>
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

# Redesigned Frosted Glass Hero Section
st.markdown(
    """
    <div class="glass-top-bar">
        <div class="glass-emblem">🎀</div>
        <div class="glass-chip">✨ Dreamy Birthday Edition ✨</div>
    </div>
    <div class="hero-title">Hi Khadija!</div>
    <div class="birthday-glass-card">
        <div class="birthday-icons">🎂 🎁 🎀</div>
        <p class="birthday-text">Hope you have figured out what you are giving me for my birthday</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Frosted Glass Sweet Note Card
st.markdown(
    f'<div class="note-glass-card">{NOTES[st.session_state.note_idx]}</div>',
    unsafe_allow_html=True,
)

# Main Action Frosted Pill Buttons
col1, col2 = st.columns(2)
with col1:
    st.button(
        "Tap for Magic ✨",
        key="btn_magic",
        type="primary",
        on_click=trigger_magic,
        use_container_width=True,
    )

with col2:
    st.button(
        "New Sweet Note 💌",
        key="btn_note",
        type="secondary",
        on_click=next_sweet_note,
        use_container_width=True,
    )

# Frosted Virtual Treat Picker Section
st.markdown(
    '<div class="section-glass-header">Pick a virtual treat for Khadija 💕</div>',
    unsafe_allow_html=True,
)

if st.session_state.selected_treat_msg:
    st.markdown(
        f"""
        <div class="treat-glass-reveal">
            <div class="treat-reveal-title">{st.session_state.selected_treat_title}</div>
            <p class="treat-reveal-msg">{st.session_state.selected_treat_msg}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

t_cols = st.columns(2)
for idx, (label, reveal_title, message) in enumerate(TREATS):
    with t_cols[idx % 2]:
        st.button(
            label,
            key=f"treat_btn_{idx}",
            type="secondary",
            on_click=pick_treat,
            args=(reveal_title, message),
            use_container_width=True,
        )
