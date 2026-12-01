"""BioAudit — Streamlit host for the oncology evidence-audit interface.

The audit logic (text audit, prediction-model audit, cohort audit) is JavaScript that runs
in the visitor's browser, so pasted text and uploaded cohort files never reach this server.
Streamlit only serves the page.

Run locally:   streamlit run app.py
"""
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).parent

st.set_page_config(
    page_title="BioAudit — Oncology Evidence Audit",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Remove Streamlit chrome and padding so the app fills the page.
st.markdown(
    """
    <style>
      #MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"],
      [data-testid="stDecoration"], [data-testid="stStatusWidget"] {display: none !important;}
      html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: #eef3fb !important; overflow: hidden !important;
      }
      .block-container {padding: 0 !important; max-width: 100% !important;}
      /* Let BioAudit fill the window so it scrolls like a normal website. */
      iframe {
        position: fixed !important; inset: 0 !important;
        width: 100vw !important; height: 100vh !important;
        border: 0 !important; z-index: 999;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def build_page() -> str:
    """Inline the scripts into index.html so it works as one self-contained page."""
    html = (HERE / "index.html").read_text(encoding="utf-8")
    for name in ("engine.js", "samples.js", "causal.js", "cohort.js"):
        tag = f'<script src="{name}"></script>'
        if tag not in html:
            raise RuntimeError(f"index.html is missing {tag}")
        js = (HERE / name).read_text(encoding="utf-8")
        html = html.replace(tag, f"<script>\n{js}\n</script>")
    return html


try:
    page = build_page()
except (FileNotFoundError, RuntimeError) as err:
    st.error(f"BioAudit could not load its files: {err}")
    st.stop()

# Our own bundled HTML is trusted. Never pass user-supplied content here.
if hasattr(st, "iframe"):  # current Streamlit
    st.iframe(page, height=800)
else:  # older Streamlit releases
    components.html(page, height=800, scrolling=True)
