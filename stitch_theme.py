import base64
from pathlib import Path
import streamlit as st
from meeting_engine import EMBLEM_CANDIDATES, LOGO_CANDIDATES, resolve_asset_path


BASE_DIR = Path(__file__).resolve().parent
BACKGROUND_PATH = BASE_DIR / "stitch_ui_for_mps" / "pyidaungsuhluttaw.jpg"


def _image_to_data_uri(path: Path | None) -> str | None:
    if not path or not path.exists():
        return None
    suffix = path.suffix.lower()
    mime = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def apply_stitch_style():
    background_uri = _image_to_data_uri(BACKGROUND_PATH)
    background_image = (
        f'linear-gradient(rgba(247, 249, 251, 0.28), rgba(247, 249, 251, 0.28)), '
        f'url("{background_uri}")'
        if background_uri
        else "none"
    )
    st.markdown(
        f"""
        <style>
          .stApp {{
            background-color: #F7F9FB;
            color: #111827;
            background-image: {background_image};
            background-position: center center;
            background-repeat: no-repeat;
            background-size: cover;
            background-attachment: fixed;
          }}
          .stApp h1,
          .stApp h2,
          .stApp h3,
          .stApp h4 {{
            color: #111827;
            font-weight: 700;
          }}
          .stApp p,
          .stApp label,
          .stApp li,
          .stApp small {{
            color: #1F2937;
            font-weight: 500;
          }}
          .stitch-top-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            margin-bottom: 12px;
            padding: 8px 4px;
          }}
          .stitch-logo-img {{
            height: 76px;
            width: auto;
            object-fit: contain;
          }}
          .stitch-logo-placeholder {{
            height: 76px;
            min-width: 76px;
            border: 1px dashed #6B6D78;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.72rem;
            color: #444651;
            padding: 4px 8px;
            background: #ECEEF0;
          }}
          .stitch-session-label {{
            color: #30343B;
            font-size: 0.95rem;
            font-weight: 600;
            text-align: left;
            margin: 0 0 4px;
          }}
          .stitch-session-label-member {{
            color: #30343B;
            font-size: 1.12rem;
            font-weight: 600;
            text-align: left;
            margin: -6px 0 4px;
          }}
          .stitch-emblem-title {{
            text-align: center;
            color: #00236F;
            font-weight: 700;
            font-size: 1.5rem;
            line-height: 1.4;
          }}
          .stitch-emblem-sub {{
            text-align: center;
            color: #1E3A8A;
            font-weight: 600;
            font-size: 1.25rem;
          }}
          .st-key-dashboard_vote_yes button,
          .st-key-dashboard_vote_yes button p {{
            color: #FFFFFF !important;
          }}
          .st-key-dashboard_vote_yes button {{
            background-color: #166534 !important;
            border-color: #166534 !important;
            font-weight: 700;
          }}
          .st-key-dashboard_vote_abstain button,
          .st-key-dashboard_vote_abstain button p {{
            color: #FFFFFF !important;
          }}
          .st-key-dashboard_vote_abstain button {{
            background-color: #475569 !important;
            border-color: #475569 !important;
            font-weight: 700;
          }}
          .st-key-dashboard_vote_no button,
          .st-key-dashboard_vote_no button p {{
            color: #FFFFFF !important;
          }}
          .st-key-dashboard_vote_no button {{
            background-color: #B91C1C !important;
            border-color: #B91C1C !important;
            font-weight: 700;
          }}
          .st-key-dashboard_upload_question button,
          .st-key-dashboard_finish_meeting button {{
            background-color: #C89B3C !important;
            border-color: #C89B3C !important;
            color: #FFFFFF !important;
            font-weight: 700;
          }}
          .st-key-dashboard_upload_question button p,
          .st-key-dashboard_upload_question button span,
          .st-key-dashboard_finish_meeting button p,
          .st-key-dashboard_finish_meeting button span {{
            color: #FFFFFF !important;
            font-weight: 700;
          }}
          .st-key-dashboard_mic_request button,
          .st-key-dashboard_mic_request button p,
          .st-key-dashboard_mic_request button span {{
            background-color: #C89B3C !important;
            border-color: #C89B3C !important;
            color: #FFFFFF !important;
            font-weight: 700;
          }}
          .st-key-dashboard_member_create_summary button,
          .st-key-dashboard_member_create_summary button p,
          .st-key-dashboard_member_create_summary button span {{
            background-color: #C89B3C !important;
            border-color: #C89B3C !important;
            color: #FFFFFF !important;
            font-weight: 700;
          }}
          .st-key-dashboard_member_readonly input {{
            color: #00236F !important;
            -webkit-text-fill-color: #00236F !important;
            opacity: 1 !important;
            font-weight: 800;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_stitch_header(
    session_label: str = "ပြည်ထောင်စုလွှတ်တော်နာယက",
    member_header: bool = False,
):
    logo_uri = _image_to_data_uri(resolve_asset_path(LOGO_CANDIDATES))
    emblem_uri = _image_to_data_uri(resolve_asset_path(EMBLEM_CANDIDATES))

    left_html = (
        f'<img src="{logo_uri}" alt="Pyidaungsu Hluttaw Logo" class="stitch-logo-img" />'
        if logo_uri
        else '<div class="stitch-logo-placeholder">Extract<br/>stitch_ui_for_mps.zip</div>'
    )
    right_html = (
        f'<img src="{emblem_uri}" alt="State Emblem" class="stitch-logo-img" />'
        if emblem_uri
        else '<div class="stitch-logo-placeholder">State<br/>Emblem</div>'
    )

    st.markdown(
        f"""
        <div class="stitch-top-row">
          <div>{left_html}</div>
          <div>
            <div class="stitch-emblem-title">
              ပြည်ထောင်စုသမ္မတမြန်မာနိုင်ငံတော်
            </div>
            <div class="stitch-emblem-sub">
              ပြည်ထောင်စုလွှတ်တော်
            </div>
          </div>
          <div>{right_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    label_class = "stitch-session-label-member" if member_header else "stitch-session-label"
    st.markdown(
        f'<div class="{label_class}">{session_label}</div>',
        unsafe_allow_html=True,
    )