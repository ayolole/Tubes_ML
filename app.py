from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="AutoNilai · Estimasi Harga Mobil Bekas",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).parent

# AutoNilai Design System Palette
NAVY = "#101B38"
BLUE = "#244A91"
ACCENT = "#FF8A24"
BG = "#F4F6FA"
CARD = "#FFFFFF"
TEXT = "#202938"
MUTED = "#64748B"
BORDER = "#E4E9F2"
SOFT = "#94A3B8"

LABEL = {
    "owner": {
        "First Owner": "Pemilik pertama",
        "Second Owner": "Pemilik kedua",
        "Third Owner": "Pemilik ketiga",
        "Fourth & Above Owner": "Pemilik keempat+",
        "Test Drive Car": "Mobil test drive",
    },
    "seller_type": {
        "Dealer": "Dealer",
        "Individual": "Perorangan",
        "Trustmark Dealer": "Dealer Trustmark",
    },
    "transmission": {"Manual": "Manual", "Automatic": "Otomatis"},
    "fuel": {
        "Petrol": "Bensin",
        "Diesel": "Diesel",
        "CNG": "CNG",
        "LPG": "LPG",
        "Electric": "Listrik",
    },
}

FITUR = {
    "car_age": "Umur mobil",
    "km_driven": "Jarak tempuh",
    "brand": "Merek",
    "model": "Model",
    "fuel": "Bahan bakar",
    "seller_type": "Tipe penjual",
    "transmission": "Transmisi",
    "owner": "Kepemilikan",
}


def svg_data_uri(inner_paths: str) -> str:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
        'viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        f"{inner_paths}</svg>"
    )
    encoded = (
        svg.replace("#", "%23")
        .replace("<", "%3C")
        .replace(">", "%3E")
        .replace('"', "%22")
    )
    return f'url("data:image/svg+xml,{encoded}")'


ICON_HOME = svg_data_uri(
    '<path d="M15 21v-8a1 1 0 0 0-1-1h-4a1 1 0 0 0-1 1v8"/>'
    '<path d="M3 10a2 2 0 0 1 .709-1.528l7-5.999a2 2 0 0 1 2.582 0l7 5.999A2 2 0 0 1 21 10v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
)
ICON_PREDICT = svg_data_uri(
    '<path d="M12.586 2.586A2 2 0 0 0 11.172 2H4a2 2 0 0 0-2 2v7.172a2 2 0 0 0 .586 1.414l8.704 8.704a2.426 2.426 0 0 0 3.42 0l6.58-6.58a2.426 2.426 0 0 0 0-3.42z"/>'
    '<circle cx="7.5" cy="7.5" r="1.2"/>'
)
ICON_EXPLORE = svg_data_uri(
    '<circle cx="11" cy="11" r="8"/>'
    '<path d="m21 21-4.3-4.3"/>'
)
ICON_CHART = svg_data_uri(
    '<path d="M3 3v18h18"/>'
    '<path d="M18 17V9"/>'
    '<path d="M13 17V5"/>'
    '<path d="M8 17v-3"/>'
)
ICON_MODEL = svg_data_uri(
    '<rect width="16" height="16" x="4" y="4" rx="2"/>'
    '<rect width="6" height="6" x="9" y="9" rx="1"/>'
    '<path d="M15 2v2"/><path d="M15 20v2"/>'
    '<path d="M2 15h2"/><path d="M2 9h2"/>'
    '<path d="M20 15h2"/><path d="M20 9h2"/>'
    '<path d="M9 2v2"/><path d="M9 20v2"/>'
)


def lucide_inline(inner_paths: str, size: int = 18, color: str = "currentColor") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
        f"{inner_paths}</svg>"
    )


SVG_CAR_BADGE = lucide_inline(
    '<path d="M19 17h2c.6 0 1-.4 1-1v-3c0-.9-.7-1.7-1.5-1.9C18.7 10.6 16 10 16 10s-1.3-1.4-2.2-2.3c-.5-.4-1.1-.7-1.8-.7H5c-.6 0-1.1.4-1.4.9l-1.4 2.9A3.7 3.7 0 0 0 2 12v4c0 .6.4 1 1 1h2"/>'
    '<circle cx="7" cy="17" r="2"/><path d="M9 17h6"/><circle cx="17" cy="17" r="2"/>',
    size=22,
    color="#FFFFFF",
)
SVG_INFO = lucide_inline('<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>', size=16, color=BLUE)
SVG_CHECK = lucide_inline('<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>', size=15, color="#166534")
SVG_WARN = lucide_inline('<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>', size=15, color="#92400E")


# ------------------------------------------------------------------ CSS
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, .stApp, [class*="st-"], button, input, select, textarea, h1, h2, h3, h4, p, span, div, label {{
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}}
[data-testid="stIconMaterial"], [class*="material-symbols"] {{
  font-family: 'Material Symbols Rounded' !important;
}}

.stApp {{
  background-color: {BG};
  color: {TEXT};
}}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{
  padding-top: 1.5rem;
  padding-bottom: 2.5rem;
  max-width: 1240px;
}}

/* ---------------- Sidebar ---------------- */
section[data-testid="stSidebar"] {{
  background: {NAVY};
  border-right: 1px solid rgba(255, 255, 255, 0.08);
}}
section[data-testid="stSidebar"] > div:first-child {{
  padding: 1.25rem 1rem 1rem;
}}
section[data-testid="stSidebar"] * {{
  color: #E2E8F0;
}}
.sb-brand {{
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.25rem 0.25rem 1rem;
  border-bottom: 1px solid rgba(255, 255, 255, 0.1);
  margin-bottom: 0.9rem;
}}
.sb-logo {{
  width: 40px;
  height: 40px;
  border-radius: 12px;
  background: {ACCENT};
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 8px 18px -6px rgba(255, 138, 36, 0.55);
  flex-shrink: 0;
}}
.sb-brand-title {{
  font-size: 1.15rem;
  font-weight: 700;
  color: #FFFFFF;
  line-height: 1.15;
  letter-spacing: -0.01em;
}}
.sb-brand-sub {{
  color: #94A3B8;
  font-size: 0.75rem;
  font-weight: 500;
  display: block;
  margin-top: 0.1rem;
}}
.sb-id {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  background: rgba(36, 74, 145, 0.28);
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 10px;
  padding: 0.55rem 0.75rem;
  margin-bottom: 1.1rem;
}}
.sb-id-badge {{
  background: rgba(255, 138, 36, 0.16);
  color: {ACCENT};
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  padding: 0.18rem 0.5rem;
  border-radius: 6px;
}}
.sb-id-text {{
  font-size: 0.75rem;
  color: #CBD5E1;
  font-weight: 500;
}}
.sb-section-label {{
  font-size: 0.6875rem;
  letter-spacing: 0.1em;
  font-weight: 600;
  color: #64748B;
  text-transform: uppercase;
  margin: 0.25rem 0 0.5rem 0.35rem;
}}

/* Sidebar Radio Navigation with Lucide Icons */
section[data-testid="stSidebar"] div[role="radiogroup"] {{
  gap: 0.3rem;
  width: 100%;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] > div {{
  width: 100%;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
  display: flex !important;
  align-items: center;
  width: 100% !important;
  box-sizing: border-box;
  margin: 0;
  padding: 0.65rem 0.85rem !important;
  border-radius: 10px;
  border: 1px solid transparent;
  border-left: 3px solid transparent;
  background: transparent;
  transition: all 0.15s ease;
  cursor: pointer;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{
  background: rgba(255, 255, 255, 0.07);
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{
  display: none !important;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]::before {{
  content: "";
  width: 18px;
  height: 18px;
  margin-right: 0.75rem;
  flex-shrink: 0;
  background-color: #94A3B8;
  -webkit-mask-size: contain;
  mask-size: contain;
  -webkit-mask-repeat: no-repeat;
  mask-repeat: no-repeat;
  -webkit-mask-position: center;
  mask-position: center;
  transition: background-color 0.15s ease;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="0"])::before {{
  -webkit-mask-image: {ICON_HOME}; mask-image: {ICON_HOME};
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="1"])::before {{
  -webkit-mask-image: {ICON_PREDICT}; mask-image: {ICON_PREDICT};
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="2"])::before {{
  -webkit-mask-image: {ICON_EXPLORE}; mask-image: {ICON_EXPLORE};
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="3"])::before {{
  -webkit-mask-image: {ICON_CHART}; mask-image: {ICON_CHART};
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input[value="4"])::before {{
  -webkit-mask-image: {ICON_MODEL}; mask-image: {ICON_MODEL};
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{
  font-size: 0.9rem !important;
  font-weight: 500;
  color: #CBD5E1;
  margin: 0;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover p {{
  color: #FFFFFF;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover::before {{
  background-color: #FFFFFF;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) {{
  background: rgba(255, 138, 36, 0.15);
  border-left: 3px solid {ACCENT};
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked)::before {{
  background-color: {ACCENT};
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) p {{
  color: #FFFFFF !important;
  font-weight: 600 !important;
}}

.sb-foot {{
  margin-top: 1.5rem;
  padding-top: 0.9rem;
  border-top: 1px solid rgba(255, 255, 255, 0.08);
  color: #94A3B8;
  font-size: 0.75rem;
  line-height: 1.55;
}}
.sb-foot b {{
  color: #E2E8F0;
  font-weight: 600;
}}

/* ---------------- Typography & Page Header ---------------- */
.pagehead {{
  margin: 0 0 1.25rem;
  padding-bottom: 0.85rem;
  border-bottom: 1px solid {BORDER};
}}
.pagehead h1 {{
  font-size: 26px;
  font-weight: 700;
  line-height: 1.25;
  margin: 0;
  color: {TEXT};
  letter-spacing: -0.02em;
}}
.pagehead p {{
  font-size: 15px;
  font-weight: 400;
  color: {MUTED};
  margin: 0.3rem 0 0;
}}

/* ---------------- Hero Section ---------------- */
div[class*="st-key-hero_card"] {{
  background: linear-gradient(125deg, {NAVY} 0%, #172B59 55%, {BLUE} 100%);
  border-radius: 20px;
  padding: 2rem 2.25rem;
  border: 1px solid rgba(255, 255, 255, 0.08);
  box-shadow: 0 16px 36px -14px rgba(16, 27, 56, 0.45);
  margin-bottom: 1.25rem;
  position: relative;
  overflow: hidden;
}}
.hero-tag {{
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: {ACCENT};
  background: rgba(255, 138, 36, 0.14);
  border: 1px solid rgba(255, 138, 36, 0.28);
  padding: 0.28rem 0.75rem;
  border-radius: 99px;
  margin-bottom: 0.85rem;
}}
h1.hero-title, .hero-title {{
  font-size: 34px;
  font-weight: 700;
  line-height: 1.2;
  color: #FFFFFF !important;
  margin: 0 0 0.75rem;
  letter-spacing: -0.02em;
}}
.hero-desc {{
  font-size: 15px;
  font-weight: 400;
  line-height: 1.6;
  color: #CBD5E1;
  margin: 0 0 1.25rem;
  max-width: 560px;
}}
/* Hero Buttons styling */
div[class*="st-key-hero_card"] button[kind="primary"] {{
  background-color: {ACCENT} !important;
  border-color: {ACCENT} !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
  font-size: 14px !important;
  border-radius: 10px !important;
  padding: 0.55rem 1.1rem !important;
  box-shadow: 0 8px 18px -6px rgba(255, 138, 36, 0.55) !important;
}}
div[class*="st-key-hero_card"] button[kind="primary"]:hover {{
  background-color: #F07B12 !important;
  border-color: #F07B12 !important;
}}
div[class*="st-key-hero_card"] button[kind="secondary"] {{
  background-color: rgba(255, 255, 255, 0.1) !important;
  border: 1px solid rgba(255, 255, 255, 0.28) !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
  font-size: 14px !important;
  border-radius: 10px !important;
  padding: 0.55rem 1.1rem !important;
}}
div[class*="st-key-hero_card"] button[kind="secondary"]:hover {{
  background-color: rgba(255, 255, 255, 0.18) !important;
  border-color: rgba(255, 255, 255, 0.45) !important;
}}

/* ---------------- Cards & KPIs ---------------- */
div[class*="st-key-card"] {{
  background: {CARD};
  border: 1px solid {BORDER};
  border-radius: 16px;
  padding: 1.35rem 1.5rem;
  box-shadow: 0 4px 18px -6px rgba(16, 27, 56, 0.07);
  margin-bottom: 1rem;
}}
.sec {{
  font-size: 17px;
  font-weight: 600;
  line-height: 1.35;
  margin: 0 0 0.35rem;
  color: {TEXT};
}}
.sub {{
  color: {MUTED};
  font-size: 13.5px;
  font-weight: 400;
  line-height: 1.5;
  margin-bottom: 0.9rem;
}}
.kpi {{
  background: {CARD};
  border: 1px solid {BORDER};
  border-radius: 14px;
  padding: 1rem 1.15rem;
  box-shadow: 0 4px 14px -8px rgba(16, 27, 56, 0.08);
  height: 100%;
}}
.kpi-lbl {{
  display: block;
  color: {MUTED};
  font-size: 12.5px;
  font-weight: 500;
  line-height: 1.3;
  margin-bottom: 0.35rem;
}}
.kpi-val {{
  display: block;
  font-size: 27px;
  font-weight: 700;
  line-height: 1.15;
  color: {TEXT};
  letter-spacing: -0.02em;
}}
.kpi-note {{
  display: block;
  font-style: normal;
  color: {MUTED};
  font-size: 12px;
  font-weight: 500;
  margin-top: 0.35rem;
}}

/* ---------------- Form Grouping ---------------- */
.form-group-title {{
  font-size: 12.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: {BLUE};
  border-bottom: 1px solid {BORDER};
  padding-bottom: 0.35rem;
  margin: 0.9rem 0 0.6rem;
}}
.form-group-title:first-of-type {{
  margin-top: 0.25rem;
}}

/* ---------------- Price Result Card ---------------- */
.price-card {{
  background: linear-gradient(135deg, {NAVY} 0%, {BLUE} 100%);
  color: #FFFFFF;
  border-radius: 18px;
  padding: 1.65rem 1.85rem;
  box-shadow: 0 16px 34px -14px rgba(16, 27, 56, 0.45);
  margin-bottom: 1rem;
  border: 1px solid rgba(255, 255, 255, 0.1);
}}
.price-card .lbl {{
  font-size: 12px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #93C5FD;
  font-weight: 600;
}}
.price-card .car-sub {{
  font-size: 14px;
  color: #E2E8F0;
  margin-top: 0.25rem;
  font-weight: 500;
}}
.price-card .big {{
  font-size: 36px;
  font-weight: 800;
  line-height: 1.12;
  margin: 0.45rem 0 0.2rem;
  color: #FFFFFF;
  letter-spacing: -0.02em;
}}
.price-card .idr {{
  font-size: 16px;
  color: {ACCENT};
  font-weight: 600;
}}
.price-card .rng {{
  display: flex;
  justify-content: space-between;
  margin-top: 1.2rem;
  font-size: 12.5px;
  color: #CBD5E1;
}}
.price-card .rng b {{
  color: #FFFFFF;
  font-size: 15px;
  font-weight: 600;
}}
.track {{
  height: 8px;
  border-radius: 99px;
  background: rgba(255, 255, 255, 0.18);
  margin-top: 0.45rem;
  position: relative;
}}
.track i {{
  position: absolute;
  top: -4px;
  width: 16px;
  height: 16px;
  border-radius: 50%;
  background: {ACCENT};
  border: 3px solid #FFFFFF;
  transform: translateX(-50%);
}}
.price-note {{
  font-size: 12.5px;
  color: #CBD5E1;
  margin-top: 0.85rem;
  line-height: 1.5;
}}

.placeholder-card {{
  background: {CARD};
  border: 1.5px dashed #CBD5E1;
  border-radius: 18px;
  padding: 2rem 1.75rem;
  text-align: left;
  margin-bottom: 1rem;
}}
.placeholder-card h3 {{
  font-size: 18px;
  font-weight: 600;
  color: {TEXT};
  margin: 0 0 0.45rem;
}}
.placeholder-card p {{
  font-size: 14.5px;
  color: {MUTED};
  line-height: 1.6;
  margin: 0 0 1rem;
}}
.spec-pills {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
}}
.spec-pill {{
  background: {BG};
  border: 1px solid {BORDER};
  color: {TEXT};
  font-size: 12.5px;
  font-weight: 500;
  padding: 0.3rem 0.7rem;
  border-radius: 8px;
}}

/* ---------------- Badges, Chips, Expanders ---------------- */
.badge {{
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.4rem 0.85rem;
  border-radius: 10px;
  font-size: 13px;
  font-weight: 600;
  margin: 0.55rem 0 0.75rem;
}}
.ok {{ background: #ECFDF5; color: #166534; border: 1px solid #BBF7D0; }}
.warn {{ background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }}
.info-strip {{
  display: flex;
  align-items: center;
  gap: 0.5rem;
  background: #EFF6FF;
  border: 1px solid #BFDBFE;
  color: {BLUE};
  border-radius: 10px;
  padding: 0.55rem 0.85rem;
  font-size: 13px;
  font-weight: 500;
  margin-bottom: 0.8rem;
}}

.tg {{
  display: inline-block;
  background: #EEF2F9;
  color: {NAVY};
  border: 1px solid #DCE4F2;
  border-radius: 99px;
  padding: 0.22rem 0.72rem;
  font-size: 12.5px;
  margin: 0.18rem 0.14rem;
  font-weight: 500;
}}
.tg b {{
  color: {BLUE};
  font-weight: 700;
  margin-left: 0.25rem;
}}

div[data-testid="stExpander"] {{
  background: {CARD};
  border: 1px solid {BORDER} !important;
  border-radius: 12px !important;
  margin-bottom: 0.55rem;
  box-shadow: 0 2px 10px -6px rgba(16, 27, 56, 0.08);
}}
div[data-testid="stExpander"] summary {{
  font-size: 14.5px;
  font-weight: 600;
  color: {TEXT};
}}

/* Flow Steps */
.flow {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.85rem;
  margin-top: 0.5rem;
}}
@media (max-width: 900px) {{
  .flow {{ grid-template-columns: 1fr; }}
  .hero-title {{ font-size: 26px; }}
  .price-card .big {{ font-size: 28px; }}
}}
.step {{
  background: {BG};
  border: 1px solid {BORDER};
  border-radius: 12px;
  padding: 0.95rem 1.05rem;
}}
.step-num {{
  width: 24px;
  height: 24px;
  border-radius: 50%;
  background: {ACCENT};
  color: #FFFFFF;
  font-weight: 700;
  font-size: 12px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 0.5rem;
}}
.step b {{
  display: block;
  font-size: 14px;
  font-weight: 600;
  color: {TEXT};
  margin-bottom: 0.25rem;
}}
.step span {{
  font-size: 13px;
  color: {MUTED};
  line-height: 1.5;
  display: block;
}}

.insight-box {{
  background: {BG};
  border-left: 3px solid {BLUE};
  border-radius: 0 10px 10px 0;
  padding: 0.65rem 0.9rem;
  font-size: 13px;
  color: {TEXT};
  line-height: 1.5;
  margin-top: 0.65rem;
}}

.stButton > button[kind="primary"] {{
  background-color: {ACCENT};
  border-color: {ACCENT};
  color: #FFFFFF;
  border-radius: 10px;
  font-weight: 600;
  font-size: 14.5px;
  padding: 0.55rem 1.1rem;
}}
.stButton > button[kind="primary"]:hover {{
  background-color: #EC7A16;
  border-color: #EC7A16;
}}
.stButton > button[kind="secondary"] {{
  border-radius: 10px;
  font-weight: 600;
  font-size: 14px;
  border-color: {BORDER};
  color: {TEXT};
}}
.stDownloadButton > button {{
  border-radius: 10px;
  font-weight: 600;
  font-size: 13.5px;
}}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data & model
@st.cache_resource
def load_artifact():
    return joblib.load(BASE / "car_price_model.pkl")


@st.cache_data
def load_data():
    for fname in ("CAR_DETAILS_FROM_CAR_DEKHO_2.csv", "CAR_DETAILS_FROM_CAR_DEKHO.csv"):
        p = BASE / fname
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError("Dataset CSV CarDekho tidak ditemukan di direktori aplikasi.")


art = load_artifact()
df = load_data()
opt = art["options"]
REF = art["reference_year"]


@st.cache_data
def siapkan():
    """Pembersihan dan feature engineering yang sama dengan notebook."""
    data = load_data().drop_duplicates().reset_index(drop=True)
    feat_cols = ["name", "year", "km_driven", "fuel", "seller_type", "transmission", "owner"]
    data = data.groupby(feat_cols, as_index=False, sort=False).agg({"selling_price": "median"})
    anom_low_km = (data["km_driven"] < 100) & (data["owner"] != "Test Drive Car")
    anom_high_km = data["km_driven"] > 500_000
    data = data[~(anom_low_km | anom_high_km)].reset_index(drop=True)

    replacements = {
        "Land Rover": "Land-Rover",
        "Wagon R": "WagonR",
        "Swift Dzire": "Dzire",
        "Grand i10": "Grand-i10",
        "New C-Class": "C-Class",
        "New Safari": "Safari",
        "B Class": "B-Class",
        "3 Series": "3-Series",
        "5 Series": "5-Series",
        "7 Series": "7-Series",
        "XC 90": "XC90",
        "GO Plus": "GO-Plus",
        "Santro Xing": "Santro-Xing",
        "Indica Vista": "Indica-Vista",
        "Safari Storme": "Safari-Storme",
        "Alto 800": "Alto-800",
        "Alto K10": "Alto-K10",
    }
    names = data["name"]
    for lama, baru in replacements.items():
        names = names.str.replace(lama, baru, regex=False)
    parts = names.str.split()
    data["brand"] = parts.str[0]
    data["model"] = parts.str[1].fillna("Lainnya")
    data["car_age"] = REF - data["year"]
    return data


@st.cache_data
def evaluate():
    data = siapkan()
    X, y = data[art["features"]], data["selling_price"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    hasil = pd.DataFrame({"Aktual": y_test.values, "Prediksi": art["model"].predict(X_test)})
    imp = permutation_importance(
        art["model"],
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="neg_mean_absolute_error",
    )
    penting = pd.DataFrame({
        "Fitur": [FITUR[f] for f in art["features"]],
        "Kenaikan MAE": imp.importances_mean,
    })
    return hasil, penting


def predict(rows):
    return art["model"].predict(pd.DataFrame(rows)[art["features"]])


def inr(x):
    return f"₹ {x:,.0f}"


def idr(x):
    juta = x / 1e6
    if juta >= 1000:
        return f"Rp {juta / 1000:,.2f} miliar".replace(".", ",")
    return f"Rp {juta:,.1f} juta".replace(".", ",")


def kpi(label: str, value: str, note: str = "") -> str:
    note_html = f'<span class="kpi-note">{note}</span>' if note else ""
    return (
        f'<div class="kpi">'
        f'<span class="kpi-lbl">{label}</span>'
        f'<span class="kpi-val">{value}</span>'
        f'{note_html}</div>'
    )


def gaya(chart, h=300):
    return (
        chart.properties(height=h)
        .configure(background=CARD, font="Plus Jakarta Sans")
        .configure_view(strokeWidth=0)
        .configure_axis(
            grid=True,
            gridColor="#EEF1F6",
            domain=False,
            tickColor="#E2E8F0",
            labelColor=MUTED,
            labelFont="Plus Jakarta Sans",
            labelFontSize=12,
            titleColor=TEXT,
            titleFont="Plus Jakarta Sans",
            titleFontSize=12.5,
            titleFontWeight=600,
        )
        .configure_legend(
            orient="top",
            title=None,
            labelColor=TEXT,
            labelFont="Plus Jakarta Sans",
            labelFontSize=12,
        )
    )


def tampil(chart, h=300):
    st.altair_chart(gaya(chart, h), theme=None, width="stretch")


m = art["metrics"]
data = siapkan()

# ------------------------------------------------------------------ Navigation & Sidebar
NAMA_KELOMPOK = "Kelompok 05"
ANGGOTA = []

HALAMAN = {
    "Beranda": (
        "Beranda",
        "Ringkasan aplikasi AutoNilai, statistik dataset, dan panduan memahami estimasi harga.",
    ),
    "Prediksi Harga": (
        "Prediksi Harga",
        "Masukkan spesifikasi kendaraan untuk mendapatkan estimasi harga jual dan analisis pasar.",
    ),
    "Jelajah Data": (
        "Jelajah Data",
        "Eksplorasi merek, model, distribusi kategori, dan telusuri data iklan mobil bekas CarDekho.",
    ),
    "Grafik Pasar": (
        "Grafik Pasar",
        "Visualisasi distribusi harga, tren tahun produksi, merek terpopuler, dan jarak tempuh.",
    ),
    "Model & Notebook": (
        "Model & Notebook",
        "Dokumentasi dataset, pipeline preprocessing, perbandingan algoritma, dan evaluasi model.",
    ),
}

st.session_state.setdefault("nav_page", "Beranda")


def go_to(page_name: str):
    st.session_state["nav_page"] = page_name


with st.sidebar:
    anggota_txt = f" · {' · '.join(ANGGOTA)}" if ANGGOTA else ""
    st.markdown(
        f"""
        <div class="sb-brand">
          <div class="sb-logo">{SVG_CAR_BADGE}</div>
          <div>
            <span class="sb-brand-title">AutoNilai</span>
            <span class="sb-brand-sub">Estimasi Harga Mobil Bekas</span>
          </div>
        </div>
        <div class="sb-id">
          <span class="sb-id-badge">{NAMA_KELOMPOK.upper()}</span>
          <span class="sb-id-text">Tugas Besar ML{anggota_txt}</span>
        </div>
        <div class="sb-section-label">Navigasi</div>
        """,
        unsafe_allow_html=True,
    )
    halaman = st.radio("Menu", list(HALAMAN), key="nav_page", label_visibility="collapsed")
    st.markdown(
        f"""
        <div class="sb-foot">
          Model aktif: <b>{art['model_name']}</b><br>
          Dataset: <b>CarDekho (India)</b><br>
          Satuan harga: <b>Rupee (₹)</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

judul, deskripsi = HALAMAN[halaman]
if halaman != "Beranda":
    st.markdown(f'<div class="pagehead"><h1>{judul}</h1><p>{deskripsi}</p></div>', unsafe_allow_html=True)


# ================================================================== BERANDA
if halaman == "Beranda":
    with st.container(key="hero_card"):
        h_left, h_right = st.columns([1.35, 0.9], gap="large", vertical_alignment="center")
        with h_left:
            st.markdown(
                """
                <div class="hero-tag">Machine Learning · Valuasi Otomotif</div>
                <h1 class="hero-title">Estimasi Harga Mobil Bekas dengan Machine Learning</h1>
                <p class="hero-desc">
                  AutoNilai membantu Anda memperkirakan harga jual wajar mobil bekas berdasarkan spesifikasi teknis,
                  riwayat pemakaian, dan pola ribuan iklan nyata dari pasar otomotif CarDekho.
                </p>
                """,
                unsafe_allow_html=True,
            )
            btn1, btn2, _ = st.columns([1.05, 1.05, 0.55], gap="small")
            btn1.button(
                "Mulai Prediksi",
                type="primary",
                on_click=go_to,
                args=("Prediksi Harga",),
                use_container_width=True,
            )
            btn2.button(
                "Jelajahi Dataset",
                type="secondary",
                on_click=go_to,
                args=("Jelajah Data",),
                use_container_width=True,
            )
        with h_right:
            st.markdown(
                f"""
                <svg viewBox="0 0 430 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ilustrasi mobil AutoNilai" style="width:100%;max-width:390px;display:block;margin:auto;">
                  <defs>
                    <linearGradient id="carBody" x1="0" y1="0" x2="1" y2="1">
                      <stop offset="0%" stop-color="{ACCENT}"/>
                      <stop offset="100%" stop-color="#FFB168"/>
                    </linearGradient>
                    <linearGradient id="glass" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stop-color="#DBEAFE"/>
                      <stop offset="100%" stop-color="#93C5FD"/>
                    </linearGradient>
                  </defs>
                  <ellipse cx="215" cy="188" rx="180" ry="12" fill="rgba(0,0,0,0.32)"/>
                  <path d="M36 154V124Q36 106 58 102L114 93L156 54Q166 45 182 45H276Q294 45 304 56L340 94L384 103Q404 107 404 126V154Q404 164 392 164H48Q36 164 36 154Z" fill="url(#carBody)"/>
                  <path d="M168 62H192V94H130Z" fill="url(#glass)"/>
                  <path d="M204 62H274L308 94H204Z" fill="url(#glass)"/>
                  <rect x="374" y="114" width="22" height="10" rx="5" fill="#FEF3C7"/>
                  <rect x="42" y="114" width="16" height="10" rx="4" fill="#EF4444"/>
                  <line x1="198" y1="104" x2="198" y2="152" stroke="rgba(16,27,56,0.22)" stroke-width="2" stroke-linecap="round"/>
                  <circle cx="126" cy="164" r="28" fill="{NAVY}" stroke="#1E293B" stroke-width="3"/>
                  <circle cx="126" cy="164" r="13" fill="#E2E8F0"/>
                  <circle cx="126" cy="164" r="5" fill="{BLUE}"/>
                  <circle cx="312" cy="164" r="28" fill="{NAVY}" stroke="#1E293B" stroke-width="3"/>
                  <circle cx="312" cy="164" r="13" fill="#E2E8F0"/>
                  <circle cx="312" cy="164" r="5" fill="{BLUE}"/>
                  <g transform="translate(318 16) rotate(6)">
                    <rect width="94" height="42" rx="12" fill="#FFFFFF" stroke="rgba(255,255,255,0.4)"/>
                    <circle cx="18" cy="21" r="6" fill="{ACCENT}"/>
                    <text x="58" y="27" text-anchor="middle" font-size="18" font-weight="800" fill="{NAVY}" font-family="Plus Jakarta Sans, sans-serif">₹ Est.</text>
                  </g>
                </svg>
                """,
                unsafe_allow_html=True,
            )

    tahun_min, tahun_max = int(data.year.min()), int(data.year.max())
    s1, s2, s3, s4 = st.columns(4, gap="medium")
    s1.markdown(kpi("Jumlah Data Iklan", f"{len(data):,}", "Data bersih setelah deduplikasi"), unsafe_allow_html=True)
    s2.markdown(kpi("Jumlah Merek", f"{data.brand.nunique()}", "Merek kendaraan tersedia"), unsafe_allow_html=True)
    s3.markdown(kpi("Jumlah Model Mobil", f"{data.model.nunique()}", "Varian model tercatat"), unsafe_allow_html=True)
    s4.markdown(kpi("Rentang Tahun Produksi", f"{tahun_min}–{tahun_max}", "Tahun referensi model: 2020"), unsafe_allow_html=True)

    st.markdown("<div style='height:1.25rem'></div>", unsafe_allow_html=True)

    # ---- Tentang Aplikasi & Prediksi (3 Kelompok Terstruktur)
    st.markdown('<div class="sec" style="margin-bottom:.75rem">Panduan & Informasi AutoNilai</div>', unsafe_allow_html=True)
    g1, g2, g3 = st.columns(3, gap="medium")

    with g1:
        st.markdown('<div style="font-size:13.5px;font-weight:700;color:#244A91;margin-bottom:.5rem;">1. Mengenal AutoNilai</div>', unsafe_allow_html=True)
        with st.expander("Apa itu AutoNilai?", expanded=True):
            st.markdown(
                "AutoNilai adalah aplikasi web untuk **memperkirakan harga jual mobil bekas** berdasarkan spesifikasinya. "
                f"Sistem ini menggunakan model *machine learning* **{art['model_name']}** yang dilatih pada dataset iklan "
                "mobil bekas **CarDekho (India)**. Jenis pemodelannya adalah **regresi** dalam pendekatan *supervised learning*, "
                f"dikembangkan oleh **{NAMA_KELOMPOK}** untuk Tugas Besar Pembelajaran Mesin."
            )
        with st.expander("Mengapa menggunakan AutoNilai?"):
            st.markdown(
                "- Memberikan **acuan harga yang lebih objektif** berdasarkan pola ribuan iklan nyata, bukan perkiraan kasar.\n"
                "- Memudahkan perbandingan skenario saat spesifikasi seperti tahun, kilometer, atau transmisi diubah.\n"
                "- Dilengkapi **kisaran harga wajar**, nilai median model sejenis, posisi persentil di pasar, serta fitur simpan perbandingan."
            )
        with st.expander("Parameter input yang digunakan"):
            st.markdown(
                """
| Parameter | Jenis | Fungsi |
|---|---|---|
| Umur mobil (dari tahun) | Numerik | Mengukur penyusutan nilai |
| Jarak tempuh (km) | Numerik | Mengukur tingkat pemakaian |
| Merek & model | Kategorikal | Menentukan segmen kelas harga |
| Bahan bakar | Kategorikal | Perbedaan nilai bensin/diesel/dll |
| Transmisi | Kategorikal | Manual vs otomatis |
| Tipe penjual | Kategorikal | Dealer vs perorangan |
| Kepemilikan | Kategorikal | Riwayat tangan pemilik |
"""
            )

    with g2:
        st.markdown('<div style="font-size:13.5px;font-weight:700;color:#244A91;margin-bottom:.5rem;">2. Cara Kerja Prediksi</div>', unsafe_allow_html=True)
        with st.expander("Bagaimana harga dihitung?", expanded=True):
            contoh = {
                "car_age": REF - 2012,
                "km_driven": 100_000,
                "brand": "Hyundai",
                "model": "Verna",
                "fuel": "Diesel",
                "seller_type": "Individual",
                "transmission": "Manual",
                "owner": "First Owner",
            }
            try:
                hc = float(predict([contoh])[0])
                hasil_contoh = f"{inr(hc)} (≈ {idr(hc * 190)})"
            except Exception:
                hasil_contoh = "(tidak tersedia)"
            st.markdown(
                "1. Input pengguna disusun menjadi **8 fitur**. Tahun produksi dikonversi menjadi **umur mobil** "
                f"(`{REF} - tahun`).\n"
                f"2. Fitur diproses langsung oleh model **{art['model_name']}** yang telah dilatih.\n"
                "3. Model memprediksi harga dalam **skala logaritma**, lalu mengembalikannya ke satuan Rupee (INR).\n"
                f"4. Aplikasi menghitung kisaran (± {m['MdAPE (%)']:.1f}%), median model sejenis, dan persentil.\n\n"
                f"**Contoh:** Hyundai Verna 2012, 100.000 km, Diesel, Manual, perorangan, pemilik pertama menghasilkan **{hasil_contoh}**."
            )
        with st.expander("Cara menggunakan aplikasi"):
            st.markdown(
                "1. Buka menu **Prediksi Harga** atau klik tombol **Mulai Prediksi**.\n"
                "2. Pilih merek, model, tahun, jarak tempuh, bahan bakar, transmisi, penjual, dan kepemilikan.\n"
                "3. Tekan tombol **Hitung Estimasi Harga** untuk menampilkan hasil prediksi.\n"
                "4. Gunakan **Simpan ke perbandingan** untuk membandingkan beberapa mobil sekaligus."
            )
        with st.expander("Arti kisaran wajar & persentil"):
            st.markdown(
                f"- **Kisaran wajar** adalah batas bawah dan atas dari prediksi ± **{m['MdAPE (%)']:.1f}%** "
                "(median error model pada data uji). Ini merupakan panduan praktis, bukan interval kepercayaan statistik.\n"
                "- **Persentil** menunjukkan posisi harga mobil terhadap seluruh iklan semerek di dataset. "
                "Misalnya persentil 80 berarti sekitar 80% iklan merek tersebut berharga lebih rendah."
            )

    with g3:
        st.markdown('<div style="font-size:13.5px;font-weight:700;color:#244A91;margin-bottom:.5rem;">3. Evaluasi & Batasan Model</div>', unsafe_allow_html=True)
        with st.expander("Seberapa akurat hasil prediksi?", expanded=True):
            st.markdown(
                f"Pada data uji (20% dataset), model **CatBoost** mencapai:\n"
                f"- **R² = {m['R2']:.3f}** (sekitar {m['R2']*100:.0f}% variasi harga dapat dijelaskan oleh model).\n"
                f"- **MAE = {inr(m['MAE'])}** dan **RMSE = {inr(m['RMSE'])}**.\n"
                f"- **Median error (MdAPE) = {m['MdAPE (%)']:.1f}%**, artinya separuh prediksi meleset sebesar itu atau lebih kecil.\n\n"
                "Persentase error relatif cenderung paling tinggi pada segmen mobil murah (sekitar 31,2%)."
            )
        with st.expander("Mata uang INR & konversi Rupiah"):
            st.markdown(
                "Dataset CarDekho berasal dari pasar mobil bekas di **India**, sehingga satuan harga asli menggunakan "
                "**Rupee India (INR / ₹)**. Nilai Rupiah (IDR) dihitung menggunakan kurs perkiraan yang dapat Anda sesuaikan sendiri, "
                "dan belum memperhitungkan pajak impor, bea, maupun perbedaan struktur harga pasar Indonesia."
            )
        with st.expander("Batasan prediksi yang perlu diketahui"):
            st.markdown(
                f"- Data berhenti pada tahun **{tahun_max}**, sehingga mobil keluaran lebih baru tidak tersedia.\n"
                "- Kondisi fisik kendaraan (riwayat kecelakaan, cat, servis, kelengkapan surat) tidak terekam di dataset.\n"
                "- Model mobil dengan jumlah iklan sangat sedikit (< 5 unit) memiliki tingkat keandalan lebih rendah.\n"
                "- Kombinasi spesifikasi yang sangat jarang muncul di dataset dapat menghasilkan estimasi kurang akurat."
            )

    st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

    # ---- Sorotan Data
    st.markdown('<div class="sec" style="margin-bottom:.65rem">Sorotan Singkat Dataset</div>', unsafe_allow_html=True)
    tot = len(data)
    urut = data.brand.value_counts()
    mb_all = data.groupby("brand").selling_price.agg(median="median", n="size")
    mb_ok = mb_all[mb_all.n >= 10]
    f_terbanyak = urut.index[0]
    f_mahal, f_murah = mb_ok["median"].idxmax(), mb_ok["median"].idxmin()

    f1, f2, f3, f4 = st.columns(4, gap="medium")
    f1.markdown(kpi("Merek Terbanyak", f"{f_terbanyak}", f"{urut.iloc[0] / tot * 100:.0f}% dari seluruh iklan"), unsafe_allow_html=True)
    f2.markdown(kpi("Median Termahal", f"{f_mahal}", f"Median {inr(mb_ok.loc[f_mahal, 'median'])}"), unsafe_allow_html=True)
    f3.markdown(kpi("Median Termurah", f"{f_murah}", f"Median {inr(mb_ok.loc[f_murah, 'median'])}"), unsafe_allow_html=True)
    f4.markdown(
        kpi(
            "Transmisi Manual",
            f"{(data.transmission == 'Manual').mean() * 100:.0f}%",
            f"Diesel: {(data.fuel == 'Diesel').mean() * 100:.0f}% dari seluruh iklan",
        ),
        unsafe_allow_html=True,
    )
    st.caption(f"Dihitung dari {len(data):,} iklan bersih setelah deduplikasi & pembersihan anomali. Kategori termahal/termurah hanya menghitung merek dengan minimal 10 iklan.")


# ================================================================== PREDIKSI HARGA
if halaman == "Prediksi Harga":
    st.session_state.setdefault("riwayat", [])
    st.session_state.setdefault("pred_snapshot", None)
    st.session_state.setdefault("pred_kurs", 190.0)

    kiri, kanan = st.columns([1.05, 1.0], gap="large")

    with kiri:
        with st.container(key="card_form"):
            st.markdown(
                '<div class="sec">Formulir Spesifikasi Kendaraan</div>'
                '<div class="sub">Lengkapi 8 parameter kendaraan di bawah ini, lalu tekan tombol <b>Hitung Estimasi Harga</b>.</div>',
                unsafe_allow_html=True,
            )

            st.markdown('<div class="form-group-title">1. Identitas Kendaraan</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            brand = c1.selectbox(
                "Merek mobil",
                list(art["brand_models"]),
                index=list(art["brand_models"]).index("Maruti") if "Maruti" in art["brand_models"] else 0,
                help="Pilih merek kendaraan yang tersedia pada dataset CarDekho.",
            )
            model_name = c2.selectbox(
                "Model mobil",
                art["brand_models"][brand],
                help="Daftar model menyesuaikan merek yang dipilih.",
            )
            year = st.slider(
                "Tahun produksi",
                *art["year_range"],
                value=min(2015, art["year_range"][1]),
                help=f"Tahun produksi kendaraan ({art['year_range'][0]}–{art['year_range'][1]}). Model mengubah tahun menjadi umur mobil terhadap tahun {REF}.",
            )

            st.markdown('<div class="form-group-title">2. Penggunaan & Spesifikasi Teknis</div>', unsafe_allow_html=True)
            km = st.number_input(
                "Jarak tempuh (km)",
                min_value=0,
                max_value=1_000_000,
                value=50_000,
                step=1_000,
                help="Total jarak yang telah ditempuh kendaraan pada odometer (dalam kilometer).",
            )
            c3, c4 = st.columns(2)
            fuel = c3.selectbox(
                "Jenis bahan bakar",
                opt["fuel"],
                index=opt["fuel"].index("Petrol"),
                format_func=lambda v: LABEL["fuel"].get(v, v),
            )
            transmission = c4.selectbox(
                "Sistem transmisi",
                opt["transmission"],
                index=opt["transmission"].index("Manual"),
                format_func=lambda v: LABEL["transmission"].get(v, v),
            )

            st.markdown('<div class="form-group-title">3. Riwayat Kepemilikan & Kurs</div>', unsafe_allow_html=True)
            c5, c6 = st.columns(2)
            seller = c5.selectbox(
                "Tipe penjual",
                opt["seller_type"],
                format_func=lambda v: LABEL["seller_type"].get(v, v),
            )
            owner = c6.selectbox(
                "Status kepemilikan",
                opt["owner"],
                format_func=lambda v: LABEL["owner"].get(v, v),
            )
            kurs = st.number_input(
                "Kurs perkiraan 1 ₹ (INR) ke Rupiah",
                min_value=50.0,
                max_value=500.0,
                value=190.0,
                step=1.0,
                help="Digunakan untuk mengonversi hasil prediksi Rupee (₹) ke perkiraan Rupiah (Rp).",
            )

            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            base_current = {
                "car_age": REF - year,
                "km_driven": km,
                "brand": brand,
                "model": model_name,
                "fuel": fuel,
                "seller_type": seller,
                "transmission": transmission,
                "owner": owner,
            }
            if st.button("Hitung Estimasi Harga", type="primary", use_container_width=True):
                st.session_state["pred_snapshot"] = {
                    **base_current,
                    "_year": year,
                }
                st.session_state["pred_kurs"] = kurs

    snap = st.session_state["pred_snapshot"]

    with kanan:
        if snap is None:
            st.markdown(
                f"""
                <div class="placeholder-card">
                  <h3>Siap Menghitung Estimasi Harga</h3>
                  <p>
                    Anda telah memilih spesifikasi berikut. Tekan tombol <b>Hitung Estimasi Harga</b> di sebelah kiri
                    untuk menjalankan model <b>{art['model_name']}</b> dan melihat estimasi nilai jual, kisaran wajar,
                    serta posisi harga di pasar.
                  </p>
                  <div class="spec-pills">
                    <span class="spec-pill">{brand} {model_name}</span>
                    <span class="spec-pill">Tahun {year}</span>
                    <span class="spec-pill">{km:,} km</span>
                    <span class="spec-pill">{LABEL['fuel'].get(fuel, fuel)}</span>
                    <span class="spec-pill">{LABEL['transmission'].get(transmission, transmission)}</span>
                    <span class="spec-pill">{LABEL['seller_type'].get(seller, seller)}</span>
                    <span class="spec-pill">{LABEL['owner'].get(owner, owner)}</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            pred_input = {k: snap[k] for k in art["features"]}
            pred_year = snap["_year"]
            pred_kurs = st.session_state["pred_kurs"]
            is_stale = (pred_input != base_current) or (pred_kurs != kurs)

            if is_stale:
                st.markdown(
                    f'<div class="info-strip">{SVG_INFO}<span>Spesifikasi pada formulir telah diubah. Tekan <b>Hitung Estimasi Harga</b> untuk memperbarui hasil.</span></div>',
                    unsafe_allow_html=True,
                )

            price = float(predict([pred_input])[0])
            lo = price * (1 - m["MdAPE (%)"] / 100)
            hi = price * (1 + m["MdAPE (%)"] / 100)

            p_brand = pred_input["brand"]
            p_model = pred_input["model"]
            same = data[(data.brand == p_brand) & (data.model == p_model)]
            n_model = len(same)
            ref = same if n_model >= 5 else data[data.brand == p_brand]
            
            persen = int(round((ref["selling_price"] < price).mean() * 100))
            bar_width = min(max(persen, 3), 97)
            st.markdown(
                f"""
                <div class="price-card">
                  <div class="lbl">Hasil Estimasi Harga Jual</div>
                  <div class="car-sub">{p_brand} {p_model} · {pred_year} · {pred_input['km_driven']:,} km · {LABEL['fuel'].get(pred_input['fuel'], pred_input['fuel'])} · {LABEL['transmission'].get(pred_input['transmission'], pred_input['transmission'])}</div>
                  <div class="big">{inr(price)}</div>
                  <div class="idr">≈ {idr(price * pred_kurs)} &nbsp;·&nbsp; {price / 1e5:,.2f} lakh INR</div>
                  <div class="rng">
                    <span>Batas bawah wajar<br><b>{inr(lo)}</b></span>
                    <span style="text-align:right">Batas atas wajar<br><b>{inr(hi)}</b></span>
                  </div>
                  <div class="track"><i style="left:{bar_width}%"></i></div>
                  <div class="price-note">
                    Kisaran dihitung dari ± median error model pada data uji ({m['MdAPE (%)']:.1f}%).
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            k1, k2 = st.columns(2, gap="medium")
            k1.markdown(
                kpi(
                    f"Median {p_brand} {p_model if n_model >= 5 else '(semua model)'}",
                    inr(ref.selling_price.median()),
                    f"Dari {len(ref):,} iklan di dataset",
                ),
                unsafe_allow_html=True,
            )
            k2.markdown(
                kpi(
                    f"Posisi di Pasar {p_brand}",
                    f"Persentil {persen:.0f}",
                    f"Lebih tinggi dari ~{persen:.0f}% iklan {p_brand}",
                ),
                unsafe_allow_html=True,
            )

            if n_model >= 5:
                st.markdown(
                    f'<span class="badge ok">{SVG_CHECK}<span>Data pembanding cukup ({n_model} iklan {p_brand} {p_model} tercatat)</span></span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<span class="badge warn">{SVG_WARN}<span>Data {p_brand} {p_model} hanya {n_model} iklan — gunakan estimasi dengan lebih hati-hati</span></span>',
                    unsafe_allow_html=True,
                )

            with st.container(key="card_ringkas_hasil"):
                st.markdown('<div class="sec">Ringkasan Hasil Prediksi</div>', unsafe_allow_html=True)
                arah_median = "di atas" if price >= ref.selling_price.median() else "di bawah"
                st.markdown(
                    f"Model **{art['model_name']}** memperkirakan harga jual **{p_brand} {p_model} ({pred_year})** "
                    f"sebesar **{inr(price)}** (sekitar **{idr(price * pred_kurs)}** dengan kurs Rp {pred_kurs:,.0f}/₹). "
                    f"Angka ini berada **{arah_median} median** kelompok referensi ({inr(ref.selling_price.median())}) "
                    f"dengan rentang referensi wajar **{inr(lo)} – {inr(hi)}**."
                )

            if st.button("Simpan ke Daftar Perbandingan", type="secondary", use_container_width=True):
                st.session_state.riwayat.append({
                    "Mobil": f"{p_brand} {p_model}",
                    "Tahun": pred_year,
                    "Km": pred_input["km_driven"],
                    "Bahan bakar": LABEL["fuel"].get(pred_input["fuel"], pred_input["fuel"]),
                    "Transmisi": LABEL["transmission"].get(pred_input["transmission"], pred_input["transmission"]),
                    "Prediksi (₹)": round(price),
                    "Perkiraan (Rp)": idr(price * pred_kurs),
                })
                st.success(f"{p_brand} {p_model} ({pred_year}) ditambahkan ke daftar perbandingan.")

    # ---- Analisis Sensitivitas & Data Pendukung (saat hasil sudah dihitung)
    if snap is not None:
        pred_input = {k: snap[k] for k in art["features"]}
        pred_year = snap["_year"]
        price = float(predict([pred_input])[0])
        p_brand = pred_input["brand"]
        p_model = pred_input["model"]
        same = data[(data.brand == p_brand) & (data.model == p_model)]
        ref = same if len(same) >= 5 else data[data.brand == p_brand]

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        a, b = st.columns(2, gap="large")
        with a:
            with st.container(key="card_tahun"):
                st.markdown(
                    '<div class="sec">Sensitivitas: Harga vs Tahun Produksi</div>'
                    '<div class="sub">Simulasi perubahan harga jika tahun produksi berubah (spesifikasi lain tetap).</div>',
                    unsafe_allow_html=True,
                )
                ys = list(range(art["year_range"][0], REF + 1))
                kurva = pd.DataFrame({"Tahun": ys, "Harga": predict([{**pred_input, "car_age": REF - y} for y in ys])})
                garis = alt.Chart(kurva).mark_area(
                    line={"color": BLUE, "strokeWidth": 2.5},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="rgba(36, 74, 145, 0.25)", offset=0),
                            alt.GradientStop(color="rgba(36, 74, 145, 0.01)", offset=1),
                        ],
                        x1=1, x2=1, y1=1, y2=0,
                    ),
                ).encode(
                    x=alt.X("Tahun:O", axis=alt.Axis(labelAngle=0, values=ys[::4])),
                    y=alt.Y("Harga:Q", title="Estimasi Harga (₹)", axis=alt.Axis(format="~s")),
                    tooltip=[alt.Tooltip("Tahun:O", title="Tahun"), alt.Tooltip("Harga:Q", title="Estimasi (₹)", format=",.0f")],
                )
                titik = alt.Chart(pd.DataFrame({"Tahun": [pred_year], "Harga": [price]})).mark_point(
                    size=140, filled=True, color=ACCENT, stroke="#FFFFFF", strokeWidth=2.5
                ).encode(
                    x="Tahun:O",
                    y="Harga:Q",
                    tooltip=[alt.Tooltip("Tahun:O", title="Pilihan Anda"), alt.Tooltip("Harga:Q", title="Prediksi (₹)", format=",.0f")],
                )
                tampil(garis + titik, 270)

        with b:
            with st.container(key="card_km"):
                st.markdown(
                    '<div class="sec">Sensitivitas: Harga vs Jarak Tempuh</div>'
                    '<div class="sub">Simulasi penyusutan nilai seiring bertambahnya jarak tempuh (spesifikasi lain tetap).</div>',
                    unsafe_allow_html=True,
                )
                kms = list(range(0, 300_001, 10_000))
                kurva2 = pd.DataFrame({"Km": kms, "Harga": predict([{**pred_input, "km_driven": k} for k in kms])})
                garis2 = alt.Chart(kurva2).mark_line(color=BLUE, strokeWidth=2.5).encode(
                    x=alt.X("Km:Q", title="Jarak tempuh (km)", axis=alt.Axis(format="~s")),
                    y=alt.Y("Harga:Q", title="Estimasi Harga (₹)", axis=alt.Axis(format="~s")),
                    tooltip=[alt.Tooltip("Km:Q", title="Jarak tempuh (km)", format=",.0f"), alt.Tooltip("Harga:Q", title="Estimasi (₹)", format=",.0f")],
                )
                titik2 = alt.Chart(pd.DataFrame({"Km": [pred_input["km_driven"]], "Harga": [price]})).mark_point(
                    size=140, filled=True, color=ACCENT, stroke="#FFFFFF", strokeWidth=2.5
                ).encode(
                    x="Km:Q",
                    y="Harga:Q",
                    tooltip=[alt.Tooltip("Km:Q", title="Pilihan Anda (km)", format=",.0f"), alt.Tooltip("Harga:Q", title="Prediksi (₹)", format=",.0f")],
                )
                tampil(garis2 + titik2, 270)

        with st.container(key="card_serupa"):
            st.markdown(
                '<div class="sec">Iklan Serupa di Dataset CarDekho</div>'
                '<div class="sub">Daftar iklan dengan merek/model yang sama, diurutkan dari tahun produksi terdekat.</div>',
                unsafe_allow_html=True,
            )
            sim = ref.assign(selisih=(ref.year - pred_year).abs()).sort_values(["selisih", "km_driven"]).head(6)
            st.dataframe(
                sim[["name", "year", "km_driven", "fuel", "transmission", "owner", "selling_price"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "name": "Nama Mobil",
                    "year": st.column_config.NumberColumn("Tahun", format="%d"),
                    "km_driven": st.column_config.NumberColumn("Jarak Tempuh (km)", format="%d"),
                    "fuel": "Bahan Bakar",
                    "transmission": "Transmisi",
                    "owner": "Kepemilikan",
                    "selling_price": st.column_config.NumberColumn("Harga Jual (₹)", format="₹ %d"),
                },
            )

    if st.session_state.riwayat:
        with st.container(key="card_riwayat"):
            st.markdown('<div class="sec">Perbandingan Prediksi Tersimpan</div>', unsafe_allow_html=True)
            st.dataframe(
                pd.DataFrame(st.session_state.riwayat),
                hide_index=True,
                width="stretch",
                column_config={
                    "Tahun": st.column_config.NumberColumn(format="%d"),
                    "Km": st.column_config.NumberColumn(format="%d"),
                    "Prediksi (₹)": st.column_config.NumberColumn(format="₹ %d"),
                },
            )
            if st.button("Hapus Semua Perbandingan", type="secondary"):
                st.session_state.riwayat = []
                st.rerun()

    with st.container(key="card_batas"):
        st.markdown('<div class="sec">Cara Membaca Hasil & Batasan Prediksi</div>', unsafe_allow_html=True)
        st.markdown(
            f"- **Kisaran wajar** bukan interval statistik formal, melainkan ± median error model pada data uji (**{m['MdAPE (%)']:.1f}%**).\n"
            f"- **Cakupan tahun data:** dataset berasal dari pasar CarDekho (India) dan berhenti di tahun **{art['year_range'][1]}**, sehingga mobil keluaran lebih baru tidak tersedia.\n"
            "- **Konversi Rupiah** memakai kurs perkiraan yang dapat diubah, bukan patokan harga pasar otomotif Indonesia.\n"
            "- **Faktor non-data:** kondisi fisik kendaraan (kecelakaan, riwayat servis, kelengkapan surat, warna) tidak diketahui oleh model.\n"
            "- **Jumlah iklan sedikit:** model mobil dengan kurang dari 5 iklan memiliki keandalan lebih rendah (ditandai dengan peringatan khusus).\n"
            "- **Kombinasi jarang:** spesifikasi yang sangat jarang muncul bersama di data latih dapat menghasilkan estimasi yang kurang stabil."
        )


# ================================================================== JELAJAH DATA
if halaman == "Jelajah Data":
    o1, o2, o3, o4 = st.columns(4, gap="medium")
    o1.markdown(kpi("Total Baris Mentah", f"{len(df):,}", "Data awal CarDekho"), unsafe_allow_html=True)
    o2.markdown(kpi("Duplikat Dibuang", f"{df.duplicated().sum():,}", f"Tersisa {len(data):,} data unik"), unsafe_allow_html=True)
    o3.markdown(kpi("Rentang Tahun", f"{df.year.min()}–{df.year.max()}", "Cakupan usia kendaraan"), unsafe_allow_html=True)
    o4.markdown(kpi("Median Harga", inr(data.selling_price.median()), "Berdasarkan data bersih"), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    # ---- Eksplorasi per Merek
    with st.container(key="card_jenis"):
        st.markdown(
            '<div class="sec">Eksplorasi Berdasarkan Merek</div>'
            '<div class="sub">Pilih merek kendaraan untuk melihat jumlah iklan, variasi model, median harga, dan rentang tahun produksinya.</div>',
            unsafe_allow_html=True,
        )
        urut = data.brand.value_counts()
        pilih = st.selectbox(
            "Pilih merek kendaraan",
            list(urut.index),
            format_func=lambda b: f"{b} ({urut[b]:,} iklan)",
            key="jelajah_merek",
        )
        sub = data[data.brand == pilih]
        j1, j2, j3, j4 = st.columns(4, gap="medium")
        j1.markdown(kpi("Jumlah Iklan", f"{len(sub):,}", f"Untuk merek {pilih}"), unsafe_allow_html=True)
        j2.markdown(kpi("Jumlah Model", f"{sub.model.nunique()}", "Model unik tercatat"), unsafe_allow_html=True)
        j3.markdown(kpi("Median Harga", inr(sub.selling_price.median()), f"≈ {idr(sub.selling_price.median() * 190)}"), unsafe_allow_html=True)
        j4.markdown(kpi("Rentang Tahun", f"{int(sub.year.min())}–{int(sub.year.max())}", "Tahun produksi terdata"), unsafe_allow_html=True)

        chips = "".join(f'<span class="tg">{mm}<b>{n}</b></span>' for mm, n in sub.model.value_counts().head(40).items())
        sisa_model = max(0, sub.model.nunique() - 40)
        extra_note = f" (menampilkan 40 model teratas dari {sub.model.nunique()} model)" if sisa_model > 0 else ""
        st.markdown(
            f'<div style="margin-top:.95rem">'
            f'<div style="font-size:12.5px;font-weight:500;color:{MUTED};margin-bottom:.35rem;">Daftar model kendaraan (angka = jumlah iklan){extra_note}</div>'
            f'{chips}</div>',
            unsafe_allow_html=True,
        )

    # ---- Distribusi Kategori & Median Harga per Merek
    t1, t2 = st.columns([0.95, 1.05], gap="large")
    with t1:
        with st.container(key="card_kategori"):
            st.markdown(
                '<div class="sec">Distribusi Kategori Fitur</div>'
                '<div class="sub">Komposisi pilihan bahan bakar, transmisi, penjual, dan kepemilikan pada dataset bersih.</div>',
                unsafe_allow_html=True,
            )
            for judul_kolom, kol in [
                ("Bahan Bakar", "fuel"),
                ("Transmisi", "transmission"),
                ("Tipe Penjual", "seller_type"),
                ("Kepemilikan Kendaraan", "owner"),
            ]:
                vc = data[kol].value_counts()
                tg = "".join(f'<span class="tg">{LABEL[kol].get(k, k)}<b>{v:,}</b></span>' for k, v in vc.items())
                st.markdown(
                    f'<div style="margin-bottom:.75rem;">'
                    f'<div style="font-size:12.5px;font-weight:600;color:{TEXT};margin-bottom:.2rem;">{judul_kolom}</div>'
                    f'{tg}</div>',
                    unsafe_allow_html=True,
                )
            st.caption("Kategori dengan jumlah iklan sangat sedikit (seperti bahan bakar Listrik: 1 iklan) memiliki tingkat kepastian prediksi yang lebih rendah.")

    with t2:
        with st.container(key="card_median_merek"):
            st.markdown(
                '<div class="sec">Median Harga per Merek</div>'
                '<div class="sub">Perbandingan median harga untuk merek dengan minimal 10 iklan (diurutkan dari tertinggi).</div>',
                unsafe_allow_html=True,
            )
            mb = data.groupby("brand").selling_price.agg(median="median", n="size").reset_index()
            mb = mb[mb.n >= 10].sort_values("median", ascending=False)
            chart_mb = alt.Chart(mb).mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5).encode(
                y=alt.Y("brand:N", sort="-x", title=None),
                x=alt.X("median:Q", title="Median Harga (₹)", axis=alt.Axis(format="~s")),
                color=alt.condition(
                    alt.datum.brand == pilih,
                    alt.value(ACCENT),
                    alt.value(BLUE),
                ),
                tooltip=[
                    alt.Tooltip("brand:N", title="Merek"),
                    alt.Tooltip("median:Q", title="Median Harga (₹)", format=",.0f"),
                    alt.Tooltip("n:Q", title="Jumlah Iklan", format=","),
                ],
            )
            tampil(chart_mb, 390)
            st.caption(f"Merek yang sedang dipilih ({pilih}) disorot oranye jika memiliki minimal 10 iklan.")

    # ---- Tabel Filter & Unduh CSV
    with st.container(key="card_filter"):
        st.markdown(
            '<div class="sec">Filter & Tabel Data Iklan</div>'
            '<div class="sub">Saring data iklan berdasarkan merek, bahan bakar, dan tahun produksi lalu unduh hasilnya dalam format CSV.</div>',
            unsafe_allow_html=True,
        )
        f1, f2, f3 = st.columns(3, gap="medium")
        pilih_merek = f1.multiselect("Filter merek", sorted(data.brand.unique()), placeholder="Semua merek")
        pilih_fuel = f2.multiselect(
            "Filter bahan bakar",
            opt["fuel"],
            format_func=lambda v: LABEL["fuel"].get(v, v),
            placeholder="Semua bahan bakar",
        )
        rentang = f3.slider(
            "Rentang tahun produksi",
            int(df.year.min()),
            int(df.year.max()),
            (int(df.year.min()), int(df.year.max())),
        )
        lihat = data[data.year.between(*rentang)]
        if pilih_merek:
            lihat = lihat[lihat.brand.isin(pilih_merek)]
        if pilih_fuel:
            lihat = lihat[lihat.fuel.isin(pilih_fuel)]

        st.caption(f"Menampilkan **{len(lihat):,}** dari **{len(data):,}** baris data bersih.")
        tabel = lihat[["name", "year", "selling_price", "km_driven", "fuel", "seller_type", "transmission", "owner"]]
        st.dataframe(
            tabel,
            hide_index=True,
            width="stretch",
            height=380,
            column_config={
                "name": "Nama Mobil",
                "year": st.column_config.NumberColumn("Tahun", format="%d"),
                "selling_price": st.column_config.NumberColumn("Harga (₹)", format="₹ %d"),
                "km_driven": st.column_config.NumberColumn("Jarak Tempuh (km)", format="%d"),
                "fuel": "Bahan Bakar",
                "seller_type": "Penjual",
                "transmission": "Transmisi",
                "owner": "Kepemilikan",
            },
        )
        st.download_button(
            "Unduh Hasil Filter (CSV)",
            tabel.to_csv(index=False).encode(),
            "mobil_bekas_filter.csv",
            "text/csv",
        )

    with st.expander("Arti Kolom Dataset"):
        st.markdown(
            """
| Kolom | Penjelasan |
|---|---|
| `name` | Nama lengkap kendaraan (dipecah menjadi fitur `brand` dan `model`) |
| `year` | Tahun produksi kendaraan (dikonversi menjadi `car_age`) |
| `selling_price` | Harga jual dalam Rupee India (INR / ₹) sebagai variabel target |
| `km_driven` | Total jarak tempuh kendaraan (kilometer) |
| `fuel` | Jenis bahan bakar (Bensin, Diesel, CNG, LPG, Listrik) |
| `seller_type` | Kategori penjual (Perorangan, Dealer, Dealer Trustmark) |
| `transmission` | Tipe transmisi (Manual atau Otomatis) |
| `owner` | Riwayat status kepemilikan kendaraan |
"""
        )


# ================================================================== GRAFIK PASAR
if halaman == "Grafik Pasar":
    st.caption(f"Seluruh visualisasi dihitung dari **{len(data):,} data iklan bersih** setelah deduplikasi & pembersihan anomali. Satuan harga menggunakan **Rupee (₹)** (1 lakh = ₹ 100.000).")

    batas = [0, 100_000, 200_000, 300_000, 500_000, 750_000, 1_000_000, 2_000_000, np.inf]
    label = ["<1 lakh", "1–2", "2–3", "3–5", "5–7,5", "7,5–10", "10–20", ">20 lakh"]
    sebaran = pd.cut(data.selling_price, batas, labels=label).value_counts(sort=False)

    g1, g2 = st.columns(2, gap="large")
    with g1:
        with st.container(key="card_g1"):
            st.markdown(
                '<div class="sec">Distribusi Rentang Harga Jual</div>'
                '<div class="sub">Pengelompokan jumlah iklan berdasarkan segmen harga (satuan lakh INR).</div>',
                unsafe_allow_html=True,
            )
            df_seb = pd.DataFrame({"Rentang": label, "Jumlah": sebaran.values})
            tampil(
                alt.Chart(df_seb).mark_bar(color=BLUE, cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                    x=alt.X("Rentang:N", sort=label, title="Rentang Harga (lakh ₹)", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Jumlah:Q", title="Jumlah Iklan"),
                    tooltip=[
                        alt.Tooltip("Rentang:N", title="Segmen Harga"),
                        alt.Tooltip("Jumlah:Q", title="Jumlah Iklan", format=","),
                    ],
                ),
                300,
            )
            st.markdown(
                '<div class="insight-box">Sebaran harga condong ke kanan: mayoritas mobil bekas berada di rentang 1–5 lakh (₹ 100 ribu – ₹ 500 ribu), sedangkan mobil di atas 20 lakh jumlahnya relatif sedikit.</div>',
                unsafe_allow_html=True,
            )

    with g2:
        with st.container(key="card_g2"):
            st.markdown(
                '<div class="sec">Tren Median Harga per Tahun Produksi</div>'
                '<div class="sub">Perkembangan nilai tengah harga jual dari tahun produksi 1992 hingga 2020.</div>',
                unsafe_allow_html=True,
            )
            per_tahun = data.groupby("year").selling_price.agg(median="median", jumlah="size").reset_index()
            tampil(
                alt.Chart(per_tahun).mark_line(color=ACCENT, strokeWidth=2.5, point=alt.OverlayMarkDef(color=ACCENT, size=48)).encode(
                    x=alt.X("year:O", title="Tahun Produksi", axis=alt.Axis(labelAngle=0, values=list(range(1992, 2021, 4)))),
                    y=alt.Y("median:Q", title="Median Harga (₹)", axis=alt.Axis(format="~s")),
                    tooltip=[
                        alt.Tooltip("year:O", title="Tahun"),
                        alt.Tooltip("median:Q", title="Median Harga (₹)", format=",.0f"),
                        alt.Tooltip("jumlah:Q", title="Jumlah Iklan", format=","),
                    ],
                ),
                300,
            )
            st.markdown(
                '<div class="insight-box">Semakin muda tahun produksi, median harga jual cenderung meningkat konsisten karena faktor depresiasi usia kendaraan.</div>',
                unsafe_allow_html=True,
            )

    g3, g4 = st.columns(2, gap="large")
    with g3:
        with st.container(key="card_g3"):
            st.markdown(
                '<div class="sec">10 Merek Mobil Terbanyak di Dataset</div>'
                '<div class="sub">Merek dengan volume iklan tertinggi di pasar CarDekho.</div>',
                unsafe_allow_html=True,
            )
            top = data.brand.value_counts().head(10).reset_index()
            top.columns = ["Merek", "Jumlah"]
            tampil(
                alt.Chart(top).mark_bar(color=NAVY, cornerRadiusTopRight=5, cornerRadiusBottomRight=5).encode(
                    y=alt.Y("Merek:N", sort="-x", title=None),
                    x=alt.X("Jumlah:Q", title="Jumlah Iklan"),
                    tooltip=[
                        alt.Tooltip("Merek:N", title="Merek"),
                        alt.Tooltip("Jumlah:Q", title="Jumlah Iklan", format=","),
                    ],
                ),
                300,
            )
            st.markdown(
                f'<div class="insight-box"><b>{top.iloc[0]["Merek"]}</b> dan <b>{top.iloc[1]["Merek"]}</b> mendominasi pasokan iklan mobil bekas di dataset, sehingga data pelatihan untuk merek ini sangat kaya.</div>',
                unsafe_allow_html=True,
            )

    with g4:
        with st.container(key="card_g4"):
            st.markdown(
                '<div class="sec">Median Harga Berdasarkan Bahan Bakar</div>'
                '<div class="sub">Perbandingan nilai tengah harga jual tiap jenis bahan bakar.</div>',
                unsafe_allow_html=True,
            )
            bb = data.groupby("fuel").selling_price.agg(median="median", jumlah="size").reset_index()
            bb["fuel_id"] = bb["fuel"].map(lambda v: LABEL["fuel"].get(v, v))
            tampil(
                alt.Chart(bb).mark_bar(color=ACCENT, cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                    x=alt.X("fuel_id:N", sort="-y", title="Jenis Bahan Bakar", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("median:Q", title="Median Harga (₹)", axis=alt.Axis(format="~s")),
                    tooltip=[
                        alt.Tooltip("fuel_id:N", title="Bahan Bakar"),
                        alt.Tooltip("median:Q", title="Median Harga (₹)", format=",.0f"),
                        alt.Tooltip("jumlah:Q", title="Jumlah Iklan", format=","),
                    ],
                ),
                300,
            )
            st.markdown(
                '<div class="insight-box">Mobil <b>Diesel</b> memiliki median harga lebih tinggi dibanding <b>Bensin</b>. Catatan: kategori <b>Listrik</b> hanya memiliki 1 iklan di dataset.</div>',
                unsafe_allow_html=True,
            )

    with st.container(key="card_g5"):
        st.markdown(
            '<div class="sec">Hubungan Jarak Tempuh terhadap Harga Jual</div>'
            '<div class="sub">Sampel acak 1.500 mobil dengan sumbu harga skala logaritma, dibedakan menurut jenis transmisi.</div>',
            unsafe_allow_html=True,
        )
        samp = data.sample(min(1500, len(data)), random_state=1).copy()
        samp["Transmisi"] = samp["transmission"].map(lambda v: LABEL["transmission"].get(v, v))
        tampil(
            alt.Chart(samp).mark_circle(size=44, opacity=0.58).encode(
                x=alt.X("km_driven:Q", title="Jarak Tempuh (km)", axis=alt.Axis(format="~s")),
                y=alt.Y("selling_price:Q", title="Harga Jual (₹, skala log)", scale=alt.Scale(type="log"), axis=alt.Axis(format="~s")),
                color=alt.Color(
                    "Transmisi:N",
                    scale=alt.Scale(domain=["Manual", "Otomatis"], range=[BLUE, ACCENT]),
                ),
                tooltip=[
                    alt.Tooltip("name:N", title="Mobil"),
                    alt.Tooltip("year:O", title="Tahun"),
                    alt.Tooltip("Transmisi:N", title="Transmisi"),
                    alt.Tooltip("km_driven:Q", title="Jarak Tempuh (km)", format=","),
                    alt.Tooltip("selling_price:Q", title="Harga (₹)", format=",.0f"),
                ],
            ),
            350,
        )
        st.markdown(
            '<div class="insight-box">Kendaraan bertransmisi <b>Otomatis</b> (oranye) cenderung terkonsentrasi di tingkat harga lebih tinggi dibanding <b>Manual</b> (biru), sementara jarak tempuh yang lebih rendah umumnya berasosiasi dengan harga lebih tinggi.</div>',
            unsafe_allow_html=True,
        )


# ================================================================== MODEL & NOTEBOOK
if halaman == "Model & Notebook":
    # 1. Informasi Dataset
    with st.container(key="card_ds_info"):
        st.markdown(
            '<div class="sec">1. Informasi Dataset & Fitur</div>'
            '<div class="sub">Ringkasan data latih dan uji yang digunakan pada eksperimen di notebook.</div>',
            unsafe_allow_html=True,
        )
        d1, d2, d3, d4 = st.columns(4, gap="medium")
        d1.markdown(kpi("Data Mentah", f"{len(df):,}", "Sumber: CarDekho (India)"), unsafe_allow_html=True)
        d2.markdown(kpi("Data Bersih", f"{len(data):,}", f"{df.duplicated().sum():,} duplikat dibuang"), unsafe_allow_html=True)
        d3.markdown(kpi("Pembagian Data", "80% / 20%", "Train set & Test set (seed=42)"), unsafe_allow_html=True)
        d4.markdown(kpi("Fitur & Target", f"{len(art['features'])} Fitur", "Target: selling_price (₹)"), unsafe_allow_html=True)

    # 2. Proses Preprocessing
    with st.container(key="card_alur"):
        st.markdown(
            '<div class="sec">2. Alur Pemrosesan & Pelatihan (Preprocessing Pipeline)</div>'
            '<div class="sub">Tahapan berurutan dari pembersihan data hingga model siap digunakan di aplikasi.</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="flow">
              <div class="step">
                <div class="step-num">1</div>
                <b>Pembersihan Duplikat</b>
                <span>Membuang baris duplikat sebelum split agar tidak terjadi kebocoran data (data leakage).</span>
              </div>
              <div class="step">
                <div class="step-num">2</div>
                <b>Feature Engineering</b>
                <span>Memecah <code>name</code> menjadi <code>brand</code> & <code>model</code>, lalu mengubah <code>year</code> menjadi <code>car_age</code>.</span>
              </div>
              <div class="step">
                <div class="step-num">3</div>
                <b>Train-Test Split (80:20)</b>
                <span>Data uji 20% disisihkan khusus untuk evaluasi akhir; pemilihan model memakai 5-fold CV pada data latih.</span>
              </div>
              <div class="step">
                <div class="step-num">4</div>
                <b>Preprocessing & Log Target</b>
                <span>Random Forest memakai StandardScaler + OneHotEncoder; CatBoost memproses kategori secara langsung. Target harga memakai transformasi log.</span>
              </div>
              <div class="step">
                <div class="step-num">5</div>
                <b>Perbandingan 5-Fold CV</b>
                <span>Membandingkan Baseline (median), Random Forest, dan CatBoost menggunakan skor MAE.</span>
              </div>
              <div class="step">
                <div class="step-num">6</div>
                <b>Tuning & Evaluasi Akhir</b>
                <span>Model terbaik dituning menggunakan RandomizedSearchCV lalu diuji pada data test dan disimpan ke <code>car_price_model.pkl</code>.</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 3. Hasil & Metrik Evaluasi Model
    st.markdown(
        f'<div class="sec" style="margin:.4rem 0 .65rem;">3. Hasil Evaluasi Model Final pada Data Uji — {art["model_name"]}</div>',
        unsafe_allow_html=True,
    )
    e1, e2, e3, e4 = st.columns(4, gap="medium")
    e1.markdown(kpi("Skor R²", f"{m['R2']:.3f}", f"{m['R2']*100:.0f}% variasi harga terjelaskan"), unsafe_allow_html=True)
    e2.markdown(kpi("MAE", inr(m["MAE"]), "Rata-rata selisih absolut"), unsafe_allow_html=True)
    e3.markdown(kpi("RMSE", inr(m["RMSE"]), "Penalti lebih besar untuk error ekstrem"), unsafe_allow_html=True)
    e4.markdown(kpi("Median Error (MdAPE)", f"{m['MdAPE (%)']:.1f}%", "Separuh prediksi meleset ≤ nilai ini"), unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    hasil, penting = evaluate()
    m1, m2 = st.columns(2, gap="large")
    with m1:
        with st.container(key="card_m1"):
            st.markdown(
                '<div class="sec">4. Algoritma yang Dibandingkan (5-Fold CV)</div>'
                '<div class="sub">MAE lebih kecil menunjukkan kesalahan rata-rata lebih rendah. Angka diambil dari hasil eksperimen notebook.</div>',
                unsafe_allow_html=True,
            )
            banding = pd.DataFrame({
                "Model": ["CatBoost", "Random Forest", "Baseline (median)"],
                "MAE": [102042, 116271, 273096],
                "R²": [0.764, 0.704, -0.063],
            })
            tampil(
                alt.Chart(banding).mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5).encode(
                    y=alt.Y("Model:N", sort="x", title=None),
                    x=alt.X("MAE:Q", title="MAE Cross-Validation (₹)", axis=alt.Axis(format="~s")),
                    color=alt.condition(alt.datum.Model == "CatBoost", alt.value(ACCENT), alt.value(SOFT)),
                    tooltip=[
                        alt.Tooltip("Model:N", title="Algoritma"),
                        alt.Tooltip("MAE:Q", title="MAE CV (₹)", format=",.0f"),
                        alt.Tooltip("R²:Q", title="R² CV", format=".3f"),
                    ],
                ),
                215,
            )
            st.dataframe(
                banding,
                hide_index=True,
                width="stretch",
                column_config={
                    "MAE": st.column_config.NumberColumn("MAE CV (₹)", format="₹ %d"),
                    "R²": st.column_config.NumberColumn("R² CV", format="%.3f"),
                },
            )

    with m2:
        with st.container(key="card_m2"):
            st.markdown(
                '<div class="sec">Fitur Paling Berpengaruh (Permutation Importance)</div>'
                '<div class="sub">Semakin besar kenaikan MAE saat nilai fitur diacak pada data uji, semakin penting peran fitur tersebut.</div>',
                unsafe_allow_html=True,
            )
            tampil(
                alt.Chart(penting).mark_bar(color=BLUE, cornerRadiusTopRight=5, cornerRadiusBottomRight=5).encode(
                    y=alt.Y("Fitur:N", sort="-x", title=None),
                    x=alt.X("Kenaikan MAE:Q", title="Kenaikan MAE (₹)", axis=alt.Axis(format="~s")),
                    tooltip=[
                        alt.Tooltip("Fitur:N", title="Fitur"),
                        alt.Tooltip("Kenaikan MAE:Q", title="Kenaikan MAE (₹)", format=",.0f"),
                    ],
                ),
                335,
            )

    with st.container(key="card_m3"):
        st.markdown(
            '<div class="sec">Harga Aktual vs Prediksi pada Data Uji</div>'
            '<div class="sub">Titik yang mendekati garis putus-putus oranye menandakan prediksi mendekati harga aktual (skala logaritma).</div>',
            unsafe_allow_html=True,
        )
        lim = [float(hasil.Aktual.min()), float(hasil.Aktual.max())]
        pts = alt.Chart(hasil).mark_circle(size=38, opacity=0.45, color=BLUE).encode(
            x=alt.X("Aktual:Q", title="Harga Aktual (₹, skala log)", scale=alt.Scale(type="log"), axis=alt.Axis(format="~s")),
            y=alt.Y("Prediksi:Q", title="Harga Prediksi (₹, skala log)", scale=alt.Scale(type="log"), axis=alt.Axis(format="~s")),
            tooltip=[
                alt.Tooltip("Aktual:Q", title="Aktual (₹)", format=",.0f"),
                alt.Tooltip("Prediksi:Q", title="Prediksi (₹)", format=",.0f"),
            ],
        )
        diag = alt.Chart(pd.DataFrame({"Aktual": lim, "Prediksi": lim})).mark_line(
            color=ACCENT, strokeDash=[6, 4], strokeWidth=2.5
        ).encode(
            x=alt.X("Aktual:Q", scale=alt.Scale(type="log")),
            y=alt.Y("Prediksi:Q", scale=alt.Scale(type="log")),
        )
        tampil(pts + diag, 350)

    p1, p2 = st.columns(2, gap="large")
    with p1:
        with st.container(key="card_mengapa"):
            st.markdown('<div class="sec">5. Informasi Model Final (CatBoost)</div>', unsafe_allow_html=True)
            st.markdown(
                "**Alasan Pemilihan CatBoost:**\n"
                "- Pada cross-validation awal, MAE CatBoost paling kecil (**₹ 102.042**) dibanding Random Forest (**₹ 116.271**) dan baseline median (**₹ 273.096**).\n"
                "- Setelah hyperparameter tuning, MAE CV CatBoost mencapai **₹ 101.948** (Random Forest **₹ 109.318**).\n"
                f"- Dataset memiliki banyak kategori ({data.brand.nunique()} merek, {data.model.nunique()} model). CatBoost menangani kolom kategorikal secara langsung tanpa one-hot encoding.\n"
                "- **Hyperparameter terbaik hasil tuning:** `depth = 4`, `learning_rate = 0.05`, `iterations = 800`, `l2_leaf_reg = 3`.\n\n"
                "**Transformasi Skala Logaritma:**\n"
                "Distribusi harga sangat miring ke kanan (sebagian kecil mobil mewah berharga jauh lebih tinggi). Transformasi log membantu menstabilkan pelatihan."
            )
    with p2:
        with st.container(key="card_metrik"):
            st.markdown('<div class="sec">6. Penjelasan Metrik Evaluasi</div>', unsafe_allow_html=True)
            st.markdown(
                f"- **MAE ({inr(m['MAE'])}):** rata-rata selisih absolut antara harga prediksi dan harga asli pada data uji.\n"
                f"- **RMSE ({inr(m['RMSE'])}):** menghukum kesalahan prediksi yang besar lebih berat. Nilai RMSE jauh di atas MAE karena ada sebagian kecil prediksi mobil mahal yang meleset besar.\n"
                f"- **R² ({m['R2']:.3f}):** sekitar **{m['R2']*100:.0f}%** variasi harga pada data uji dijelaskan model (baseline median bernilai −0,063).\n"
                f"- **Median Error ({m['MdAPE (%)']:.1f}%):** separuh prediksi pada data uji memiliki kesalahan sebesar ini atau lebih kecil.\n\n"
                "**Pemeriksaan Overfitting:**\n"
                "Skor R² pada data latih adalah **0,808** dan pada data uji **0,771**. Selisih yang kecil menunjukkan model dapat melakukan generalisasi dengan baik."
            )

    with st.container(key="card_segmen"):
        st.markdown(
            '<div class="sec">Kesalahan per Segmen Harga (Data Uji)</div>'
            '<div class="sub">Hasil evaluasi notebook yang dibagi menjadi empat kuartil berdasarkan harga aktual.</div>',
            unsafe_allow_html=True,
        )
        _seg_df = hasil.assign(
            abs_err=(hasil["Aktual"] - hasil["Prediksi"]).abs(),
            ape=(hasil["Aktual"] - hasil["Prediksi"]).abs() / hasil["Aktual"] * 100,
        )
        _seg_df["Segmen Harga"] = pd.qcut(
            _seg_df["Aktual"], 4, labels=["Murah", "Menengah-bawah", "Menengah-atas", "Mahal"]
        )
        seg = (
            _seg_df.groupby("Segmen Harga", observed=True)[["abs_err", "ape"]]
            .mean()
            .reset_index()
            .rename(columns={"abs_err": "Rata-rata selisih (₹)", "ape": "Rata-rata error (%)"})
        )
        st.dataframe(
            seg,
            hide_index=True,
            width="stretch",
            column_config={
                "Rata-rata selisih (₹)": st.column_config.NumberColumn(format="₹ %d"),
                "Rata-rata error (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
        st.caption("Selisih nominal terbesar terjadi pada segmen mahal, sedangkan persentase error relatif terbesar terjadi pada segmen murah.")

    st.caption("AutoNilai · Kelompok 05 · Tugas Besar Pembelajaran Mesin · Dataset CarDekho (India), harga dalam Rupee (₹).")

