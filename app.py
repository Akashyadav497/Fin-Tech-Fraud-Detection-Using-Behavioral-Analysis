"""
app.py — FraudShield AI v5.0  |  Developer Terminal Edition
============================================================
Coding-themed animations: falling code snippets, code symbol
particles, typing cursor, terminal aesthetics, syntax highlighting.
"""

import os, sys, json, traceback
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib, warnings

warnings.filterwarnings("ignore")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

MODEL_PATH  = os.path.join(PROJECT_DIR, "model.pkl")
SCALER_PATH = os.path.join(PROJECT_DIR, "scaler.pkl")
META_PATH   = os.path.join(PROJECT_DIR, "model_meta.json")
PLOTS_DIR   = os.path.join(PROJECT_DIR, "plots")

st.set_page_config(page_title="FraudShield AI", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

# ═══════════════════════════════════════════════════════════════════════════
# ULTIMATE ANIMATED CSS
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800;900&display=swap');

/* ══ DEEP SPACE BACKGROUND WITH MOVING GRADIENT MESH ══════════ */
.stApp {
    background: #0a0e1a !important;
    color: #e2e8f0;
    overflow-x: hidden;
}
.stApp::before {
    content: '';
    position: fixed; top: 0; left: 0; width: 200%; height: 200%;
    background:
        radial-gradient(circle at 20% 30%, rgba(244,63,94,0.08) 0%, transparent 40%),
        radial-gradient(circle at 80% 70%, rgba(139,92,246,0.08) 0%, transparent 40%),
        radial-gradient(circle at 50% 10%, rgba(245,158,11,0.06) 0%, transparent 35%),
        radial-gradient(circle at 10% 80%, rgba(20,184,166,0.06) 0%, transparent 35%),
        radial-gradient(circle at 90% 20%, rgba(59,130,246,0.05) 0%, transparent 35%);
    pointer-events: none; z-index: 0;
    animation: mesh-drift 20s ease-in-out infinite alternate;
}
@keyframes mesh-drift {
    0% { transform: translate(0, 0); }
    33% { transform: translate(-3%, -2%); }
    66% { transform: translate(2%, -3%); }
    100% { transform: translate(-2%, 2%); }
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
h1,h2,h3,h4,h5,h6 { color: #fff !important; font-weight: 700 !important; }
p, span, label, .stMarkdown p { color: #94a3b8 !important; }

/* ══ GLOWING ORBS ══════════════════════════════════════════════ */
.orbs { position: fixed; top:0; left:0; width:100%; height:100%; pointer-events:none; z-index:0; overflow:hidden; }
.orb {
    position: absolute; border-radius: 50%;
    filter: blur(60px);
    animation: orb-drift ease-in-out infinite alternate;
}
@keyframes orb-drift {
    0% { transform: translate(0, 0) scale(1); }
    25% { transform: translate(30px, -40px) scale(1.1); }
    50% { transform: translate(-20px, 30px) scale(0.9); }
    75% { transform: translate(40px, 20px) scale(1.05); }
    100% { transform: translate(-30px, -20px) scale(1); }
}

/* ══ HORIZONTAL CODE TICKER ════════════════════════════════════ */
.ticker {
    position: fixed; bottom: 0; left: 0; width: 100%; height: 28px;
    overflow: hidden; pointer-events: none; z-index: 1;
    background: rgba(10,14,26,0.85);
    border-top: 1px solid rgba(139,92,246,0.15);
}
.ticker-track {
    display: flex; white-space: nowrap;
    animation: ticker-scroll 40s linear infinite;
    font-family: 'Fira Code', monospace; font-size: 11px;
    line-height: 28px; color: #475569;
}
@keyframes ticker-scroll { 0% { transform: translateX(0); } 100% { transform: translateX(-50%); } }
.ticker-track span { margin: 0 40px; }
.t-kw { color: #c084fc; } .t-fn { color: #22d3ee; } .t-str { color: #fbbf24; }
.t-num { color: #f472b6; } .t-cmt { color: #334155; font-style: italic; }

/* ══ RISING SPARK PARTICLES ════════════════════════════════════ */
.sparks { position: fixed; top:0; left:0; width:100%; height:100%; pointer-events:none; z-index:0; overflow:hidden; }
.spark {
    position: absolute; border-radius: 50%;
    animation: spark-rise linear infinite;
    opacity: 0;
}
@keyframes spark-rise {
    0% { transform: translateY(100vh) scale(0); opacity: 0; }
    10% { opacity: 1; }
    50% { transform: translateY(50vh) scale(1.2); opacity: 0.8; }
    100% { transform: translateY(-5vh) scale(0.5); opacity: 0; }
}

/* ══ TWINKLING STARS ═══════════════════════════════════════════ */
.stars { position: fixed; top:0; left:0; width:100%; height:100%; pointer-events:none; z-index:0; }
.star {
    position: absolute; width: 2px; height: 2px; background: #fff; border-radius: 50%;
    animation: twinkle ease-in-out infinite alternate;
}
@keyframes twinkle {
    0% { opacity: 0; transform: scale(0.5); }
    100% { opacity: 0.7; transform: scale(1.3); }
}

/* ══ SIDEBAR ═══════════════════════════════════════════════════ */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #070a14 0%, #0e1225 50%, #070a14 100%) !important;
    border-right: 1px solid rgba(139,92,246,0.1);
}
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }

/* ══ GRADIENT KPI CARDS ════════════════════════════════════════ */
.holo-card {
    position: relative; border-radius: 20px;
    padding: 28px 16px; text-align: center;
    overflow: hidden;
    transition: all 0.5s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    animation: card-pop 0.7s ease-out forwards;
    opacity: 0;
}
.holo-card::before {
    content: '';
    position: absolute; top: -50%; left: -50%; width: 200%; height: 200%;
    background: conic-gradient(from 0deg, transparent 0%, rgba(255,255,255,0.04) 25%, transparent 50%);
    animation: spin-border 8s linear infinite;
}
@keyframes spin-border { 100% { transform: rotate(360deg); } }
.holo-card::after {
    content: '';
    position: absolute; top: 0; left: -100%; width: 50%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.08), transparent);
    animation: shine-sweep 4s ease-in-out infinite;
}
@keyframes shine-sweep { 0%{left:-100%} 50%{left:200%} 100%{left:200%} }
.holo-card:hover { transform: translateY(-12px) scale(1.05) rotateX(3deg); z-index: 10; }
@keyframes card-pop {
    from { opacity: 0; transform: translateY(30px) scale(0.92); }
    to { opacity: 1; transform: translateY(0) scale(1); }
}
.holo-card .icon {
    font-size: 2.2rem; margin-bottom: 8px; position: relative; z-index: 1;
    animation: icon-bounce 2s ease-in-out infinite;
}
@keyframes icon-bounce {
    0%,100% { transform: translateY(0); }
    50% { transform: translateY(-6px); }
}
.holo-card h2 {
    font-family: 'JetBrains Mono' !important; font-size: 2.4rem !important;
    font-weight: 800 !important; margin: 0; position: relative; z-index: 1; color: #fff !important;
    animation: num-count-in 0.8s ease-out forwards;
}
@keyframes num-count-in {
    from { opacity: 0; transform: scale(0.5) translateY(15px); }
    to { opacity: 1; transform: scale(1) translateY(0); }
}
.holo-card p {
    font-size: 0.7rem; letter-spacing: 2.5px; text-transform: uppercase;
    margin: 6px 0 0; position: relative; z-index: 1; color: rgba(255,255,255,0.65) !important;
}

/* Warm gradient card variants */
.h-cyan {
    background: linear-gradient(135deg, #0c4a6e 0%, #164e63 100%);
    border: 1px solid rgba(34,211,238,0.2);
    box-shadow: 0 8px 30px rgba(34,211,238,0.1);
}
.h-cyan:hover { box-shadow: 0 15px 50px rgba(34,211,238,0.2); }

.h-green {
    background: linear-gradient(135deg, #065f46 0%, #064e3b 100%);
    border: 1px solid rgba(52,211,153,0.2);
    box-shadow: 0 8px 30px rgba(52,211,153,0.1);
}
.h-green:hover { box-shadow: 0 15px 50px rgba(52,211,153,0.2); }

.h-red {
    background: linear-gradient(135deg, #9f1239 0%, #881337 100%);
    border: 1px solid rgba(251,113,133,0.2);
    box-shadow: 0 8px 30px rgba(244,63,94,0.1);
}
.h-red:hover { box-shadow: 0 15px 50px rgba(244,63,94,0.2); }

.h-magenta {
    background: linear-gradient(135deg, #6b21a8 0%, #581c87 100%);
    border: 1px solid rgba(192,132,252,0.2);
    box-shadow: 0 8px 30px rgba(139,92,246,0.1);
}
.h-magenta:hover { box-shadow: 0 15px 50px rgba(139,92,246,0.2); }

.h-gold {
    background: linear-gradient(135deg, #92400e 0%, #78350f 100%);
    border: 1px solid rgba(251,191,36,0.2);
    box-shadow: 0 8px 30px rgba(245,158,11,0.1);
}
.h-gold:hover { box-shadow: 0 15px 50px rgba(245,158,11,0.2); }

/* Stagger */
.d1{animation-delay:.1s} .d2{animation-delay:.15s} .d3{animation-delay:.2s} .d4{animation-delay:.25s} .d5{animation-delay:.3s}

/* ══ HERO TITLE ════════════════════════════════════════════════ */
.hero { text-align: center; padding: 5px 0; position: relative; }
.hero::before {
    content: ''; position: absolute; top: 50%; left: 50%; width: 200px; height: 200px;
    transform: translate(-50%,-50%);
    border: 2px solid rgba(192,132,252,0.12); border-radius: 50%;
    animation: hero-ring 3s ease-in-out infinite;
    pointer-events: none;
}
.hero::after {
    content: ''; position: absolute; top: 50%; left: 50%; width: 280px; height: 280px;
    transform: translate(-50%,-50%);
    border: 1px solid rgba(244,114,182,0.06); border-radius: 50%;
    animation: hero-ring 4s ease-in-out infinite reverse;
    pointer-events: none;
}
@keyframes hero-ring {
    0%,100% { transform: translate(-50%,-50%) scale(0.9); opacity: 0.2; }
    50% { transform: translate(-50%,-50%) scale(1.1); opacity: 0.6; }
}
.hero-title {
    font-family: 'Poppins', sans-serif !important; font-size: 2.4rem; font-weight: 800;
    background: linear-gradient(135deg, #f472b6, #c084fc, #22d3ee, #34d399);
    background-size: 300% 300%;
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    animation: gradient-shift 4s ease infinite;
    display: inline-block; position: relative; z-index: 1;
}
@keyframes gradient-shift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.hero-title::after {
    content: ' _';
    -webkit-text-fill-color: #c084fc;
    animation: blink 1s step-end infinite;
    font-weight: 400;
}
@keyframes blink { 0%,50%{opacity:1} 51%,100%{opacity:0} }
.hero-sub {
    font-family: 'Fira Code', monospace !important; font-size: 0.85rem;
    color: #64748b !important; letter-spacing: 1px; margin-top: 6px;
}
.hero-sub::before { content: '// '; color: #475569; }

/* ══ GRADIENT DIVIDER ══════════════════════════════════════════ */
.ndiv {
    height: 2px; border: none; margin: 1.5rem 0; border-radius: 2px;
    background: linear-gradient(90deg, transparent, #f472b6, #c084fc, #22d3ee, transparent);
    background-size: 200% auto;
    animation: divider-flow 4s linear infinite;
}
@keyframes divider-flow { to { background-position: 200% center; } }

/* ══ GLASS PANEL ═══════════════════════════════════════════════ */
.glass {
    background: rgba(255,255,255,0.02); backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.05); border-radius: 20px; padding: 24px;
    transition: all 0.4s ease;
}
.glass:hover { border-color: rgba(192,132,252,0.15); box-shadow: 0 0 30px rgba(139,92,246,0.06); }

/* ══ RESULT BOXES ══════════════════════════════════════════════ */
.result-safe {
    background: linear-gradient(135deg, #052e16 0%, #064e3b 100%);
    border: 2px solid #34d399; border-radius: 24px;
    padding: 44px; text-align: center; color: #34d399;
    font-weight: 800; box-shadow: 0 0 50px rgba(52,211,153,0.15);
    animation: pulse-safe 2.5s ease-in-out infinite;
    position: relative; overflow: hidden;
}
.result-safe::before {
    content: ''; position: absolute; top: -2px; left: -2px; right: -2px; bottom: -2px;
    background: linear-gradient(45deg, #34d399, transparent, #22d3ee, transparent, #34d399);
    background-size: 400% 400%; border-radius: 24px; z-index: -1;
    animation: border-dance 4s linear infinite;
}
@keyframes pulse-safe {
    0%,100% { box-shadow: 0 0 50px rgba(52,211,153,0.15); }
    50% { box-shadow: 0 0 80px rgba(52,211,153,0.3); }
}
.result-fraud {
    background: linear-gradient(135deg, #4c0519 0%, #881337 100%);
    border: 2px solid #fb7185; border-radius: 24px;
    padding: 44px; text-align: center; color: #fb7185;
    font-weight: 800; box-shadow: 0 0 50px rgba(244,63,94,0.15);
    animation: pulse-fraud 1.5s ease-in-out infinite;
    position: relative; overflow: hidden;
}
.result-fraud::before {
    content: ''; position: absolute; top: -2px; left: -2px; right: -2px; bottom: -2px;
    background: linear-gradient(45deg, #fb7185, transparent, #c084fc, transparent, #fb7185);
    background-size: 400% 400%; border-radius: 24px; z-index: -1;
    animation: border-dance 3s linear infinite;
}
@keyframes pulse-fraud {
    0%,100% { box-shadow: 0 0 50px rgba(244,63,94,0.15); }
    50% { box-shadow: 0 0 100px rgba(244,63,94,0.35); }
}
@keyframes border-dance { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }

/* ══ BUTTON RIPPLE ═════════════════════════════════════════════ */
.stButton button {
    background: linear-gradient(135deg, rgba(139,92,246,0.2), rgba(244,63,94,0.15)) !important;
    border: 1px solid rgba(192,132,252,0.25) !important; border-radius: 14px !important;
    color: #c4b5fd !important; font-weight: 600 !important; letter-spacing: 1px;
    transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
    position: relative; overflow: hidden;
}
.stButton button:hover {
    transform: translateY(-3px) scale(1.02) !important;
    box-shadow: 0 10px 30px rgba(139,92,246,0.2) !important;
    border-color: rgba(192,132,252,0.5) !important;
}
.stButton button::after {
    content: ''; position: absolute; top: 50%; left: 50%;
    width: 0; height: 0; border-radius: 50%;
    background: rgba(192,132,252,0.2);
    transition: all 0.6s ease;
}
.stButton button:active::after {
    width: 300px; height: 300px;
    margin-top: -150px; margin-left: -150px;
    opacity: 0;
}

/* ══ INFO BOX ══════════════════════════════════════════════════ */
.info-neon {
    background: rgba(139,92,246,0.04); border: 1px solid rgba(139,92,246,0.15);
    border-radius: 14px; padding: 14px 20px; font-size: 0.9rem;
    position: relative; overflow: hidden;
}
.info-neon * { color: #c4b5fd !important; }
.info-neon::before {
    content: ''; position: absolute; top: 0; left: -50%; width: 30%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(192,132,252,0.05), transparent);
    animation: info-shine 5s ease-in-out infinite;
}
@keyframes info-shine { 0%{left:-50%} 50%{left:120%} 100%{left:120%} }

/* ══ STAT CARD ═════════════════════════════════════════════════ */
.stat-card {
    background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.05);
    border-radius: 18px; padding: 22px; text-align: center;
    transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    animation: card-pop 0.8s ease-out forwards; opacity: 0;
}
.stat-card:hover { transform: translateY(-8px); border-color: rgba(192,132,252,0.2); box-shadow: 0 15px 40px rgba(139,92,246,0.08); }
.stat-label { font-size: 0.65rem; text-transform: uppercase; letter-spacing: 2.5px; color: #64748b !important; margin-bottom: 8px; }
.stat-value { font-family: 'JetBrains Mono' !important; font-size: 1.5rem; font-weight: 700; }

/* ══ FEED ITEMS ════════════════════════════════════════════════ */
.feed {
    background: rgba(255,255,255,0.02); border-left: 3px solid;
    border-radius: 0 14px 14px 0; padding: 12px 18px; margin-bottom: 8px;
    font-size: 0.85rem; animation: feed-slide 0.6s ease-out forwards; opacity: 0;
    transition: all 0.3s ease;
}
.feed:hover { background: rgba(255,255,255,0.04); transform: translateX(8px); }
@keyframes feed-slide {
    from { opacity: 0; transform: translateX(-30px); }
    to { opacity: 1; transform: translateX(0); }
}
.feed-ok { border-color: #34d399; }
.feed-bad { border-color: #fb7185; }

/* ══ TABS ══════════════════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] { gap: 8px; background: transparent; }
.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.02); border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.05); color: #64748b;
    transition: all 0.3s ease;
}
.stTabs [data-baseweb="tab"]:hover { border-color: rgba(192,132,252,0.2); }
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(139,92,246,0.1), rgba(244,63,94,0.08)) !important;
    border-color: rgba(192,132,252,0.3) !important;
    color: #c4b5fd !important;
    box-shadow: 0 0 20px rgba(139,92,246,0.08);
}
</style>

<!-- Glowing orbs drifting in background -->
<div class="orbs">
    <div class="orb" style="width:300px; height:300px; top:5%; left:10%; background:rgba(244,63,94,0.08); animation-duration:15s;"></div>
    <div class="orb" style="width:250px; height:250px; top:60%; left:70%; background:rgba(139,92,246,0.08); animation-duration:18s; animation-delay:3s;"></div>
    <div class="orb" style="width:200px; height:200px; top:30%; left:50%; background:rgba(245,158,11,0.06); animation-duration:12s; animation-delay:5s;"></div>
    <div class="orb" style="width:350px; height:350px; top:70%; left:5%;  background:rgba(20,184,166,0.06); animation-duration:20s; animation-delay:2s;"></div>
    <div class="orb" style="width:180px; height:180px; top:10%; left:80%; background:rgba(59,130,246,0.07); animation-duration:14s; animation-delay:4s;"></div>
    <div class="orb" style="width:220px; height:220px; top:45%; left:25%; background:rgba(244,114,182,0.05); animation-duration:17s; animation-delay:6s;"></div>
</div>

<!-- Rising spark particles -->
<div class="sparks">
    <div class="spark" style="left:5%;  width:4px; height:4px; background:#f472b6; animation-duration:8s;  animation-delay:0s;"></div>
    <div class="spark" style="left:15%; width:3px; height:3px; background:#c084fc; animation-duration:11s; animation-delay:1s;"></div>
    <div class="spark" style="left:25%; width:5px; height:5px; background:#22d3ee; animation-duration:9s;  animation-delay:3s;"></div>
    <div class="spark" style="left:35%; width:3px; height:3px; background:#fbbf24; animation-duration:12s; animation-delay:2s;"></div>
    <div class="spark" style="left:48%; width:4px; height:4px; background:#34d399; animation-duration:10s; animation-delay:5s;"></div>
    <div class="spark" style="left:58%; width:3px; height:3px; background:#fb7185; animation-duration:13s; animation-delay:1s;"></div>
    <div class="spark" style="left:68%; width:5px; height:5px; background:#818cf8; animation-duration:8s;  animation-delay:4s;"></div>
    <div class="spark" style="left:78%; width:3px; height:3px; background:#f472b6; animation-duration:11s; animation-delay:6s;"></div>
    <div class="spark" style="left:88%; width:4px; height:4px; background:#22d3ee; animation-duration:9s;  animation-delay:2s;"></div>
    <div class="spark" style="left:95%; width:3px; height:3px; background:#c084fc; animation-duration:14s; animation-delay:7s;"></div>
</div>

<!-- Twinkling stars -->
<div class="stars">
    <div class="star" style="top:8%;  left:12%; animation-duration:2s;"></div>
    <div class="star" style="top:15%; left:45%; animation-duration:3s; animation-delay:1s;"></div>
    <div class="star" style="top:25%; left:78%; animation-duration:2.5s; animation-delay:0.5s;"></div>
    <div class="star" style="top:40%; left:22%; animation-duration:4s; animation-delay:2s;"></div>
    <div class="star" style="top:55%; left:65%; animation-duration:2s; animation-delay:1.5s;"></div>
    <div class="star" style="top:68%; left:35%; animation-duration:3.5s; animation-delay:0.8s;"></div>
    <div class="star" style="top:80%; left:85%; animation-duration:2.5s; animation-delay:2.5s;"></div>
    <div class="star" style="top:12%; left:92%; animation-duration:3s; animation-delay:1.2s;"></div>
    <div class="star" style="top:72%; left:8%;  animation-duration:4s; animation-delay:3s;"></div>
    <div class="star" style="top:35%; left:55%; animation-duration:2s; animation-delay:0.3s;"></div>
    <div class="star" style="top:90%; left:42%; animation-duration:3s; animation-delay:1.8s;"></div>
    <div class="star" style="top:5%;  left:68%; animation-duration:2.5s;"></div>
</div>

<!-- Horizontal scrolling code ticker -->
<div class="ticker">
    <div class="ticker-track">
        <span><span class="t-kw">import</span> pandas <span class="t-kw">as</span> pd</span>
        <span><span class="t-fn">model.predict</span>(X_test)</span>
        <span>accuracy = <span class="t-num">0.998</span></span>
        <span><span class="t-kw">def</span> <span class="t-fn">detect_fraud</span>(txn):</span>
        <span><span class="t-str">"FraudShield v5.0"</span></span>
        <span>risk_score > <span class="t-num">0.85</span></span>
        <span><span class="t-cmt"># behavioral analysis</span></span>
        <span><span class="t-kw">for</span> batch <span class="t-kw">in</span> loader:</span>
        <span>f1 = <span class="t-num">1.000</span></span>
        <span><span class="t-fn">scaler.transform</span>(features)</span>
        <span><span class="t-kw">SELECT</span> * <span class="t-kw">FROM</span> transactions</span>
        <span><span class="t-cmt"># ROC-AUC: 1.000</span></span>
        <span><span class="t-kw">import</span> pandas <span class="t-kw">as</span> pd</span>
        <span><span class="t-fn">model.predict</span>(X_test)</span>
        <span>accuracy = <span class="t-num">0.998</span></span>
        <span><span class="t-kw">def</span> <span class="t-fn">detect_fraud</span>(txn):</span>
        <span><span class="t-str">"FraudShield v5.0"</span></span>
        <span>risk_score > <span class="t-num">0.85</span></span>
        <span><span class="t-cmt"># behavioral analysis</span></span>
        <span><span class="t-kw">for</span> batch <span class="t-kw">in</span> loader:</span>
        <span>f1 = <span class="t-num">1.000</span></span>
        <span><span class="t-fn">scaler.transform</span>(features)</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# PLOTLY THEME
# ═══════════════════════════════════════════════════════════════════════════
PLT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,14,26,0.5)",
           font=dict(family="Inter", color="#94a3b8"), margin=dict(t=45, b=25, l=25, r=25))
NEON = ["#22d3ee", "#c084fc", "#fbbf24", "#34d399", "#fb7185", "#818cf8", "#38bdf8", "#f472b6"]

# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADERS
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_raw_data():
    paysim = ["PS_20174392719_1491204439457_log.csv", "Synthetic_Financial_datasets_log.csv"]
    frames = [pd.read_csv(os.path.join(PROJECT_DIR, f)) for f in paysim if os.path.exists(os.path.join(PROJECT_DIR, f))]
    df = pd.concat(frames, ignore_index=True) if frames else pd.read_csv(os.path.join(PROJECT_DIR, "creditcard.csv"))
    for c in ["isFraud", "is_fraud", "Class"]:
        if c in df.columns: return df, c
    return df, df.columns[-1]

@st.cache_resource(show_spinner=False)
def load_model():
    m = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
    s = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None
    meta = json.load(open(META_PATH)) if os.path.exists(META_PATH) else {}
    return m, s, meta

# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:20px 0 5px;">
        <div style="font-size:3rem; filter: drop-shadow(0 0 15px rgba(192,132,252,0.4));">🛡️</div>
        <div style="font-family:'Poppins'; font-size:1.3rem; font-weight:800;
                    background:linear-gradient(135deg,#f472b6,#c084fc,#22d3ee);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    letter-spacing:2px;">FraudShield</div>
        <div style="font-family:'Fira Code'; font-size:0.6rem; color:#475569 !important; letter-spacing:2px; margin-top:4px;">
            // v5.0 aurora edition</div>
    </div>""", unsafe_allow_html=True)
    st.markdown('<div class="ndiv"></div>', unsafe_allow_html=True)

    page = st.radio("", ["📊 Dashboard", "🔍 Explorer", "⚡ Predict", "🧠 Insights", "📋 Batch Scan"],
                    index=0, label_visibility="collapsed")

    st.markdown('<div class="ndiv"></div>', unsafe_allow_html=True)
    try:
        _d, _t = load_raw_data(); _, _, _m = load_model()
        st.markdown(f"""<div style="padding:8px; text-align:center;">
            <div class="stat-label">System</div>
            <div style="color:#00ff80; font-weight:700; font-size:0.85rem; text-shadow:0 0 10px rgba(0,255,128,0.4);">● ONLINE</div>
            <div style="margin-top:14px;" class="stat-label">Monitored</div>
            <div style="color:#00ffff; font-family:'JetBrains Mono'; font-weight:700;">{len(_d):,}</div>
            <div style="margin-top:14px;" class="stat-label">Threats</div>
            <div style="color:#ff3250; font-family:'JetBrains Mono'; font-weight:700;">{int(_d[_t].sum())}</div>
            <div style="margin-top:14px;" class="stat-label">Engine</div>
            <div style="color:#ffd700; font-weight:600; font-size:0.8rem;">{_m.get('best_model','N/A')}</div>
        </div>""", unsafe_allow_html=True)
    except: pass


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.markdown("""<div class="hero"><div class="hero-title">THREAT DETECTION CENTER</div>
    <div class="hero-sub">Real-time behavioral analysis engine</div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="ndiv"></div>', unsafe_allow_html=True)

    try:
        df, tc = load_raw_data(); _, _, meta = load_model()
        total=len(df); fraud=int(df[tc].sum()); legit=total-fraud; rate=fraud/total if total>0 else 0
        best=meta.get("best_model","N/A")
        acc="N/A"
        if "comparison" in meta:
            for r in meta["comparison"]:
                if r["Model"]==best: acc=f"{float(r.get('Accuracy',0))*100:.1f}%"

        c1,c2,c3,c4,c5 = st.columns(5)
        cards = [
            (c1, "📦", f"{total:,}", "Transactions", "h-cyan", "d1"),
            (c2, "✅", f"{legit:,}", "Legitimate", "h-green", "d2"),
            (c3, "🚨", f"{fraud}", "Fraudulent", "h-red", "d3"),
            (c4, "📈", f"{rate:.2%}", "Fraud Rate", "h-magenta", "d4"),
            (c5, "🎯", acc, "Accuracy", "h-gold", "d5"),
        ]
        for col, icon, val, label, cls, delay in cards:
            with col:
                st.markdown(f'<div class="holo-card {cls} {delay}"><div class="icon">{icon}</div><h2>{val}</h2><p>{label}</p></div>', unsafe_allow_html=True)

        st.markdown("")
        st.markdown(f'<div class="info-neon">🏆 <b>{best}</b> &nbsp;|&nbsp; 🎯 {acc} &nbsp;|&nbsp; 📊 {len(meta.get("feature_names",[]))} features &nbsp;|&nbsp; ⚡ <span style="color:#34d399;">LIVE</span></div>', unsafe_allow_html=True)
        st.markdown("")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 🍩 Distribution")
            fig = go.Figure(go.Pie(labels=["Legitimate","Fraud"], values=[legit,fraud], hole=0.7,
                marker=dict(colors=["#34d399","#fb7185"], line=dict(color="#0a0e1a",width=5)),
                textinfo="label+percent", textfont=dict(size=13,color="#fff"),
                pull=[0, 0.05]))
            fig.update_layout(**PLT, height=370, showlegend=False)
            fig.add_annotation(text=f"<b style='color:#c084fc;font-family:JetBrains Mono;font-size:24px;'>{rate:.1%}</b><br><span style='color:#64748b;font-size:12px;'>FRAUD RATE</span>",
                             x=0.5,y=0.5,font=dict(size=16),showarrow=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### 💰 Amount Distribution")
            if "amount" in df.columns:
                p_df = df[["amount",tc]].copy(); p_df["L"] = p_df[tc].map({0:"Legit",1:"Fraud"})
                fig = px.histogram(p_df, x="amount", color="L", nbins=60,
                    color_discrete_map={"Legit":"#22d3ee","Fraud":"#fb7185"}, barmode="overlay", opacity=0.75)
                fig.update_layout(**PLT, height=370, xaxis_title="Amount ($)", yaxis_title="Count")
                st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            if "step" in df.columns:
                st.markdown("#### ⏱️ Fraud Timeline")
                fts = df[df[tc]==1].groupby("step").size().reset_index(name="cnt")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fts["step"],y=fts["cnt"], fill="tozeroy",
                    fillcolor="rgba(192,132,252,0.1)", line=dict(color="#c084fc",width=2.5,
                    shape="spline"), mode="lines"))
                fig.update_layout(**PLT, height=320, xaxis_title="Time Step", yaxis_title="Count")
                st.plotly_chart(fig, use_container_width=True)

        with col4:
            if "type" in df.columns:
                st.markdown("#### 🏷️ Risk by Type")
                tf=df.groupby("type")[tc].agg(["sum","count"]).reset_index()
                tf.columns=["Type","Fraud","Total"]; tf["Rate"]=tf["Fraud"]/tf["Total"]
                fig = go.Figure(go.Bar(x=tf["Type"],y=tf["Rate"],
                    marker=dict(color=tf["Rate"], colorscale=[[0,"#34d399"],[0.5,"#fbbf24"],[1,"#fb7185"]],
                    cornerradius=8),
                    text=tf["Rate"].apply(lambda x:f"{x:.1%}"), textposition="outside",
                    textfont=dict(color="#fff",size=12)))
                fig.update_layout(**PLT, height=320, yaxis_title="Fraud Rate")
                st.plotly_chart(fig, use_container_width=True)

        # Stats
        if "amount" in df.columns:
            st.markdown("#### 📊 Statistics")
            fr=df[df[tc]==1]; lg=df[df[tc]==0]
            stats=[("Avg Fraud","${:,.0f}".format(fr["amount"].mean()),"#fb7185"),
                   ("Avg Legit","${:,.0f}".format(lg["amount"].mean()),"#34d399"),
                   ("Max Fraud","${:,.0f}".format(fr["amount"].max()),"#fbbf24"),
                   ("High Risk","{}".format(len(df[df["type"].isin(["TRANSFER","CASH_OUT"])] if "type" in df.columns else [])),"#22d3ee")]
            cols = st.columns(4)
            for col,(lb,vl,clr) in zip(cols,stats):
                with col:
                    st.markdown(f'<div class="stat-card"><div class="stat-label">{lb}</div><div class="stat-value" style="color:{clr};">{vl}</div></div>', unsafe_allow_html=True)

        # Sunburst chart
        if "type" in df.columns:
            st.markdown("#### 🌀 Transaction Sunburst")
            sb_data = df.groupby(["type",tc]).size().reset_index(name="count")
            sb_data["label"] = sb_data[tc].map({0:"Legit",1:"Fraud"})
            fig = px.sunburst(sb_data, path=["type","label"], values="count",
                color="count", color_continuous_scale=["#0a0e1a","#c084fc","#fb7185"])
            fig.update_layout(**PLT, height=400)
            fig.update_traces(textfont=dict(color="#fff",size=12))
            st.plotly_chart(fig, use_container_width=True)

        # Activity feed
        st.markdown("#### 🔴 Live Activity Feed")
        if "type" in df.columns:
            for i,(_,row) in enumerate(df.sample(n=min(8,len(df)),random_state=42).iterrows()):
                f = row[tc]==1; c="feed-bad" if f else "feed-ok"; ic="🚨" if f else "✅"; s="FRAUD" if f else "OK"
                st.markdown(f'<div class="feed {c}" style="animation-delay:{i*0.08}s;">{ic} <b>{row.get("type","TXN")}</b> &nbsp;|&nbsp; ${row["amount"]:,.2f} &nbsp;|&nbsp; <span style="color:{"#fb7185" if f else "#34d399"};">{s}</span></div>', unsafe_allow_html=True)

    except Exception as e:
        st.error(str(e)); st.code(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2: DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════
elif page == "🔍 Explorer":
    st.markdown("""<div class="hero"><div class="hero-title">DATA EXPLORER</div>
    <div class="hero-sub">Interactive transaction analysis</div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="ndiv"></div>', unsafe_allow_html=True)

    try:
        df, tc = load_raw_data()
        fc1,fc2,fc3 = st.columns(3)
        with fc1: types = st.multiselect("Type", df["type"].unique().tolist(), default=df["type"].unique().tolist()) if "type" in df.columns else None
        with fc2: amt = st.slider("Amount ($)", float(df["amount"].min()), float(df["amount"].max()), (float(df["amount"].min()), float(df["amount"].max()))) if "amount" in df.columns else None
        with fc3: ff = st.selectbox("Filter", ["All","Fraud Only","Legitimate Only"])

        filt=df.copy()
        if types: filt=filt[filt["type"].isin(types)]
        if amt: filt=filt[(filt["amount"]>=amt[0])&(filt["amount"]<=amt[1])]
        if ff=="Fraud Only": filt=filt[filt[tc]==1]
        elif ff=="Legitimate Only": filt=filt[filt[tc]==0]

        st.markdown(f'<div class="info-neon">Showing <b>{len(filt):,}</b> / <b>{len(df):,}</b></div>', unsafe_allow_html=True)
        st.markdown("")
        st.dataframe(filt.head(500), use_container_width=True, hide_index=True, height=350)

        c1,c2 = st.columns(2)
        with c1:
            st.markdown("#### 📦 Box Plot")
            if "amount" in filt.columns:
                p=filt.copy(); p["C"]=p[tc].map({0:"Legit",1:"Fraud"})
                fig=px.box(p,x="C",y="amount",color="C",color_discrete_map={"Legit":"#22d3ee","Fraud":"#fb7185"})
                fig.update_layout(**PLT,height=350); st.plotly_chart(fig,use_container_width=True)
        with c2:
            st.markdown("#### 🔗 Top Correlations")
            num=filt.select_dtypes(include=[np.number])
            if tc in num.columns and len(num.columns)>1:
                ct=num.corr()[tc].drop(tc).sort_values(key=abs,ascending=False).head(10)
                fig=go.Figure(go.Bar(x=ct.values,y=ct.index,orientation="h",
                    marker=dict(color=ct.values,colorscale=[[0,"#22d3ee"],[0.5,"#fbbf24"],[1,"#fb7185"]],
                    cornerradius=6)))
                fig.update_layout(**PLT,height=350,xaxis_title="Correlation",yaxis={"categoryorder":"total ascending"})
                st.plotly_chart(fig,use_container_width=True)

    except Exception as e:
        st.error(str(e)); st.code(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3: PREDICT
# ═══════════════════════════════════════════════════════════════════════════
elif page == "⚡ Predict":
    st.markdown("""<div class="hero"><div class="hero-title">THREAT ANALYZER</div>
    <div class="hero-sub">Instant fraud risk assessment</div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="ndiv"></div>', unsafe_allow_html=True)

    try:
        model,scaler,meta = load_model()
        fn = meta.get("feature_names",[])
        if not model: st.error("Model not found!"); st.stop()
        df, tc = load_raw_data()

        cf, cr = st.columns([1,1])
        with cf:
            st.markdown("#### 📝 Transaction Input")
            with st.form("pred"):
                tt = st.selectbox("Type", ["PAYMENT","TRANSFER","CASH_OUT","DEBIT","CASH_IN"])
                r1,r2 = st.columns(2)
                with r1:
                    amt=st.number_input("Amount ($)",0.0,value=181000.0,step=1000.0)
                    oo=st.number_input("Sender Old Bal",0.0,value=181000.0,step=1000.0)
                    od=st.number_input("Recv Old Bal",0.0,value=0.0,step=500.0)
                with r2:
                    stp=st.number_input("Time Step",1,744,1)
                    no=st.number_input("Sender New Bal",0.0,value=0.0,step=1000.0)
                    nd=st.number_input("Recv New Bal",0.0,value=0.0,step=500.0)
                im=st.checkbox("Merchant Destination")
                sub=st.form_submit_button("⚡ ANALYZE", use_container_width=True)

        if sub:
            raw={"step":stp,"amount":amt,"oldbalanceOrg":oo,"newbalanceOrig":no,"oldbalanceDest":od,"newbalanceDest":nd,
                "balance_change_ratio":(oo-no)/oo if oo>0 else 0,"amount_to_balance_ratio":amt/oo if oo>0 else 0,
                "balance_error_orig":oo-amt-no,"balance_error_dest":od+amt-nd,"is_merchant":int(im),
                "is_high_risk_type":int(tt in["TRANSFER","CASH_OUT"]),"sender_txn_count":1,"sender_avg_amount":amt,
                "sender_std_amount":0,"sender_max_amount":amt,"amount_zscore":0,"hour_of_day":stp%24,
                "is_night":1 if stp%24<6 else 0,"day_number":stp//24,
                "is_large_amount":1 if amt>=float(df["amount"].quantile(0.95)) else 0,
                "emptied_account":1 if(no==0 and oo>0)else 0}
            for c in["CASH_IN","CASH_OUT","DEBIT","PAYMENT","TRANSFER"]: raw[f"type_{c}"]=1 if tt==c else 0

            idf=pd.DataFrame([raw])
            for f in fn:
                if f not in idf.columns: idf[f]=0.0
            idf=idf[fn]; sc=scaler.transform(idf)
            if hasattr(model,"predict_proba"): proba=float(model.predict_proba(sc)[0][1]); pred=1 if proba>=0.5 else 0
            else: pred=1 if model.predict(sc)[0]==-1 else 0; proba=float(pred)
            risk=proba*100

            with cr:
                st.markdown("#### 🎯 Result")
                if pred==0:
                    st.markdown(f'<div class="result-safe"><div style="font-size:3rem;">✅</div><div style="font-size:1.3rem; margin:10px 0;">LEGITIMATE</div><div style="font-family:JetBrains Mono; font-size:3rem;">{risk:.1f}%</div><div style="font-size:0.8rem; opacity:0.6;">RISK SCORE</div></div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="result-fraud"><div style="font-size:3rem;">🚨</div><div style="font-size:1.3rem; margin:10px 0;">FRAUD DETECTED</div><div style="font-family:JetBrains Mono; font-size:3rem;">{risk:.1f}%</div><div style="font-size:0.8rem; opacity:0.6;">RISK SCORE</div></div>', unsafe_allow_html=True)

                st.markdown("")
                fig=go.Figure(go.Indicator(mode="gauge+number",value=risk,
                    number={"suffix":"%","font":{"size":34,"color":"#fff","family":"JetBrains Mono"}},
                    gauge={"axis":{"range":[0,100],"tickcolor":"#333"},"bar":{"color":"#ff3250" if risk>50 else "#00ff80","thickness":0.3},
                    "bgcolor":"rgba(5,5,16,0.8)","borderwidth":1,"bordercolor":"rgba(255,255,255,0.08)",
                    "steps":[{"range":[0,30],"color":"rgba(0,255,128,0.06)"},{"range":[30,70],"color":"rgba(255,215,0,0.06)"},
                             {"range":[70,100],"color":"rgba(255,50,80,0.06)"}]}))
                fig.update_layout(**PLT,height=250); st.plotly_chart(fig,use_container_width=True)

                # Radar
                st.markdown("#### 🕸️ Risk Factors")
                rf={"Amount":min(amt/df["amount"].quantile(0.95),1.0) if "amount" in df.columns else 0,
                    "Balance":raw.get("balance_change_ratio",0),"Type":1.0 if tt in["TRANSFER","CASH_OUT"]else 0.2,
                    "Time":0.8 if raw.get("is_night",0)else 0.2,"Emptied":float(raw.get("emptied_account",0))}
                cats=list(rf.keys())+[list(rf.keys())[0]]; vals=list(rf.values())+[list(rf.values())[0]]
                fig=go.Figure(go.Scatterpolar(r=vals,theta=cats,fill="toself",
                    fillcolor="rgba(192,132,252,0.12)",
                    line=dict(color="#c084fc",width=2.5),marker=dict(color="#f472b6",size=8)))
                fig.update_layout(**PLT,height=300,polar=dict(bgcolor="rgba(10,14,26,0.5)",
                    radialaxis=dict(visible=True,range=[0,1],gridcolor="rgba(255,255,255,0.04)",tickfont=dict(color="#475569")),
                    angularaxis=dict(gridcolor="rgba(255,255,255,0.04)",tickfont=dict(color="#94a3b8"))))
                st.plotly_chart(fig,use_container_width=True)
        else:
            with cr:
                st.markdown("""<div class="glass" style="text-align:center; padding:80px 30px;">
                    <div style="font-size:5rem; filter:drop-shadow(0 0 30px rgba(0,255,255,0.3)); animation:pulse-safe 2s infinite;">⚡</div>
                    <div style="font-family:'Orbitron'; font-size:1rem; color:#00ffff; letter-spacing:3px; margin-top:16px;">AWAITING INPUT</div>
                    <div style="font-size:0.8rem; color:#3a3a5a; margin-top:10px;">Enter details and click Analyze</div>
                </div>""", unsafe_allow_html=True)

    except Exception as e:
        st.error(str(e)); st.code(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 4: INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════
elif page == "🧠 Insights":
    st.markdown("""<div class="hero"><div class="hero-title">MODEL COMMAND CENTER</div>
    <div class="hero-sub">Performance analytics and intelligence</div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="ndiv"></div>', unsafe_allow_html=True)

    try:
        model,scaler,meta = load_model(); best=meta.get("best_model","N/A"); fn=meta.get("feature_names",[])

        st.markdown("#### 🏆 Model Arena")
        if "comparison" in meta:
            cdf=pd.DataFrame(meta["comparison"])
            st.dataframe(cdf,use_container_width=True,hide_index=True)

            sup=cdf[cdf["ROC-AUC"]!="N/A"].copy()
            if len(sup)>0:
                fig=go.Figure()
                for i,m in enumerate(["Accuracy","Precision","Recall","F1-Score"]):
                    fig.add_trace(go.Bar(name=m,x=sup["Model"],y=sup[m].astype(float),marker_color=NEON[i],
                        text=sup[m].astype(float).apply(lambda x:f"{x:.3f}"),textposition="outside",textfont=dict(color="#fff",size=11)))
                fig.update_layout(**PLT,barmode="group",height=420,yaxis=dict(range=[0,1.15]),title="Model Performance")
                st.plotly_chart(fig,use_container_width=True)

        st.markdown(f'<div class="info-neon">🏆 <b>Champion:</b> {best}</div>', unsafe_allow_html=True)
        st.markdown("")

        t1,t2,t3,t4 = st.tabs(["Confusion Matrix","ROC Curve","PR Curve","Features"])
        for t,f in zip([t1,t2,t3],["confusion_matrix.png","roc_curve.png","precision_recall.png"]):
            with t:
                p=os.path.join(PLOTS_DIR,f)
                if os.path.exists(p): st.image(p,use_container_width=True)
                else: st.warning("Not found")

        with t4:
            if model and hasattr(model,"feature_importances_"):
                imp=model.feature_importances_; fi=pd.DataFrame({"F":fn,"I":imp}).sort_values("I",ascending=True).tail(15)
                fig=go.Figure(go.Bar(x=fi["I"],y=fi["F"],orientation="h",
                    marker=dict(color=fi["I"],colorscale=[[0,"#0a0e1a"],[0.3,"#22d3ee"],[0.6,"#c084fc"],[1,"#fb7185"]],
                    cornerradius=6)))
                fig.update_layout(**PLT,height=480,title="Top 15 Features")
                st.plotly_chart(fig,use_container_width=True)

                # Treemap
                st.markdown("#### 🗺️ Feature Importance Map")
                fi_all=pd.DataFrame({"Feature":fn,"Importance":imp}).sort_values("Importance",ascending=False).head(15)
                fig=px.treemap(fi_all,path=["Feature"],values="Importance",color="Importance",
                    color_continuous_scale=["#0a0e1a","#c084fc","#fb7185"])
                fig.update_layout(**PLT,height=400)
                fig.update_traces(textfont=dict(color="#fff",size=13))
                st.plotly_chart(fig,use_container_width=True)

        st.markdown("#### 📖 Feature Guide")
        desc={"balance_change_ratio":"Balance fraction consumed","amount_to_balance_ratio":"Amount vs balance ratio",
              "balance_error_orig":"Sender balance discrepancy","balance_error_dest":"Receiver balance discrepancy",
              "is_high_risk_type":"TRANSFER/CASH_OUT flag","amount_zscore":"Z-score vs sender history",
              "is_night":"Night transaction flag","emptied_account":"Account emptied to zero"}
        st.dataframe(pd.DataFrame(list(desc.items()),columns=["Feature","Description"]),use_container_width=True,hide_index=True)

    except Exception as e:
        st.error(str(e)); st.code(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 5: BATCH SCAN
# ═══════════════════════════════════════════════════════════════════════════
elif page == "📋 Batch Scan":
    st.markdown("""<div class="hero"><div class="hero-title">BATCH THREAT SCANNER</div>
    <div class="hero-sub">Bulk transaction analysis</div></div>""", unsafe_allow_html=True)
    st.markdown('<div class="ndiv"></div>', unsafe_allow_html=True)

    try:
        model,scaler,meta = load_model(); fn=meta.get("feature_names",[])
        if not model: st.error("Model not found!"); st.stop()
        df, tc = load_raw_data()

        n=st.slider("Sample size",5,min(200,len(df)),25)
        if st.button("🔍 INITIATE SCAN",use_container_width=True):
            batch=df.sample(n=n,random_state=np.random.randint(10000)).copy()
            from feature_engineering import engineer_features
            bf=engineer_features(batch.copy(),tc)
            drops=[c for c in["nameOrig","nameDest","isFlaggedFraud","_source"]if c in bf.columns]
            bc=bf.drop(columns=drops,errors="ignore")
            cats=[c for c in bc.select_dtypes(include=["object","category"]).columns if c!=tc]
            if cats: bc=pd.get_dummies(bc,columns=cats,drop_first=False,dtype=int)
            X=bc.drop(columns=[tc],errors="ignore")
            for f in fn:
                if f not in X.columns: X[f]=0.0
            X=X[fn]; Xs=scaler.transform(X)
            if hasattr(model,"predict_proba"): pb=model.predict_proba(Xs)[:,1]; pr=(pb>=0.5).astype(int)
            else: pr=np.where(model.predict(Xs)==-1,1,0); pb=pr.astype(float)
            det=pr.sum()

            c1,c2,c3=st.columns(3)
            with c1: st.markdown(f'<div class="holo-card h-cyan"><h2>{n}</h2><p>Scanned</p></div>',unsafe_allow_html=True)
            with c2: st.markdown(f'<div class="holo-card h-red"><h2>{det}</h2><p>Threats</p></div>',unsafe_allow_html=True)
            with c3: st.markdown(f'<div class="holo-card h-green"><h2>{n-det}</h2><p>Clean</p></div>',unsafe_allow_html=True)

            st.markdown("")
            res=batch.copy(); res["Status"]=["🚨 THREAT" if p else "✅ CLEAR" for p in pr]
            res["Risk"]=[f"{p*100:.1f}%" for p in pb]
            sc2 = ["Status","Risk"]
            if "type" in res.columns: sc2=["type","amount"]+sc2
            elif "amount" in res.columns: sc2=["amount"]+sc2
            st.dataframe(res[sc2],use_container_width=True,hide_index=True,height=400)

            fig=px.histogram(x=pb*100,nbins=20,color_discrete_sequence=["#c084fc"])
            fig.update_layout(**PLT,height=300,xaxis_title="Risk Score (%)",yaxis_title="Count",title="Risk Distribution")
            st.plotly_chart(fig,use_container_width=True)

    except Exception as e:
        st.error(str(e)); st.code(traceback.format_exc())
