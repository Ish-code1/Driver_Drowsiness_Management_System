"""
app.py — Streamlit Dashboard for Driver Drowsiness Detector
All core detection logic lives in driver.py (unchanged).
This file ONLY handles the UI layer.
"""

import streamlit as st
import cv2
import numpy as np
import time
from collections import deque
import base64

# ─────────────────────────────────────────────
# Import ONLY the logic pieces from driver.py
# ─────────────────────────────────────────────
from driver import (
    mp_face_mesh,
    face_mesh,
    EAR_THRESHOLD,
    MAX_DROWSY_FRAMES,
    ALARM_THRESHOLD_PERCENT,
    LEFT_EYE,
    RIGHT_EYE,
    euclidean_distance,
    calculate_ear,
    trigger_alarm,
)

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="NeuroGuard · Driver Safety AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Inject Global CSS — Futuristic Dark Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;800;900&family=Rajdhani:wght@300;400;600;700&family=Share+Tech+Mono&display=swap');

/* ── Reset & Base ───────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #020510 !important;
    font-family: 'Rajdhani', sans-serif;
    color: #c8d6f0;
}

[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed; inset: 0; z-index: 0;
    background:
        radial-gradient(ellipse 80% 60% at 20% -10%, rgba(0,200,255,0.06) 0%, transparent 60%),
        radial-gradient(ellipse 60% 50% at 80% 110%, rgba(0,80,255,0.07) 0%, transparent 60%),
        repeating-linear-gradient(0deg, transparent, transparent 39px, rgba(0,200,255,0.025) 40px),
        repeating-linear-gradient(90deg, transparent, transparent 39px, rgba(0,200,255,0.025) 40px);
    pointer-events: none;
}

/* ── Sidebar ───────────────────────────── */
[data-testid="stSidebar"] {
    background: rgba(5, 10, 25, 0.92) !important;
    border-right: 1px solid rgba(0, 200, 255, 0.15) !important;
    backdrop-filter: blur(20px);
}
[data-testid="stSidebar"] * { color: #8ab4d4 !important; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #00c8ff !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.8rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase;
}
[data-testid="stSidebar"] .stSlider label { font-size: 0.8rem !important; }

/* ── Main padding ───────────────────────────── */
[data-testid="stMainBlockContainer"] { padding: 1.5rem 2rem !important; position: relative; z-index: 1; }

/* ── Header ───────────────────────────── */
.ng-header {
    display: flex; align-items: center; gap: 1.2rem;
    padding: 1rem 1.5rem 1.2rem;
    border-bottom: 1px solid rgba(0,200,255,0.18);
    margin-bottom: 1.5rem;
}
.ng-logo { font-size: 2.6rem; filter: drop-shadow(0 0 12px #00c8ff); }
.ng-title-block {}
.ng-title {
    font-family: 'Orbitron', monospace;
    font-size: 1.8rem; font-weight: 900;
    letter-spacing: 0.1em; text-transform: uppercase;
    background: linear-gradient(90deg, #00c8ff 0%, #0066ff 50%, #00c8ff 100%);
    background-size: 200%;
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    animation: shimmer 3s linear infinite;
}
.ng-sub {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.72rem; letter-spacing: 0.25em;
    color: rgba(0,200,255,0.55); text-transform: uppercase;
    margin-top: 2px;
}
.ng-badge {
    margin-left: auto;
    background: rgba(0,200,255,0.08);
    border: 1px solid rgba(0,200,255,0.3);
    border-radius: 4px; padding: 4px 10px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem; color: #00c8ff;
    letter-spacing: 0.15em; text-transform: uppercase;
}

@keyframes shimmer { 0% { background-position: 0% } 100% { background-position: 200% } }

/* ── Glass Card ───────────────────────────── */
.glass-card {
    background: rgba(8, 16, 40, 0.7);
    border: 1px solid rgba(0, 200, 255, 0.18);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    backdrop-filter: blur(16px);
    position: relative; overflow: hidden;
    box-shadow: 0 4px 32px rgba(0,0,0,0.4), inset 0 1px 0 rgba(0,200,255,0.1);
    margin-bottom: 1rem;
}
.glass-card::before {
    content: ''; position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0,200,255,0.4), transparent);
}

/* ── Section Labels ───────────────────────────── */
.section-label {
    font-family: 'Orbitron', monospace;
    font-size: 0.6rem; letter-spacing: 0.3em;
    text-transform: uppercase; color: rgba(0,200,255,0.5);
    margin-bottom: 0.6rem; display: flex; align-items: center; gap: 6px;
}
.section-label::after {
    content: ''; flex: 1; height: 1px;
    background: linear-gradient(90deg, rgba(0,200,255,0.3), transparent);
}

/* ── Video Feed Box ───────────────────────────── */
.video-wrapper {
    position: relative; border-radius: 10px; overflow: hidden;
    border: 1px solid rgba(0,200,255,0.25);
    box-shadow: 0 0 30px rgba(0,200,255,0.08), 0 0 0 1px rgba(0,200,255,0.05);
}
.video-wrapper img { display: block; width: 100%; border-radius: 9px; }

.cam-overlay-safe    { border-color: rgba(0,255,120,0.5) !important; box-shadow: 0 0 30px rgba(0,255,120,0.12) !important; }
.cam-overlay-warning { border-color: rgba(255,165,0,0.6) !important; box-shadow: 0 0 30px rgba(255,165,0,0.18), 0 0 60px rgba(255,165,0,0.08) !important; animation: pulse-warning 1.2s ease-in-out infinite !important; }
.cam-overlay-danger  { border-color: rgba(255,40,40,0.8) !important;  box-shadow: 0 0 40px rgba(255,30,30,0.35), 0 0 80px rgba(255,0,0,0.15)  !important; animation: pulse-danger 0.5s ease-in-out infinite !important; }

@keyframes pulse-warning {
    0%, 100% { box-shadow: 0 0 30px rgba(255,165,0,0.18); }
    50%       { box-shadow: 0 0 50px rgba(255,165,0,0.35); }
}
@keyframes pulse-danger {
    0%, 100% { box-shadow: 0 0 40px rgba(255,30,30,0.35); opacity: 1; }
    50%       { box-shadow: 0 0 80px rgba(255,0,0,0.6);   opacity: 0.92; }
}

/* ── Danger Overlay ───────────────────────────── */
.danger-overlay {
    position: fixed; inset: 0; z-index: 9999; pointer-events: none;
    background: rgba(255,0,0,0.12);
    animation: flash-red 0.5s ease-in-out infinite;
    border: 3px solid rgba(255,0,0,0.6);
}
@keyframes flash-red {
    0%, 100% { opacity: 0; }
    50%       { opacity: 1; }
}

/* ── Status Pill ───────────────────────────── */
.status-pill {
    display: inline-flex; align-items: center; gap: 10px;
    padding: 10px 20px; border-radius: 50px;
    font-family: 'Orbitron', monospace;
    font-size: 0.85rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; width: 100%; justify-content: center;
    margin-bottom: 0.8rem;
}
.status-safe    { background: rgba(0,255,120,0.08); border: 1px solid rgba(0,255,120,0.4); color: #00ff78; box-shadow: 0 0 20px rgba(0,255,120,0.12); }
.status-warning { background: rgba(255,165,0,0.08); border: 1px solid rgba(255,165,0,0.5); color: #ffa500; box-shadow: 0 0 20px rgba(255,165,0,0.18); animation: pulse-text 1s ease-in-out infinite; }
.status-danger  { background: rgba(255,30,30,0.12); border: 1px solid rgba(255,50,50,0.7); color: #ff3030; box-shadow: 0 0 25px rgba(255,0,0,0.3); animation: pulse-text 0.5s ease-in-out infinite; }

.status-dot {
    width: 10px; height: 10px; border-radius: 50%;
}
.dot-safe    { background: #00ff78; box-shadow: 0 0 8px #00ff78; }
.dot-warning { background: #ffa500; box-shadow: 0 0 8px #ffa500; animation: blink 1s infinite; }
.dot-danger  { background: #ff3030; box-shadow: 0 0 12px #ff3030; animation: blink 0.4s infinite; }

@keyframes blink   { 0%, 100% { opacity: 1; } 50% { opacity: 0.2; } }
@keyframes pulse-text { 0%, 100% { opacity: 1; } 50% { opacity: 0.7; } }

/* ── Metric Tiles ───────────────────────────── */
.metric-row { display: grid; grid-template-columns: 1fr 1fr; gap: 0.7rem; margin-bottom: 0.8rem; }
.metric-tile {
    background: rgba(0,200,255,0.04);
    border: 1px solid rgba(0,200,255,0.12);
    border-radius: 8px; padding: 0.8rem;
    text-align: center;
}
.metric-tile-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.6rem; letter-spacing: 0.2em;
    color: rgba(0,200,255,0.45); text-transform: uppercase; margin-bottom: 4px;
}
.metric-tile-value {
    font-family: 'Orbitron', monospace;
    font-size: 1.4rem; font-weight: 800;
    line-height: 1;
}
.val-blue   { color: #00c8ff; text-shadow: 0 0 10px rgba(0,200,255,0.5); }
.val-green  { color: #00ff78; text-shadow: 0 0 10px rgba(0,255,120,0.4); }
.val-orange { color: #ffa500; text-shadow: 0 0 10px rgba(255,165,0,0.4); }
.val-red    { color: #ff3030; text-shadow: 0 0 10px rgba(255,0,0,0.5); }

/* ── Drowsiness Bar ───────────────────────────── */
.bar-wrapper {
    background: rgba(0,200,255,0.05);
    border: 1px solid rgba(0,200,255,0.12);
    border-radius: 6px; height: 16px; overflow: hidden; position: relative;
    margin-bottom: 0.35rem;
}
.bar-fill {
    height: 100%; border-radius: 5px;
    transition: width 0.3s ease, background 0.3s ease;
    position: relative;
}
.bar-fill::after {
    content: ''; position: absolute; right: 0; top: 0; bottom: 0;
    width: 20px;
    background: rgba(255,255,255,0.3);
    filter: blur(6px);
}
.bar-safe    { background: linear-gradient(90deg, #005530, #00ff78); }
.bar-warning { background: linear-gradient(90deg, #7a4000, #ffa500); }
.bar-danger  { background: linear-gradient(90deg, #7a0000, #ff3030); animation: flicker 0.4s ease-in-out infinite; }
@keyframes flicker { 0%, 100% { filter: brightness(1); } 50% { filter: brightness(1.4); } }

.bar-label {
    display: flex; justify-content: space-between; align-items: center;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem; color: rgba(0,200,255,0.5);
    margin-bottom: 4px;
}

/* ── Audio button ───────────────────────────── */
.stButton button {
    background: rgba(0,200,255,0.08) !important;
    border: 1px solid rgba(0,200,255,0.3) !important;
    color: #00c8ff !important;
    font-family: 'Orbitron', monospace !important;
    font-size: 0.65rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase;
    border-radius: 6px !important;
    transition: all 0.2s ease !important;
}
.stButton button:hover {
    background: rgba(0,200,255,0.15) !important;
    box-shadow: 0 0 15px rgba(0,200,255,0.2) !important;
}

/* ── Chart area ───────────────────────────── */
[data-testid="stPlotlyChart"] {
    border-radius: 8px; overflow: hidden;
}

/* ── Streamlit chrome hiding ───────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Sidebar — Controls
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙ System Config")
    st.markdown("---")

    st.markdown("**Detection Sensitivity**")
    ui_ear_threshold = st.slider(
        "EAR Threshold", 0.10, 0.35,
        value=EAR_THRESHOLD, step=0.01,
        help="Eye Aspect Ratio below this = eyes closed",
    )
    ui_max_frames = st.slider(
        "Max Drowsy Frames", 20, 120,
        value=MAX_DROWSY_FRAMES, step=5,
        help="Frames until 100% drowsiness",
    )
    ui_alarm_pct = st.slider(
        "Alarm Threshold %", 50, 100,
        value=ALARM_THRESHOLD_PERCENT, step=5,
    )

    st.markdown("---")
    st.markdown("**Display Options**")
    show_landmarks = st.toggle("Eye Landmarks", value=True)
    show_ear_values = st.toggle("Show EAR Values", value=True)
    audio_alert = st.toggle("Browser Audio Alert", value=True)

    st.markdown("---")
    st.markdown("**Session Stats**")
    stats_placeholder = st.empty()

    st.markdown("---")
    if st.button("⟳  Reset Session"):
        for key in ["drowsy_frames", "ear_history", "fps_times", "session_alerts"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()


# ─────────────────────────────────────────────
# Session State Init
# ─────────────────────────────────────────────
if "drowsy_frames" not in st.session_state:
    st.session_state.drowsy_frames = 0
if "ear_history" not in st.session_state:
    st.session_state.ear_history = deque(maxlen=120)
if "fps_times" not in st.session_state:
    st.session_state.fps_times = deque(maxlen=30)
if "session_alerts" not in st.session_state:
    st.session_state.session_alerts = 0
if "last_beep_time" not in st.session_state:
    st.session_state.last_beep_time = 0.0


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="ng-header">
  <div class="ng-logo">🧠</div>
  <div class="ng-title-block">
    <div class="ng-title">NeuroGuard</div>
    <div class="ng-sub">Driver Safety Intelligence Platform · v2.5</div>
  </div>
  <div class="ng-badge">LIVE MONITORING</div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Layout — Two columns
# ─────────────────────────────────────────────
col_feed, col_metrics = st.columns([1.4, 1], gap="medium")

with col_feed:
    st.markdown('<div class="section-label">📷 Live Feed</div>', unsafe_allow_html=True)
    video_placeholder = st.empty()

with col_metrics:
    status_placeholder = st.empty()
    metrics_placeholder = st.empty()
    bar_placeholder = st.empty()
    ear_placeholder = st.empty()

# Full-width chart below
st.markdown('<div class="section-label">📈 EAR Trend · Drowsiness Index</div>', unsafe_allow_html=True)
chart_placeholder = st.empty()

# Danger overlay placeholder
overlay_placeholder = st.empty()

# Audio injection placeholder
audio_placeholder = st.empty()


# ─────────────────────────────────────────────
# Danger Audio (browser beep via JS)
# ─────────────────────────────────────────────
def inject_audio_beep():
    audio_placeholder.markdown("""
    <script>
    (function(){
        var ctx = new (window.AudioContext || window.webkitAudioContext)();
        var o = ctx.createOscillator();
        var g = ctx.createGain();
        o.connect(g); g.connect(ctx.destination);
        o.frequency.value = 880; o.type = 'sine';
        g.gain.setValueAtTime(0.6, ctx.currentTime);
        g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.5);
        o.start(ctx.currentTime); o.stop(ctx.currentTime + 0.5);
    })();
    </script>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Helper: Frame → Base64 PNG for st.markdown
# ─────────────────────────────────────────────
def frame_to_base64(frame_bgr: np.ndarray) -> str:
    _, buffer = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer).decode()


# ─────────────────────────────────────────────
# Helper: Build EAR Chart (Plotly)
# ─────────────────────────────────────────────
def render_ear_chart(ear_history):
    import plotly.graph_objects as go

    data = list(ear_history)
    x = list(range(len(data)))

    fig = go.Figure()
    # Threshold band
    fig.add_hrect(
        y0=0, y1=ui_ear_threshold,
        fillcolor="rgba(255,30,30,0.07)",
        line_width=0,
    )
    # EAR line
    fig.add_trace(go.Scatter(
        x=x, y=data,
        mode='lines',
        name='EAR',
        line=dict(color='#00c8ff', width=1.8, shape='spline'),
        fill='tozeroy',
        fillcolor='rgba(0,200,255,0.05)',
    ))
    # Threshold line
    fig.add_hline(
        y=ui_ear_threshold,
        line=dict(color='rgba(255,80,80,0.6)', width=1, dash='dot'),
        annotation_text="Drowsy Threshold",
        annotation_font_color="rgba(255,80,80,0.6)",
        annotation_font_size=9,
    )

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=30, r=10, t=10, b=20),
        height=160,
        showlegend=False,
        xaxis=dict(
            showgrid=False, zeroline=False, showticklabels=False,
            color='rgba(0,200,255,0.3)',
        ),
        yaxis=dict(
            showgrid=True, zeroline=False,
            gridcolor='rgba(0,200,255,0.07)',
            tickfont=dict(family='Share Tech Mono', size=9, color='rgba(0,200,255,0.4)'),
            range=[0, 0.5],
        ),
        font=dict(family='Rajdhani'),
    )
    return fig


# ─────────────────────────────────────────────
# Main Detection Loop
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    st.error("⚠ Could not open webcam. Please check permissions and refresh.")
    st.stop()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            st.warning("⚠ Frame capture failed.")
            break

        t_start = time.time()

        # ── Mirror + convert ─────────────────
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        left_ear = right_ear = avg_ear = 0.0
        face_detected = False

        # ── Core Logic (from driver.py) ──────
        if results.multi_face_landmarks:
            face_detected = True
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark

                left_ear  = calculate_ear(landmarks, LEFT_EYE)
                right_ear = calculate_ear(landmarks, RIGHT_EYE)
                avg_ear   = (left_ear + right_ear) / 2.0

                if avg_ear < ui_ear_threshold:
                    st.session_state.drowsy_frames += 1
                else:
                    st.session_state.drowsy_frames = max(0, st.session_state.drowsy_frames - 2)

                drowsiness_percentage = min(100, int(
                    (st.session_state.drowsy_frames / ui_max_frames) * 100
                ))

                if drowsiness_percentage >= ui_alarm_pct:
                    status_text  = "DANGER: WAKE UP!"
                    status_class = "danger"
                    color_bgr    = (0, 0, 255)
                    trigger_alarm()
                    if audio_alert:
                        now = time.time()
                        if now - st.session_state.last_beep_time > 1.0:
                            inject_audio_beep()
                            st.session_state.last_beep_time = now
                    st.session_state.session_alerts += 1
                elif drowsiness_percentage > 40:
                    status_text  = "WARNING: Getting Drowsy"
                    status_class = "warning"
                    color_bgr    = (0, 165, 255)
                else:
                    status_text  = "SAFE: Alert"
                    status_class = "safe"
                    color_bgr    = (0, 255, 0)

                # Overlay minimal HUD on frame
                cv2.rectangle(frame, (10, 10), (320, 55), (0, 0, 0), -1)
                cv2.putText(frame, f"DROWSINESS: {drowsiness_percentage}%",
                            (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_bgr, 2)

                if show_ear_values:
                    cv2.rectangle(frame, (10, 60), (230, 95), (0, 0, 0), -1)
                    cv2.putText(frame, f"L:{left_ear:.3f}  R:{right_ear:.3f}",
                                (16, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (0, 200, 255), 1)

                if show_landmarks:
                    for i in LEFT_EYE + RIGHT_EYE:
                        px = int(landmarks[i].x * frame.shape[1])
                        py = int(landmarks[i].y * frame.shape[0])
                        cv2.circle(frame, (px, py), 3, (0, 220, 255), -1)
                        cv2.circle(frame, (px, py), 5, (0, 100, 180), 1)

        else:
            st.session_state.drowsy_frames = max(0, st.session_state.drowsy_frames - 1)
            drowsiness_percentage = min(100, int(
                (st.session_state.drowsy_frames / ui_max_frames) * 100
            ))
            status_text  = "NO FACE DETECTED"
            status_class = "warning"

            cv2.rectangle(frame, (10, 10), (280, 50), (0, 0, 0), -1)
            cv2.putText(frame, "NO FACE DETECTED",
                        (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        # ── FPS calc ─────────────────────────
        st.session_state.fps_times.append(t_start)
        fps = 0
        if len(st.session_state.fps_times) > 1:
            elapsed = st.session_state.fps_times[-1] - st.session_state.fps_times[0]
            if elapsed > 0:
                fps = (len(st.session_state.fps_times) - 1) / elapsed

        # FPS on frame
        cv2.putText(frame, f"FPS {fps:.0f}",
                    (frame.shape[1] - 90, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)

        # ── EAR history ──────────────────────
        st.session_state.ear_history.append(avg_ear if face_detected else 0.0)

        # ── Render Video ─────────────────────
        b64 = frame_to_base64(frame)
        cam_cls = f"cam-overlay-{status_class}"
        video_placeholder.markdown(f"""
        <div class="glass-card" style="padding:0.5rem;">
          <div class="video-wrapper {cam_cls}">
            <img src="data:image/jpeg;base64,{b64}" />
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Danger overlay ───────────────────
        if status_class == "danger":
            overlay_placeholder.markdown(
                '<div class="danger-overlay"></div>', unsafe_allow_html=True
            )
        else:
            overlay_placeholder.empty()

        # ── Status pill ──────────────────────
        dot_icon = {"safe": "●", "warning": "▲", "danger": "⬛"}
        status_placeholder.markdown(f"""
        <div class="glass-card" style="padding:0.9rem 1rem; margin-bottom:0.8rem;">
          <div class="section-label">System Status</div>
          <div class="status-pill status-{status_class}">
            <span class="status-dot dot-{status_class}"></span>
            {status_text}
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Metric tiles ─────────────────────
        ear_color = "val-red" if avg_ear < ui_ear_threshold else "val-green"
        fps_color = "val-blue" if fps >= 20 else "val-orange"
        pct_color = "val-red" if drowsiness_percentage >= ui_alarm_pct else (
                    "val-orange" if drowsiness_percentage > 40 else "val-green")

        metrics_placeholder.markdown(f"""
        <div class="glass-card">
          <div class="section-label">Live Metrics</div>
          <div class="metric-row">
            <div class="metric-tile">
              <div class="metric-tile-label">Avg EAR</div>
              <div class="metric-tile-value {ear_color}">{avg_ear:.3f}</div>
            </div>
            <div class="metric-tile">
              <div class="metric-tile-label">Camera FPS</div>
              <div class="metric-tile-value {fps_color}">{fps:.0f}</div>
            </div>
            <div class="metric-tile">
              <div class="metric-tile-label">Drowsy %</div>
              <div class="metric-tile-value {pct_color}">{drowsiness_percentage}%</div>
            </div>
            <div class="metric-tile">
              <div class="metric-tile-label">Alerts</div>
              <div class="metric-tile-value val-red">{st.session_state.session_alerts}</div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Drowsiness bar ───────────────────
        bar_cls   = "bar-safe" if drowsiness_percentage <= 40 else (
                    "bar-warning" if drowsiness_percentage < ui_alarm_pct else "bar-danger")
        bar_label = "SAFE" if drowsiness_percentage <= 40 else (
                    "WARNING" if drowsiness_percentage < ui_alarm_pct else "⚠ DANGER")

        bar_placeholder.markdown(f"""
        <div class="glass-card">
          <div class="section-label">Drowsiness Meter</div>
          <div class="bar-label">
            <span>{bar_label}</span>
            <span>{drowsiness_percentage}%</span>
          </div>
          <div class="bar-wrapper">
            <div class="bar-fill {bar_cls}" style="width:{drowsiness_percentage}%;"></div>
          </div>
          <div style="display:flex; justify-content:space-between; margin-top:4px;">
            <span style="font-family:'Share Tech Mono';font-size:0.58rem;color:rgba(0,200,255,0.3);">ALERT: {ui_alarm_pct}%</span>
            <span style="font-family:'Share Tech Mono';font-size:0.58rem;color:rgba(0,200,255,0.3);">THRESHOLD: EAR &lt; {ui_ear_threshold:.2f}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── EAR detail ───────────────────────
        if face_detected:
            left_bar  = min(100, int((left_ear  / 0.4) * 100))
            right_bar = min(100, int((right_ear / 0.4) * 100))
            ear_placeholder.markdown(f"""
            <div class="glass-card">
              <div class="section-label">Eye Detail</div>
              <div style="display:grid; gap:6px;">
                <div>
                  <div class="bar-label"><span>LEFT EYE</span><span>{left_ear:.3f}</span></div>
                  <div class="bar-wrapper" style="height:10px;">
                    <div class="bar-fill {'bar-safe' if left_ear >= ui_ear_threshold else 'bar-danger'}"
                         style="width:{left_bar}%;"></div>
                  </div>
                </div>
                <div>
                  <div class="bar-label"><span>RIGHT EYE</span><span>{right_ear:.3f}</span></div>
                  <div class="bar-wrapper" style="height:10px;">
                    <div class="bar-fill {'bar-safe' if right_ear >= ui_ear_threshold else 'bar-danger'}"
                         style="width:{right_bar}%;"></div>
                  </div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            ear_placeholder.empty()

        # ── EAR Chart ────────────────────────
        if len(st.session_state.ear_history) > 3:
            fig = render_ear_chart(st.session_state.ear_history)
            chart_placeholder.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

        # ── Sidebar stats ────────────────────
        stats_placeholder.markdown(f"""
        <div style="font-family:'Share Tech Mono';font-size:0.68rem;color:#4a8090;line-height:1.9;">
        FACE LOCK &nbsp;&nbsp;&nbsp; {'✅ YES' if face_detected else '❌ NO'}<br>
        EAR LEFT &nbsp;&nbsp;&nbsp;&nbsp; {left_ear:.4f}<br>
        EAR RIGHT &nbsp;&nbsp;&nbsp; {right_ear:.4f}<br>
        DROWSY FRM &nbsp;&nbsp; {st.session_state.drowsy_frames}<br>
        SESSION ALT &nbsp; {st.session_state.session_alerts}
        </div>
        """, unsafe_allow_html=True)

        time.sleep(0.01)   # ~100 fps cap, Streamlit renders slower anyway

finally:
    cap.release()