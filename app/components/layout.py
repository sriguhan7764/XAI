"""
Enterprise Layout System — CreditXAI
CSS injection, SVG icon library, page header components.
All SVGs are inline, no external dependencies.
"""

import streamlit as st

# ── DESIGN TOKENS ──────────────────────────────────────────────────────────────
PALETTE = {
    'bg_primary':    '#08090d',
    'bg_secondary':  '#111318',
    'bg_tertiary':   '#1a1d26',
    'border':        '#232736',
    'border_accent': '#2e4a7a',
    'text_primary':  '#e8eaf0',
    'text_secondary':'#8a90a8',
    'text_tertiary': '#555d78',
    'accent':        '#4d9de0',
    'accent_dim':    '#1e3a5c',
    'success':       '#2ecc71',
    'success_dim':   '#0d3a20',
    'danger':        '#e74c3c',
    'danger_dim':    '#3a0d0d',
    'warning':       '#f39c12',
    'warning_dim':   '#3a2a0d',
}

# ── SVG ICONS ──────────────────────────────────────────────────────────────────
ICONS = {
    'chart_bar': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="1" y="9" width="3" height="6" fill="currentColor" rx="0.5"/>
        <rect x="6" y="5" width="3" height="10" fill="currentColor" rx="0.5"/>
        <rect x="11" y="1" width="3" height="14" fill="currentColor" rx="0.5"/>
    </svg>''',

    'target': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="8" cy="8" r="7" stroke="currentColor" stroke-width="1.5"/>
        <circle cx="8" cy="8" r="4" stroke="currentColor" stroke-width="1.5"/>
        <circle cx="8" cy="8" r="1.5" fill="currentColor"/>
        <line x1="8" y1="1" x2="8" y2="3.5" stroke="currentColor" stroke-width="1.5"/>
        <line x1="8" y1="12.5" x2="8" y2="15" stroke="currentColor" stroke-width="1.5"/>
        <line x1="1" y1="8" x2="3.5" y2="8" stroke="currentColor" stroke-width="1.5"/>
        <line x1="12.5" y1="8" x2="15" y2="8" stroke="currentColor" stroke-width="1.5"/>
    </svg>''',

    'shield': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M8 1L2 3.5V8C2 11.3 4.7 14.3 8 15C11.3 14.3 14 11.3 14 8V3.5L8 1Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
        <path d="M5.5 8L7 9.5L10.5 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>''',

    'tree': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="6.5" y="1" width="3" height="3" rx="0.5" stroke="currentColor" stroke-width="1.5"/>
        <rect x="1" y="10" width="3" height="3" rx="0.5" stroke="currentColor" stroke-width="1.5"/>
        <rect x="11.5" y="10" width="3" height="3" rx="0.5" stroke="currentColor" stroke-width="1.5"/>
        <line x1="8" y1="4" x2="8" y2="7" stroke="currentColor" stroke-width="1.5"/>
        <line x1="2.5" y1="7" x2="13" y2="7" stroke="currentColor" stroke-width="1.5"/>
        <line x1="2.5" y1="7" x2="2.5" y2="10" stroke="currentColor" stroke-width="1.5"/>
        <line x1="13" y1="7" x2="13" y2="10" stroke="currentColor" stroke-width="1.5"/>
    </svg>''',

    'magnify': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="6.5" cy="6.5" r="5" stroke="currentColor" stroke-width="1.5"/>
        <line x1="10.5" y1="10.5" x2="15" y2="15" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    </svg>''',

    'branch': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="4" cy="4" r="2" stroke="currentColor" stroke-width="1.5"/>
        <circle cx="4" cy="13" r="2" stroke="currentColor" stroke-width="1.5"/>
        <circle cx="12" cy="4" r="2" stroke="currentColor" stroke-width="1.5"/>
        <line x1="4" y1="6" x2="4" y2="11" stroke="currentColor" stroke-width="1.5"/>
        <path d="M4 6.5C4 9 12 9 12 6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    </svg>''',

    'layers': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M8 1L15 5L8 9L1 5L8 1Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
        <path d="M1 9L8 13L15 9" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M1 12L8 16L15 12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    </svg>''',

    'compare': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <line x1="8" y1="1" x2="8" y2="15" stroke="currentColor" stroke-width="1.5"/>
        <rect x="1" y="3" width="5.5" height="10" rx="0.5" stroke="currentColor" stroke-width="1.5"/>
        <rect x="9.5" y="3" width="5.5" height="10" rx="0.5" stroke="currentColor" stroke-width="1.5"/>
    </svg>''',

    'interaction': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="3" cy="3" r="2" stroke="currentColor" stroke-width="1.5"/>
        <circle cx="13" cy="3" r="2" stroke="currentColor" stroke-width="1.5"/>
        <circle cx="3" cy="13" r="2" stroke="currentColor" stroke-width="1.5"/>
        <circle cx="13" cy="13" r="2" stroke="currentColor" stroke-width="1.5"/>
        <line x1="5" y1="3" x2="11" y2="3" stroke="currentColor" stroke-width="1" stroke-dasharray="2,2"/>
        <line x1="3" y1="5" x2="3" y2="11" stroke="currentColor" stroke-width="1" stroke-dasharray="2,2"/>
        <line x1="5" y1="13" x2="11" y2="13" stroke="currentColor" stroke-width="1" stroke-dasharray="2,2"/>
        <line x1="13" y1="5" x2="13" y2="11" stroke="currentColor" stroke-width="1" stroke-dasharray="2,2"/>
        <line x1="5" y1="5" x2="11" y2="11" stroke="currentColor" stroke-width="1" stroke-dasharray="2,2"/>
    </svg>''',

    'warning': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M8 1.5L14.5 13H1.5L8 1.5Z" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
        <line x1="8" y1="6" x2="8" y2="9.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <circle cx="8" cy="11.5" r="0.75" fill="currentColor"/>
    </svg>''',

    'check': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="8" cy="8" r="7" stroke="currentColor" stroke-width="1.5"/>
        <path d="M4.5 8L7 10.5L11.5 5.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>''',

    'cross': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="8" cy="8" r="7" stroke="currentColor" stroke-width="1.5"/>
        <line x1="5.5" y1="5.5" x2="10.5" y2="10.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <line x1="10.5" y1="5.5" x2="5.5" y2="10.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
    </svg>''',

    'drift': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M1 10C3 10 3 6 5 6C7 6 7 10 9 10C11 10 11 6 13 6C15 6 15 10 15 10" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <line x1="1" y1="13" x2="15" y2="13" stroke="currentColor" stroke-width="1" stroke-dasharray="2,2"/>
    </svg>''',

    'report': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <rect x="2" y="1" width="10" height="14" rx="1" stroke="currentColor" stroke-width="1.5"/>
        <line x1="5" y1="5" x2="10" y2="5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <line x1="5" y1="8" x2="10" y2="8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <line x1="5" y1="11" x2="8" y2="11" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <path d="M10 1V4H14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M10 1L14 5V15H2" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
    </svg>''',

    'gauge': '''<svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M2 12C2 8.7 4.7 6 8 6C11.3 6 14 8.7 14 12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <line x1="8" y1="12" x2="10.5" y2="8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
        <circle cx="8" cy="12" r="1.5" fill="currentColor"/>
    </svg>''',
}


def icon(name, color='currentColor', size=16):
    """Return inline SVG icon with color applied."""
    svg = ICONS.get(name, ICONS['warning'])
    svg = svg.replace('fill="currentColor"', f'fill="{color}"')
    svg = svg.replace('stroke="currentColor"', f'stroke="{color}"')
    svg = svg.replace('width="16"', f'width="{size}"')
    svg = svg.replace('height="16"', f'height="{size}"')
    return svg


ENTERPRISE_CSS = '''
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,300;0,400;0,500;1,400&family=Syne:wght@300;400;500;600;700&family=JetBrains+Mono:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400&display=swap');

:root {
    --bg-primary:    #08090d;
    --bg-secondary:  #111318;
    --bg-tertiary:   #1a1d26;
    --border:        #232736;
    --border-accent: #2e4a7a;
    --text-primary:  #e8eaf0;
    --text-secondary:#8a90a8;
    --text-tertiary: #555d78;
    --accent:        #4d9de0;
    --accent-dim:    #1e3a5c;
    --success:       #2ecc71;
    --success-dim:   #0d3a20;
    --danger:        #e74c3c;
    --danger-dim:    #3a0d0d;
    --warning:       #f39c12;
    --warning-dim:   #3a2a0d;
    --radius:        6px;
    --transition:    all 0.16s ease;
}

* { box-sizing: border-box; }

/* ── GLOBAL RESETS ── */
body, .stApp { background-color: var(--bg-primary) !important; }
h1, h2, h3, h4, h5, h6 { font-family: "DM Mono", monospace !important; color: var(--text-primary) !important; font-weight: 500; }
p, span, div, label { font-family: "Syne", sans-serif !important; color: var(--text-secondary) !important; }
code, pre { font-family: "JetBrains Mono", monospace !important; }

/* Hide Streamlit branding and sidebar */
#MainMenu, footer { visibility: hidden; }
.stDeployButton { display: none; }
header { background: var(--bg-primary) !important; border-bottom: 1px solid var(--border) !important; }
section[data-testid="stSidebar"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }
.main .block-container { max-width: 1500px !important; padding: 0 2rem 2rem !important; margin-left: 0 !important; }
.sidebar-logo {
    padding: 20px 20px 16px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 8px;
}
.sidebar-logo .logo-text {
    font-family: "DM Mono", monospace !important;
    font-size: 1.1rem;
    font-weight: 500;
    color: var(--accent) !important;
    letter-spacing: 0.04em;
}
.sidebar-logo .logo-sub {
    font-family: "JetBrains Mono", monospace !important;
    font-size: 0.68rem;
    color: var(--text-tertiary) !important;
    margin-top: 3px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

/* ── MAIN CONTENT ── */
.main .block-container { max-width: 1380px !important; padding: 0 2rem 2rem !important; }

/* ── PAGE HEADER ── */
.page-header {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 24px 0 20px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 24px;
}
.page-header-icon {
    width: 40px; height: 40px;
    background: var(--accent-dim);
    border: 1px solid var(--border-accent);
    border-radius: var(--radius);
    display: flex; align-items: center; justify-content: center;
    color: var(--accent);
    flex-shrink: 0;
}
.page-header-title {
    font-family: "DM Mono", monospace !important;
    font-size: 1.4rem;
    font-weight: 500;
    color: var(--text-primary) !important;
    line-height: 1.2;
}
.page-header-desc {
    font-family: "Syne", sans-serif !important;
    font-size: 0.82rem;
    color: var(--text-tertiary) !important;
    margin-top: 4px;
    line-height: 1.5;
}

/* ── CARDS ── */
.card {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px 22px;
    transition: var(--transition);
}
.card:hover { border-color: var(--border-accent); }
.card-title {
    font-family: "DM Mono", monospace !important;
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--text-tertiary) !important;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 7px;
}
.card-accent { border-left: 3px solid var(--accent); }
.card-success { border-left: 3px solid var(--success); }
.card-danger { border-left: 3px solid var(--danger); }
.card-warning { border-left: 3px solid var(--warning); }

/* ── METRIC CARDS ── */
.metric-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--accent);
}
.metric-card.success::before { background: var(--success); }
.metric-card.danger::before { background: var(--danger); }
.metric-card.warning::before { background: var(--warning); }
.metric-value {
    font-family: "JetBrains Mono", monospace !important;
    font-size: 2rem;
    font-weight: 600;
    color: var(--text-primary) !important;
    line-height: 1;
    margin: 6px 0 4px;
}
.metric-label {
    font-family: "Syne", sans-serif !important;
    font-size: 0.75rem;
    color: var(--text-tertiary) !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}
.metric-delta {
    font-family: "JetBrains Mono", monospace !important;
    font-size: 0.75rem;
    margin-top: 6px;
}
.metric-delta.pos { color: var(--success) !important; }
.metric-delta.neg { color: var(--danger) !important; }

/* ── BADGES ── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 10px;
    border-radius: 4px;
    font-family: "JetBrains Mono", monospace !important;
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.badge-fair { background: var(--success-dim); color: var(--success) !important; border: 1px solid rgba(46,204,113,0.3); }
.badge-biased { background: var(--danger-dim); color: var(--danger) !important; border: 1px solid rgba(231,76,60,0.3); }
.badge-warning-b { background: var(--warning-dim); color: var(--warning) !important; border: 1px solid rgba(243,156,18,0.3); }
.badge-accent { background: var(--accent-dim); color: var(--accent) !important; border: 1px solid rgba(77,157,224,0.3); }

/* ── STATUS INDICATOR ── */
.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 6px;
}
.status-dot.ok { background: var(--success); box-shadow: 0 0 6px var(--success); }
.status-dot.warn { background: var(--warning); box-shadow: 0 0 6px var(--warning); }
.status-dot.err { background: var(--danger); box-shadow: 0 0 6px var(--danger); }

/* ── TABLES ── */
.data-table {
    width: 100%;
    border-collapse: collapse;
    font-family: "JetBrains Mono", monospace !important;
    font-size: 0.80rem;
}
.data-table th {
    background: var(--bg-tertiary);
    color: var(--text-tertiary) !important;
    padding: 10px 14px;
    text-align: left;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    border-bottom: 1px solid var(--border);
    font-family: "DM Mono", monospace !important;
}
.data-table td {
    padding: 9px 14px;
    border-bottom: 1px solid var(--border);
    color: var(--text-secondary) !important;
}
.data-table tr:hover td { background: var(--bg-tertiary); }
.data-table tr:nth-child(even) td { background: rgba(26,29,38,0.5); }
.data-table td.num { text-align: right; font-variant-numeric: tabular-nums; }
.data-table td.good { color: var(--success) !important; }
.data-table td.bad { color: var(--danger) !important; }
.data-table td.warn { color: var(--warning) !important; }

/* ── INFO PANELS ── */
.info-panel {
    background: var(--accent-dim);
    border: 1px solid rgba(77,157,224,0.2);
    border-left: 3px solid var(--accent);
    border-radius: var(--radius);
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 0.82rem;
    color: var(--text-secondary) !important;
    line-height: 1.6;
}
.warning-panel {
    background: var(--warning-dim);
    border: 1px solid rgba(243,156,18,0.2);
    border-left: 3px solid var(--warning);
    border-radius: var(--radius);
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 0.82rem;
    color: var(--text-secondary) !important;
}

/* ── DIVIDER ── */
.section-divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 24px 0;
}

/* ── APPROVAL CARD ── */
.approval-card {
    text-align: center;
    padding: 28px 20px;
    border-radius: var(--radius);
    border: 1px solid;
}
.approval-card.approved {
    background: var(--success-dim);
    border-color: rgba(46,204,113,0.4);
}
.approval-card.rejected {
    background: var(--danger-dim);
    border-color: rgba(231,76,60,0.4);
}
.approval-label {
    font-family: "DM Mono", monospace !important;
    font-size: 1.3rem;
    font-weight: 500;
    letter-spacing: 0.05em;
}
.approval-card.approved .approval-label { color: var(--success) !important; }
.approval-card.rejected .approval-label { color: var(--danger) !important; }
.approval-prob {
    font-family: "JetBrains Mono", monospace !important;
    font-size: 2.4rem;
    font-weight: 700;
    margin: 8px 0;
}
.approval-card.approved .approval-prob { color: var(--success) !important; }
.approval-card.rejected .approval-prob { color: var(--danger) !important; }

/* ── RULE PATH ── */
.rule-step {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    padding: 10px 14px;
    border-left: 2px solid var(--border-accent);
    margin-bottom: 4px;
    background: var(--bg-tertiary);
    border-radius: 0 var(--radius) var(--radius) 0;
    font-family: "JetBrains Mono", monospace !important;
    font-size: 0.78rem;
    color: var(--text-secondary) !important;
}
.rule-step-num {
    color: var(--accent) !important;
    min-width: 20px;
    font-weight: 600;
}
.rule-step.leaf {
    border-left-color: var(--success);
    background: var(--success-dim);
}
.rule-step.leaf.bad { border-left-color: var(--danger); background: var(--danger-dim); }

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-tertiary) !important;
    font-family: "DM Mono", monospace !important;
    font-size: 0.82rem !important;
    font-weight: 400 !important;
    padding: 10px 20px !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    margin-bottom: -1px !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
    background: transparent !important;
}

/* ── SLIDERS & INPUTS ── */
.stSlider [data-baseweb="slider"] { padding: 0 !important; }
.stSelectbox > div > div { background: var(--bg-tertiary) !important; border-color: var(--border) !important; }
.stRadio [data-testid="stMarkdownContainer"] p { color: var(--text-secondary) !important; }

/* ── BUTTONS ── */
.stButton > button {
    background: var(--accent-dim) !important;
    border: 1px solid var(--border-accent) !important;
    color: var(--accent) !important;
    font-family: "DM Mono", monospace !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    border-radius: var(--radius) !important;
    padding: 8px 20px !important;
    transition: var(--transition) !important;
}
.stButton > button:hover {
    background: var(--border-accent) !important;
    border-color: var(--accent) !important;
}

/* ── CHECKBOXES ── */
.stCheckbox {
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 8px 14px !important;
    margin: 3px 0 !important;
    background: var(--bg-secondary);
    transition: var(--transition);
}
.stCheckbox:hover {
    border-color: var(--border-accent) !important;
    background: var(--bg-tertiary) !important;
}
.stCheckbox span[data-testid="stWidgetLabel"] p,
.stCheckbox p,
.stCheckbox > label > div > p {
    color: var(--text-secondary) !important;
    font-family: "JetBrains Mono", monospace !important;
    font-size: 0.82rem !important;
}
.stCheckbox input[type="checkbox"] {
    accent-color: var(--accent) !important;
    width: 15px !important;
    height: 15px !important;
    cursor: pointer !important;
}

/* ── TOP NAV BAR — rendered via st.html(), styled inline ── */

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--border-accent); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }
</style>
'''


def inject_css():
    st.markdown(ENTERPRISE_CSS, unsafe_allow_html=True)


def page_header(icon_name, title, description):
    icon_svg = icon(icon_name, color='#4d9de0', size=20)
    st.markdown(f'''
    <div class="page-header">
        <div class="page-header-icon">{icon_svg}</div>
        <div>
            <div class="page-header-title">{title}</div>
            <div class="page-header-desc">{description}</div>
        </div>
    </div>
    ''', unsafe_allow_html=True)


def metric_card(value, label, color_class='', delta=None, delta_positive=True):
    delta_html = ''
    if delta is not None:
        sign = '+' if delta_positive else ''
        cls = 'pos' if delta_positive else 'neg'
        delta_html = f'<div class="metric-delta {cls}">{sign}{delta}</div>'
    st.markdown(f'''
    <div class="metric-card {color_class}">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
    </div>
    ''', unsafe_allow_html=True)


def badge(text, variant='accent'):
    icon_map = {
        'fair': ('check', '#2ecc71'),
        'biased': ('cross', '#e74c3c'),
        'warning-b': ('warning', '#f39c12'),
        'accent': ('check', '#4d9de0'),
    }
    ic, col = icon_map.get(variant, ('check', '#4d9de0'))
    ic_svg = icon(ic, color=col, size=11)
    return f'<span class="badge badge-{variant}">{ic_svg} {text}</span>'


def sidebar_logo():
    st.sidebar.markdown('''
    <div class="sidebar-logo">
        <div class="logo-text">CreditXAI</div>
        <div class="logo-sub">Enterprise v2.0 Research Edition</div>
    </div>
    ''', unsafe_allow_html=True)


NAV_PAGES = [
    ('01', 'Risk',           'Risk_Prediction'),
    ('02', 'Global XAI',     'Global_Explainability'),
    ('03', 'Local XAI',      'Local_Explainability'),
    ('04', 'Counterfactual', 'Counterfactual_Analysis'),
    ('05', 'Surrogate',      'Surrogate_Rules'),
    ('06', 'Interactions',   'Feature_Interactions'),
    ('07', 'Fairness',       'Fairness_Audit'),
    ('08', 'Comparison',     'Model_Comparison'),
    ('09', 'Drift',          'Drift_Monitor'),
    ('10', 'Report',         'Regulatory_Report'),
]

def top_nav(current_page_num='01'):
    items = ''
    for num, label, slug in NAV_PAGES:
        if num == current_page_num:
            items += (
                f'<div style="font-family:DM Mono,monospace;font-size:0.68rem;'
                f'color:#4d9de0;letter-spacing:.07em;text-transform:uppercase;'
                f'padding:10px 16px;border-bottom:2px solid #4d9de0;'
                f'background:rgba(77,157,224,0.08);white-space:nowrap;">'
                f'{num} · {label}</div>'
            )
        else:
            items += (
                f'<a href="/{slug}" target="_self" style="font-family:DM Mono,monospace;'
                f'font-size:0.68rem;color:#555d78;letter-spacing:.07em;'
                f'text-transform:uppercase;padding:10px 16px;text-decoration:none;'
                f'border-bottom:2px solid transparent;white-space:nowrap;'
                f'transition:color .15s,border-color .15s;display:block;"'
                f'onmouseover="this.style.color=\'#4d9de0\';this.style.borderBottomColor=\'#2e4a7a\'"'
                f'onmouseout="this.style.color=\'#555d78\';this.style.borderBottomColor=\'transparent\'">'
                f'{num} · {label}</a>'
            )
    st.html(
        f'<nav style="display:flex;align-items:stretch;background:#111318;'
        f'border:1px solid #232736;border-radius:6px;margin-bottom:20px;'
        f'overflow-x:auto;overflow-y:hidden;">{items}</nav>'
    )


def info_panel(text):
    st.markdown(f'<div class="info-panel">{text}</div>', unsafe_allow_html=True)


def warning_panel(text):
    st.markdown(f'<div class="warning-panel">{text}</div>', unsafe_allow_html=True)


def section_divider():
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
