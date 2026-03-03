import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any, Literal
from enum import Enum

# ============================================
# 1. DATA STRUCTURES & ENGINE (From Previous Step)
# ============================================

class FrameworkId(str, Enum):
    EU = 'EU'
    HKMA = 'HKMA'
    SG = 'SG'

class IRRMDimension(str, Enum):
    EPISTEMIC = 'EPISTEMIC'
    INSTITUTIONAL = 'INSTITUTIONAL'
    CULTURAL = 'CULTURAL'
    PERCEPTUAL = 'PERCEPTUAL'
    SYSTEMIC = 'SYSTEMIC'
    REFLEXIVITY = 'REFLEXIVITY'

class ResponseType(str, Enum):
    YES = 'Yes'
    NO = 'No'
    PARTIAL = 'Partial'
    NA = 'NA'

class MaturityLevel(int, Enum):
    L1 = 1
    L2 = 2
    L3 = 3
    L4 = 4
    L5 = 5

@dataclass
class Framework:
    id: str
    name: str
    weight: int
    color: str

@dataclass
class Requirement:
    reqId: str
    framework: str
    principle: str
    question: str
    irrmPrimary: str
    relatedEU: List[str]
    relatedHKMA: List[str]
    relatedSG: List[str]

@dataclass
class AssessmentResponse:
    reqId: str
    response: ResponseType
    maturityLevel: MaturityLevel
    notes: Optional[str] = None
    assessedAt: str = field(default_factory=lambda: datetime.now().isoformat())

# --- Constants (Subset for Demo) ---
FRAMEWORKS = [
    Framework(id='EU', name='EU AI Act', weight=35, color='#3B82F6'),
    Framework(id='HKMA', name='HKMA/SFC', weight=35, color='#10B981'),
    Framework(id='SG', name='Singapore AI', weight=30, color='#8B5CF6')
]

IRRM_DIMENSIONS = [
    {'id': 'EPISTEMIC', 'name': 'Epistemic', 'color': '#3B82F6'},
    {'id': 'INSTITUTIONAL', 'name': 'Institutional', 'color': '#10B981'},
    {'id': 'CULTURAL', 'name': 'Cultural', 'color': '#F59E0B'},
    {'id': 'PERCEPTUAL', 'name': 'Perceptual', 'color': '#EC4899'},
    {'id': 'SYSTEMIC', 'name': 'Systemic', 'color': '#8B5CF6'},
    {'id': 'REFLEXIVITY', 'name': 'Reflexivity', 'color': '#06B6D4'}
]

REQUIREMENTS_DATA = [
    {"reqId": "AI-RISK-035", "framework": "EU", "principle": "Risk Management", "question": "Has a risk management system been established?", "irrmPrimary": "INSTITUTIONAL", "relatedEU": [], "relatedHKMA": ["HK-AI-GOV-1"], "relatedSG": ["SG-ACCOUNT-9.5.1"]},
    {"reqId": "HK-GENAI-1.1", "framework": "HKMA", "principle": "Governance", "question": "Is the scope of customer-facing GenAI clearly defined?", "irrmPrimary": "INSTITUTIONAL", "relatedEU": ["AI-COMPLY-026"], "relatedHKMA": [], "relatedSG": ["SG-ACCOUNT-9.5.1"]},
    {"reqId": "SG-DATA-8.1.1", "framework": "SG", "principle": "Data Governance", "question": "Have you assessed quality of training data?", "irrmPrimary": "EPISTEMIC", "relatedEU": ["AI-DATA-009"], "relatedHKMA": ["HK-AI-DEV-4"], "relatedSG": []},
    {"reqId": "AI-PROHIB-005A", "framework": "EU", "principle": "Prohibited Practices", "question": "Verified no subliminal techniques used?", "irrmPrimary": "INSTITUTIONAL", "relatedEU": [], "relatedHKMA": [], "relatedSG": []},
    {"reqId": "HK-AI-MON-9", "framework": "HKMA", "principle": "Monitoring", "question": "Conduct periodic reviews of AI applications?", "irrmPrimary": "EPISTEMIC", "relatedEU": ["AI-COMPLY-277"], "relatedHKMA": [], "relatedSG": ["SG-ROBUST-6.7.1"]},
    {"reqId": "SG-SECURITY-5.1.1", "framework": "SG", "principle": "Security", "question": "Implemented security controls against adversarial attacks?", "irrmPrimary": "SYSTEMIC", "relatedEU": ["AI-TECH-009"], "relatedHKMA": ["HK-AI-MON-11"], "relatedSG": []},
]

REQUIREMENTS = [Requirement(**req) for req in REQUIREMENTS_DATA]

# --- Engine Logic ---
class AIGovernanceEngine:
    def __init__(self, responses: List[AssessmentResponse]):
        self.responses = responses

    def _score_to_maturity(self, pct: float) -> int:
        if pct >= 90: return 5
        if pct >= 80: return 4
        if pct >= 60: return 3
        if pct >= 40: return 2
        return 1

    def calculate_framework_scores(self):
        scores = []
        for fw in FRAMEWORKS:
            fw_reqs = [r.reqId for r in REQUIREMENTS if r.framework == fw.id]
            fw_responses = [r for r in self.responses if r.reqId in fw_reqs]
            
            total = len(fw_responses)
            if total == 0: continue
            
            met = len([r for r in fw_responses if r.response == ResponseType.YES])
            partial = len([r for r in fw_responses if r.response == ResponseType.PARTIAL])
            
            pct = ((met * 100) + (partial * 50)) / total
            scores.append({'framework': fw.id, 'name': fw.name, 'score': pct, 'color': fw.color, 'weight': fw.weight})
        return scores

    def calculate_dimension_scores(self):
        scores = []
        for dim in IRRM_DIMENSIONS:
            dim_reqs = [r.reqId for r in REQUIREMENTS if r.irrmPrimary == dim['id']]
            dim_responses = [r for r in self.responses if r.reqId in dim_reqs]
            
            total = len(dim_responses)
            if total == 0: continue
            
            met = len([r for r in dim_responses if r.response == ResponseType.YES])
            partial = len([r for r in dim_responses if r.response == ResponseType.PARTIAL])
            
            pct = ((met * 100) + (partial * 50)) / total
            scores.append({'dimension': dim['name'], 'score': pct, 'color': dim['color']})
        return scores

    def get_overall_score(self, fw_scores):
        total_weight = sum(f['weight'] for f in fw_scores)
        if total_weight == 0: return 0
        weighted_sum = sum(f['score'] * f['weight'] for f in fw_scores)
        return weighted_sum / total_weight

# ============================================
# 2. STREAMLIT UI
# ============================================

st.set_page_config(page_title="AI Governance Tool", layout="wide", page_icon="🛡️")

# Initialize Session State
if 'responses' not in st.session_state:
    st.session_state.responses = []
if 'current_tab' not in st.session_state:
    st.session_state.current_tab = "Dashboard"

def save_response(req_id, response, maturity, notes):
    # Remove existing
    st.session_state.responses = [r for r in st.session_state.responses if r.reqId != req_id]
    # Add new
    st.session_state.responses.append(AssessmentResponse(
        reqId=req_id,
        response=ResponseType(response),
        maturityLevel=MaturityLevel(maturity),
        notes=notes
    ))

def get_response(req_id):
    for r in st.session_state.responses:
        if r.reqId == req_id:
            return r
    return None

# Header
st.title("🛡️ AI Governance Assessment Tool")
st.markdown("**Unified compliance across EU AI Act, HKMA/SFC, Singapore AI Verify**")

# Tabs
tabs = st.tabs(["📊 Dashboard", "📝 Assessment", "🔍 Gap Analysis", "📑 Reports"])

# --- DASHBOARD TAB ---
with tabs[0]:
    engine = AIGovernanceEngine(st.session_state.responses)
    fw_scores = engine.calculate_framework_scores()
    dim_scores = engine.calculate_dimension_scores()
    overall_score = engine.get_overall_score(fw_scores)
    
    # Top Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Overall Compliance", f"{overall_score:.1f}%", delta="Based on weighted frameworks")
    with col2:
        total_reqs = len(REQUIREMENTS)
        assessed = len(st.session_state.responses)
        st.metric("Progress", f"{assessed}/{total_reqs}", delta=f"{int((assessed/total_reqs)*100)}% Complete")
    with col3:
        mature_count = len([r for r in st.session_state.responses if r.maturityLevel >= 4])
        st.metric("High Maturity", f"{mature_count}", delta="Level 4 or 5")

    # Charts Row
    c1, c2 = st.columns(2)
    
    with c1:
        st.subheader("Framework Breakdown")
        if fw_scores:
            df_fw = pd.DataFrame(fw_scores)
            fig_pie = px.pie(df_fw, values='score', names='name', color='name', color_discrete_map={f['name']: f['color'] for f in fw_scores}, hole=0.4)
            fig_pie.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("Complete assessments to see framework breakdown.")

    with c2:
        st.subheader("IRRM Dimensional Analysis")
        if dim_scores:
            df_dim = pd.DataFrame(dim_scores)
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=[d['score'] for d in dim_scores],
                theta=[d['dimension'] for d in dim_scores],
                fill='toself',
                name='Score',
                line_color='#3B82F6'
            ))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False)
            st.plotly_chart(fig_radar, use_container_width=True)
        else:
            st.info("Complete assessments to see dimensional analysis.")

# --- ASSESSMENT TAB ---
with tabs[1]:
    st.subheader("Requirement Assessment")
    
    # Filters
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        fw_filter = st.selectbox("Filter by Framework", ["All"] + [f.id for f in FRAMEWORKS])
    with col_f2:
        search = st.text_input("Search Requirements")
    
    filtered_reqs = REQUIREMENTS
    if fw_filter != "All":
        filtered_reqs = [r for r in filtered_reqs if r.framework == fw_filter]
    if search:
        filtered_reqs = [r for r in filtered_reqs if search.lower() in r.question.lower() or search.lower() in r.reqId.lower()]
    
    # Requirement List
    for req in filtered_reqs:
        existing = get_response(req.reqId)
        
        with st.expander(f"**{req.reqId}** ({req.framework}) - {req.question}", expanded=False):
            st.markdown(f"*Principle: {req.principle}* | *Dimension: {req.irrmPrimary}*")
            
            c1, c2, c3 = st.columns([2, 1, 2])
            with c1:
                response_val = st.selectbox(
                    "Response", 
                    ["Yes", "No", "Partial", "NA"], 
                    index=["Yes", "No", "Partial", "NA"].index(existing.response.value) if existing else 1,
                    key=f"resp_{req.reqId}"
                )
            with c2:
                maturity_val = st.select_slider(
                    "Maturity", 
                    options=[1, 2, 3, 4, 5], 
                    value=existing.maturityLevel if existing else 1,
                    key=f"mat_{req.reqId}"
                )
            with c3:
                notes_val = st.text_input("Notes / Evidence Link", value=existing.notes if existing else "", key=f"note_{req.reqId}")
            
            if st.button("Save", key=f"save_{req.reqId}"):
                save_response(req.reqId, response_val, maturity_val, notes_val)
                st.success(f"Saved {req.reqId}")
                st.rerun()

# --- GAP ANALYSIS TAB ---
with tabs[2]:
    st.subheader("Cross-Framework Gap Analysis")
    st.markdown("Requirements satisfied in one framework but missing in another.")
    
    gaps = []
    for req in REQUIREMENTS:
        resp = get_response(req.reqId)
        if not resp or resp.response in [ResponseType.NO, ResponseType.PARTIAL]:
            missing = []
            if req.relatedEU and not any(get_response(r) and get_response(r).response == ResponseType.YES for r in req.relatedEU):
                if req.framework != 'EU': missing.append('EU')
            if req.relatedHKMA and not any(get_response(r) and get_response(r).response == ResponseType.YES for r in req.relatedHKMA):
                if req.framework != 'HKMA': missing.append('HKMA')
            if req.relatedSG and not any(get_response(r) and get_response(r).response == ResponseType.YES for r in req.relatedSG):
                if req.framework != 'SG': missing.append('SG')
            
            if missing:
                gaps.append({'ID': req.reqId, 'Question': req.question, 'Missing In': ", ".join(missing)})
    
    if gaps:
        st.dataframe(pd.DataFrame(gaps), use_container_width=True)
    else:
        st.success("No cross-framework gaps detected based on current responses.")

# --- REPORTS TAB ---
with tabs[3]:
    st.subheader("Generate Reports")
    st.markdown("Export your compliance data.")
    
    if st.button("Download Assessment Data (CSV)"):
        if st.session_state.responses:
            df_resp = pd.DataFrame([asdict(r) for r in st.session_state.responses])
            csv = df_resp.to_csv(index=False).encode('utf-8')
            st.download_button("Download CSV", csv, "assessment_data.csv", "text/csv")
        else:
            st.warning("No data to export.")
            
    st.info("PDF Report generation requires additional libraries like `reportlab` or `pdfkit`.")
