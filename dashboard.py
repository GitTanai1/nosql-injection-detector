import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import warnings
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
    accuracy_score, f1_score,
    precision_score, recall_score
)

warnings.filterwarnings('ignore')

st.set_page_config(page_title='NoSQLGuard', page_icon='🔗', layout='wide')

# ── Load model ────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return {
        'svm':      joblib.load('models/svm_model.pkl'),
        'scaler':   joblib.load('models/scaler.pkl'),
        'pca':      joblib.load('models/pca.pkl'),
        'meta':     joblib.load('models/meta.pkl'),
        'encoders': joblib.load('models/encoders.pkl'),
    }

# ── Load predictions (for Model Performance page) ────────────
@st.cache_data
def load_predictions():
    return pd.read_csv('outputs/predictions.csv')

# ── Load ORIGINAL dataset (for Attack Map + Overview) ────────
@st.cache_data
def load_raw():
    return pd.read_csv('data/blockchain_nosql_injection.csv')

model   = load_model()
pred_df = load_predictions()
raw_df  = load_raw()

# ── Feature builder ───────────────────────────────────────────
def build_features(request_body, query_string, confidence,
                   response_code, request_bytes, latency_ms,
                   http_method, blockchain):
    qs = str(query_string)
    rb = str(request_body)
    le = model['encoders']

    def encode(col, val):
        try:
            return int(le[col].transform([val])[0])
        except ValueError:
            return 0

    return {
        # ── Numeric ──────────────────────────────────────────
        'confidence':        confidence,
        'request_bytes':     request_bytes,
        'latency_ms':        latency_ms,
        'response_code':     response_code,
        'response_bytes':    0,
        'asn':               0,
        'geo_lat':           0,
        'geo_lon':           0,
        'rate_limited':      0,
        'pii_exposure_risk': 0,
        'ledger_committed':  0,
        'block_height':      0,
        'hour':              12,
        'minute':            0,
        'dayofweek':         2,
        # ── Text structural ──────────────────────────────────
        'qs_length':         len(qs),
        'rb_length':         len(rb),
        'qs_is_empty':       int(len(qs.strip()) == 0),
        'rb_is_empty':       int(len(rb.strip()) == 0),
        'qs_has_pct':        int('%' in qs),
        'rb_has_brace':      int('{' in rb),
        # ── Presence flags ───────────────────────────────────
        'has_session':       0,
        'has_device':        0,
        'has_user':          1,
        'has_account':       1,
        'has_tx':            0,
        # ── Encoded categoricals ─────────────────────────────
        'http_method_enc':          encode('http_method', http_method),
        'blockchain_platform_enc':  encode('blockchain_platform', blockchain),
        'source_country_enc':       0,
        'channel_or_network_enc':   0,
        'smart_contract_enc':       0,
        'contract_function_enc':    0,
        'onchain_event_type_enc':   0,
        'environment_enc':          0,
        'region_enc':               0,
        'service_name_enc':         0,
        'app_name_enc':             0,
        'detected_by_enc':          0,
        'user_agent_enc':           0,
    }

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.markdown('## 🔗 NoSQLGuard')
st.sidebar.markdown('Blockchain NoSQL Injection Detection')
page = st.sidebar.radio('Navigate', [
    '📊 Dataset Overview',
    '📈 Model Performance',
    '🌍 Attack Map',
    '🔍 Predict a Request',
], key='main_nav')
st.sidebar.divider()
st.sidebar.markdown('**Dataset**')
st.sidebar.markdown('• 800 records  ·  53 features')
st.sidebar.markdown('• Normal: 603 (75.4%)')
st.sidebar.markdown('• Attack: 197 (24.6%)')
st.sidebar.markdown('**Model**')
st.sidebar.markdown('• SVM RBF · C=10 · Balanced')
st.sidebar.markdown('• CV AUC: 0.983 ± 0.011')
st.sidebar.markdown('• Test Accuracy: 0.944')

# ══════════════════════════════════════════════════════════════
# PAGE 1 — DATASET OVERVIEW
# ══════════════════════════════════════════════════════════════
if page == '📊 Dataset Overview':
    st.title('📊 Dataset Overview')

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Total Records', '800')
    c2.metric('Features', '53')
    c3.metric('Normal', '603 (75.4%)')
    c4.metric('Attacks', '197 (24.6%)')
    c5.metric('Platforms', str(raw_df['blockchain_platform'].nunique()))
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(values=[603, 197], names=['Normal', 'Attack'],
                     color_discrete_sequence=['#4488ff', '#ff4466'],
                     hole=0.4, title='Class Distribution')
        fig.update_layout(paper_bgcolor='#0e1117', font_color='white')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        plat = raw_df[raw_df['is_nosql_injection'] == 1][
            'blockchain_platform'].value_counts()
        fig = px.bar(x=plat.index, y=plat.values,
                     color=plat.values, color_continuous_scale='Reds',
                     title='Attacks by Blockchain Platform')
        fig.update_layout(paper_bgcolor='#0e1117', font_color='white')
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        inj = raw_df['injection_type'].value_counts().dropna()
        fig = px.bar(x=inj.index, y=inj.values,
                     color=inj.values, color_continuous_scale='Oranges',
                     title='NoSQL Injection Types')
        fig.update_layout(paper_bgcolor='#0e1117', font_color='white')
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        atk = raw_df[raw_df['is_nosql_injection'] == 1]['confidence']
        nrm = raw_df[raw_df['is_nosql_injection'] == 0]['confidence']
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=nrm, name='Normal',
                                   marker_color='#4488ff', opacity=0.7, nbinsx=20))
        fig.add_trace(go.Histogram(x=atk, name='Attack',
                                   marker_color='#ff4466', opacity=0.7, nbinsx=20))
        fig.update_layout(barmode='overlay', title='Confidence Distribution',
                          paper_bgcolor='#0e1117', font_color='white')
        st.plotly_chart(fig, use_container_width=True)

    # FIX: unique key added to avoid DuplicateElementId
    filt = st.radio('Filter', ['All', 'Normal', 'Attacks Only'],
                    horizontal=True, key='dataset_filter')
    show = raw_df if filt == 'All' else (
        raw_df[raw_df['is_nosql_injection'] == 0] if filt == 'Normal'
        else raw_df[raw_df['is_nosql_injection'] == 1])
    st.dataframe(show.head(30), use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════
elif page == '📈 Model Performance':
    st.title('📈 Model Performance')

    try:
        y_true = pred_df['true_label']
        y_pred = pred_df['predicted']
        y_prob = pred_df['attack_prob']
    except Exception as e:
        st.error(f'Run nosql_injection_ml_project.py first. Error: {e}')
        st.stop()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric('Accuracy',  f'{accuracy_score(y_true, y_pred):.4f}')
    c2.metric('Precision', f'{precision_score(y_true, y_pred):.4f}')
    c3.metric('Recall',    f'{recall_score(y_true, y_pred):.4f}')
    c4.metric('F1-Score',  f'{f1_score(y_true, y_pred):.4f}')
    c5.metric('ROC-AUC',   f'{roc_auc_score(y_true, y_prob):.4f}')
    st.info('Expected: Accuracy ~0.94 | AUC ~0.97 — Realistic, not 1.0')
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        cm = confusion_matrix(y_true, y_pred)
        fig = px.imshow(cm, text_auto=True,
                        color_continuous_scale='Blues',
                        labels=dict(x='Predicted', y='Actual'),
                        x=['Normal', 'Attack'], y=['Normal', 'Attack'],
                        title='Confusion Matrix')
        fig.update_layout(paper_bgcolor='#0e1117', font_color='white')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, fill='tozeroy',
                                 name=f'SVM (AUC={auc:.3f})',
                                 line=dict(color='#00f5c4', width=2),
                                 fillcolor='rgba(0,245,196,0.12)'))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1],
                                 line=dict(color='gray', dash='dash'),
                                 name='Random'))
        fig.update_layout(title='ROC Curve',
                          paper_bgcolor='#0e1117', plot_bgcolor='#0e1117',
                          font_color='white')
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 3 — ATTACK MAP
# ══════════════════════════════════════════════════════════════
elif page == '🌍 Attack Map':
    st.title('🌍 Global Attack Map')
    attacks = raw_df[raw_df['is_nosql_injection'] == 1].copy()

    valid_geo = attacks[
        (attacks['geo_lat'].notna()) &
        (attacks['geo_lon'].notna()) &
        (attacks['geo_lat'] != 0) &
        (attacks['geo_lon'] != 0)
    ]

    if len(valid_geo) > 5:
        fig = px.scatter_geo(
            valid_geo, lat='geo_lat', lon='geo_lon',
            color='confidence', size='confidence',
            hover_data=['source_country', 'blockchain_platform'],
            color_continuous_scale='Reds',
            projection='natural earth', size_max=15,
            title='NoSQL Injection Attack Origins'
        )
        fig.update_layout(
            paper_bgcolor='#0e1117', height=450,
            geo=dict(bgcolor='#0e1117', landcolor='#1e2130',
                     showcountries=True, countrycolor='#333355'),
            font_color='white'
        )
    else:
        st.info('ℹ️ Geo coordinates not available — showing country-level map')
        ctry_counts = attacks['source_country'].value_counts().reset_index()
        ctry_counts.columns = ['country', 'attacks']
        fig = px.choropleth(
            ctry_counts,
            locations='country',
            locationmode='country names',
            color='attacks',
            color_continuous_scale='Reds',
            title='NoSQL Injection Attacks by Country'
        )
        fig.update_layout(
            paper_bgcolor='#0e1117', font_color='white', height=450,
            geo=dict(bgcolor='#0e1117', showframe=False,
                     showcountries=True, countrycolor='#333355',
                     landcolor='#1e2130')
        )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        ctry = attacks['source_country'].value_counts().head(10)
        fig = px.bar(x=ctry.values, y=ctry.index, orientation='h',
                     color=ctry.values, color_continuous_scale='Reds',
                     title='Top 10 Source Countries')
        fig.update_layout(paper_bgcolor='#0e1117', font_color='white')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        raw_df['timestamp_utc'] = pd.to_datetime(raw_df['timestamp_utc'])
        raw_df['hour'] = raw_df['timestamp_utc'].dt.hour
        hourly = raw_df.groupby('hour')['is_nosql_injection'].mean() * 100
        fig = go.Figure(go.Scatter(
            x=hourly.index, y=hourly.values,
            fill='tozeroy', mode='lines+markers',
            line=dict(color='#00f5c4', width=2)
        ))
        fig.update_layout(title='Attack Rate by Hour (%)',
                          paper_bgcolor='#0e1117', plot_bgcolor='#0e1117',
                          font_color='white')
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 4 — PREDICT A REQUEST
# ══════════════════════════════════════════════════════════════
elif page == '🔍 Predict a Request':
    st.title('🔍 Predict a Request')
    st.markdown('Runs SVM model directly — no API, no Flask needed.')

    col1, col2 = st.columns(2)
    with col1:
        request_body  = st.text_area(
            'Request Body (JSON)',
            '{"username":{"$ne":null},"password":{"$ne":null}}',
            height=100
        )
        query_string  = st.text_input('Query String', 'q=status%3AOK')
        response_code = st.number_input('Response Code', value=200)
        request_bytes = st.number_input('Request Bytes', value=878)
    with col2:
        confidence  = st.slider('WAF Confidence', 0.0, 1.0, 0.85, 0.01)
        st.caption('⚠️ Confidence is the strongest feature — set high to test attacks')
        latency_ms  = st.number_input('Latency (ms)', value=60)
        http_method = st.selectbox('HTTP Method', ['GET', 'POST', 'PUT', 'DELETE'])
        blockchain  = st.selectbox('Blockchain Platform', [
            'HyperledgerFabric', 'Ethereum-Private',
            'Quorum', 'Polygon-Edge', 'Corda'
        ])

    if st.button('🔍 Predict', type='primary', use_container_width=True):
        features = build_features(
            request_body, query_string, confidence,
            response_code, request_bytes, latency_ms,
            http_method, blockchain
        )
        meta    = model['meta']
        X_input = pd.DataFrame([features]).reindex(
            columns=meta['feature_names'], fill_value=0).astype(float)
        X_sc    = model['scaler'].transform(X_input)
        X_pca   = model['pca'].transform(X_sc)
        pred    = int(model['svm'].predict(X_pca)[0])
        proba   = float(model['svm'].predict_proba(X_pca)[0][1])

        if pred == 1:
            st.error('🚨 NoSQL INJECTION DETECTED')
        else:
            st.success('✅ NORMAL TRAFFIC')

        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Prediction', 'ATTACK' if pred == 1 else 'NORMAL')
        c2.metric('Attack Prob', f'{proba:.1%}')
        c3.metric('Action', 'BLOCK' if pred == 1 else 'ALLOW')
        c4.metric('Risk', 'HIGH' if proba > 0.8 else
                  'MEDIUM' if proba > 0.5 else 'LOW')

        fig = go.Figure(go.Indicator(
            mode='gauge+number', value=proba * 100,
            title={'text': 'Attack Probability (%)'},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': '#ff4466' if pred == 1 else '#00f5c4'},
                'steps': [
                    {'range': [0,  40], 'color': '#0d2b0d'},
                    {'range': [40, 70], 'color': '#2b2b0d'},
                    {'range': [70,100], 'color': '#2b0d0d'}
                ],
                'threshold': {
                    'line': {'color': 'white', 'width': 4},
                    'value': 70
                }
            }
        ))
        fig.update_layout(paper_bgcolor='#0e1117', font_color='white', height=280)
        st.plotly_chart(fig, use_container_width=True)