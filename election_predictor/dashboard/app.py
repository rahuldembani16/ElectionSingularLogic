"""
Interactive Dashboard for Election Prediction Visualization
Built with Plotly Dash
"""

import dash
from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_loader import ElectionDataLoader, load_election_data
from feature_engineering import FeatureEngineer
from models.baseline import WeightedAveragePredictor

logger = logging.getLogger(__name__)

# ========== Load Data ==========

DATA_PATH = Path(__file__).parent.parent / 'dataset' / 'election_dataset_2024.xlsx'

try:
    loader = ElectionDataLoader(str(DATA_PATH))
    dataset = loader.load()
    feature_engineer = FeatureEngineer(dataset)
    
    # Initialize predictor
    predictor = WeightedAveragePredictor(
        party_ids=list(dataset.party_names.keys()),
        party_names=dataset.party_names
    )
    
    DATA_LOADED = True
except Exception as e:
    logger.error(f"Failed to load data: {e}")
    DATA_LOADED = False

# ========== App Setup ==========

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="Election Prediction Dashboard"
)

# ========== Color Scheme ==========

PARTY_COLORS = {
    1: '#0066CC',   # NEA DIMOKRATIA - Blue
    2: '#E32636',   # SYRIZA - Red
    3: '#00A550',   # PASOK - Green
    4: '#8B0000',   # KKE - Dark Red
    5: '#FFD700',   # ELLINIKI LYSI - Gold
    6: '#4B0082',   # NIKI - Indigo
    7: '#FF69B4',   # PLEFSI - Pink
    8: '#FF4500',   # MeRA25 - Orange Red
}

def get_party_color(party_id: int) -> str:
    """Get color for party"""
    return PARTY_COLORS.get(party_id, f'hsl({(party_id * 37) % 360}, 70%, 50%)')

# ========== Layout ==========

header = dbc.Row([
    dbc.Col([
        html.H1("🗳️ Election Prediction Dashboard", className="text-primary"),
        html.P("Real-time election result prediction using ML models", className="lead text-muted")
    ], width=12)
], className="mb-4 mt-3")

controls = dbc.Card([
    dbc.CardHeader(html.H5("⚙️ Prediction Controls", className="mb-0")),
    dbc.CardBody([
        html.Label("Time After Polls Close (minutes)", className="fw-bold"),
        dcc.Slider(
            id='time-slider',
            min=15,
            max=300,
            step=15,
            value=60,
            marks={i: f'{i}m' for i in [15, 30, 60, 90, 120, 180, 240, 300]},
            className="mb-3"
        ),
        html.Hr(),
        dbc.Button("▶️ Run Simulation", id="run-simulation", color="success", className="w-100 mb-2"),
        dbc.Button("🔄 Reset", id="reset-btn", color="secondary", className="w-100"),
        html.Hr(),
        html.Div(id='reporting-stats', className="mt-3")
    ])
], className="mb-4")

prediction_chart = dbc.Card([
    dbc.CardHeader(html.H5("📊 Current Predictions", className="mb-0")),
    dbc.CardBody([
        dcc.Graph(id='prediction-bar-chart', style={'height': '400px'})
    ])
])

accuracy_chart = dbc.Card([
    dbc.CardHeader(html.H5("📈 Prediction Accuracy Over Time", className="mb-0")),
    dbc.CardBody([
        dcc.Graph(id='accuracy-line-chart', style={'height': '350px'})
    ])
], className="mt-4")

geographic_chart = dbc.Card([
    dbc.CardHeader(html.H5("🗺️ Geographic Reporting Progress", className="mb-0")),
    dbc.CardBody([
        dcc.Graph(id='geographic-chart', style={'height': '350px'})
    ])
], className="mt-4")

final_results = dbc.Card([
    dbc.CardHeader(html.H5("✅ Final Results (Ground Truth)", className="mb-0")),
    dbc.CardBody([
        html.Div(id='final-results-table')
    ])
])

app.layout = dbc.Container([
    header,
    dbc.Row([
        dbc.Col([controls, final_results], width=3),
        dbc.Col([prediction_chart, accuracy_chart, geographic_chart], width=9)
    ]),
    dcc.Interval(id='simulation-interval', interval=1000, disabled=True, n_intervals=0),
    dcc.Store(id='simulation-state', data={'running': False, 'current_minute': 15})
], fluid=True, className="p-3")

# ========== Callbacks ==========

@callback(
    Output('prediction-bar-chart', 'figure'),
    Output('reporting-stats', 'children'),
    Input('time-slider', 'value')
)
def update_prediction(minutes):
    """Update prediction chart based on slider"""
    if not DATA_LOADED:
        return go.Figure(), "Data not loaded"
    
    # Get snapshot
    snapshots = loader.get_temporal_snapshots([minutes])
    snapshot = snapshots[minutes]
    
    # Create features and predict
    features = feature_engineer.create_realtime_features(
        snapshot['results'],
        snapshot['vote_details'],
        snapshot['reporting_percentage']
    )
    
    result = predictor.predict(features.features)
    
    # Prepare data for chart
    chart_data = []
    for party_id, pct in result.predicted_percentages.items():
        actual_pct = dataset.final_results[
            dataset.final_results['GroupId'] == party_id
        ]['VotePercentage'].values[0]
        
        chart_data.append({
            'Party': dataset.party_names[party_id][:20],
            'Predicted': pct,
            'Actual': actual_pct,
            'Party ID': party_id
        })
    
    df = pd.DataFrame(chart_data).sort_values('Predicted', ascending=True).tail(10)
    
    # Create bar chart
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=df['Party'],
        x=df['Actual'],
        name='Actual Result',
        orientation='h',
        marker_color='rgba(100, 100, 100, 0.6)',
        text=[f"{v:.1f}%" for v in df['Actual']],
        textposition='inside'
    ))
    
    fig.add_trace(go.Bar(
        y=df['Party'],
        x=df['Predicted'],
        name='Predicted',
        orientation='h',
        marker_color=[get_party_color(pid) for pid in df['Party ID']],
        text=[f"{v:.1f}%" for v in df['Predicted']],
        textposition='inside'
    ))
    
    fig.update_layout(
        barmode='overlay',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
        xaxis_title='Vote Share (%)',
        margin=dict(l=10, r=10, t=30, b=30)
    )
    
    # Stats
    stats = dbc.Card([
        dbc.CardBody([
            html.H6(f"📊 {snapshot['reporting_percentage']:.1f}% Reported"),
            html.P(f"✅ {snapshot['venues_reported']:,} / {dataset.num_venues:,} venues"),
            html.Hr(),
            html.Small(f"⏱️ +{minutes} minutes after polls close", className="text-muted")
        ])
    ], color="dark", outline=True)
    
    return fig, stats


@callback(
    Output('accuracy-line-chart', 'figure'),
    Input('time-slider', 'value')
)
def update_accuracy_chart(current_minutes):
    """Show prediction accuracy over time"""
    if not DATA_LOADED:
        return go.Figure()
    
    intervals = [15, 30, 45, 60, 75, 90, 120, 150, 180, 240]
    intervals = [i for i in intervals if i <= current_minutes]
    
    accuracy_data = []
    
    for minutes in intervals:
        snapshots = loader.get_temporal_snapshots([minutes])
        snapshot = snapshots[minutes]
        
        features = feature_engineer.create_realtime_features(
            snapshot['results'],
            snapshot['vote_details'],
            snapshot['reporting_percentage']
        )
        
        result = predictor.predict(features.features)
        
        # Calculate mean absolute error for top 5 parties
        for party_id in list(dataset.party_names.keys())[:5]:
            pred = result.predicted_percentages.get(party_id, 0)
            actual = dataset.final_results[
                dataset.final_results['GroupId'] == party_id
            ]['VotePercentage'].values[0]
            
            accuracy_data.append({
                'Minutes': minutes,
                'Party': dataset.party_names[party_id][:15],
                'Error': abs(pred - actual),
                'Predicted': pred,
                'Actual': actual
            })
    
    df = pd.DataFrame(accuracy_data)
    
    fig = px.line(
        df, x='Minutes', y='Error', color='Party',
        title=None,
        labels={'Error': 'Prediction Error (%)', 'Minutes': 'Minutes After Polls Close'}
    )
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation='h', yanchor='bottom', y=1.02),
        margin=dict(l=10, r=10, t=30, b=30)
    )
    
    return fig


@callback(
    Output('geographic-chart', 'figure'),
    Input('time-slider', 'value')
)
def update_geographic_chart(minutes):
    """Show geographic reporting progress"""
    if not DATA_LOADED:
        return go.Figure()
    
    snapshots = loader.get_temporal_snapshots([minutes])
    snapshot = snapshots[minutes]
    
    reported_tms = snapshot['results']['TM_ID'].tolist()
    reported_venues = dataset.venues[dataset.venues['TM_ID'].isin(reported_tms)]
    
    # Aggregate by EP (periphery)
    ep_stats = []
    for ep_id in dataset.venues['EP_ID'].unique():
        total_in_ep = len(dataset.venues[dataset.venues['EP_ID'] == ep_id])
        reported_in_ep = len(reported_venues[reported_venues['EP_ID'] == ep_id])
        ep_name = dataset.venues[dataset.venues['EP_ID'] == ep_id]['EP'].iloc[0]
        
        ep_stats.append({
            'Region': ep_name[:25] if isinstance(ep_name, str) else f"Region {ep_id}",
            'Reported': reported_in_ep / total_in_ep * 100,
            'Count': f"{reported_in_ep}/{total_in_ep}"
        })
    
    df = pd.DataFrame(ep_stats).sort_values('Reported', ascending=True).tail(15)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=df['Region'],
        x=df['Reported'],
        orientation='h',
        marker_color=px.colors.sequential.Viridis,
        text=[f"{v:.0f}%" for v in df['Reported']],
        textposition='inside'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis_title='Reporting Progress (%)',
        xaxis_range=[0, 100],
        margin=dict(l=10, r=10, t=10, b=30)
    )
    
    return fig


@callback(
    Output('final-results-table', 'children'),
    Input('time-slider', 'value')  # Just for initialization
)
def update_final_results(_):
    """Show final results table"""
    if not DATA_LOADED:
        return "Data not loaded"
    
    top_parties = dataset.final_results.nlargest(8, 'Votes')
    
    rows = []
    for _, row in top_parties.iterrows():
        rows.append(html.Tr([
            html.Td(row['GroupName'][:20], style={'fontSize': '0.85rem'}),
            html.Td(f"{row['VotePercentage']:.2f}%", className="text-end")
        ]))
    
    table = dbc.Table([
        html.Thead(html.Tr([
            html.Th("Party"),
            html.Th("Final %", className="text-end")
        ])),
        html.Tbody(rows)
    ], size="sm", hover=True, className="mb-0")
    
    return table


# ========== Main ==========

if __name__ == "__main__":
    app.run(debug=True, port=8050)
