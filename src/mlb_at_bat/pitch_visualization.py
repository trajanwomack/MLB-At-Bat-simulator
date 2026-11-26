"""Illustrative pitch display. Display coordinates NEVER enter model features."""
from __future__ import annotations
import numpy as np
import pandas as pd

DISPLAY_NOTICE = ('Schematic locations, not measured or predicted pitch placement. Called strikes are drawn inside and balls outside a fixed illustrative zone. '
                  'Swinging strikes can occur outside the real zone. Fouls and balls in play have neutral display positions. '
                  'The batter is a generic figure; no swing trajectory, contact quality, hit/out or scoring is predicted.')


def matchup_catalog(pa, *, start='2026-09-01', end='2026-10-01'):
    """UI candidates only; full history/provider validates again before execution."""
    required={'game_date','pitcher','batter','game_pk','at_bat_number','starting_pitch_number'}
    if required-set(pa):raise ValueError('PA table is missing matchup context columns')
    dates=pd.to_datetime(pa.game_date)
    mask=dates.ge(start)&dates.lt(end)
    for flag in ['sequence_complete','stable_matchup','outcome_eligible','starts_at_zero_count']:
        if flag not in pa:raise ValueError(f'Missing PA quality flag: {flag}')
        mask &= pa[flag].fillna(False).astype(bool)
    return pa.loc[mask].sort_values(['game_date','game_pk','at_bat_number']).reset_index(drop=True)


def display_pitches(trace, *, seed=42, batter_hand='R'):
    """Separate RNG has no effect on simulation; ignore empirical donor coordinates."""
    rng=np.random.default_rng(seed);rows=[]
    for row in trace.to_dict('records'):
        if not row.get('applied',False):continue
        result=row['pitch_result']
        if result=='ball':
            side=-1 if rng.random()<.5 else 1
            x=side*float(rng.uniform(.95,1.45));z=float(rng.uniform(1.7,3.3))
            placement='Illustrative outside zone'
        elif result in {'called_strike','swinging_strike','foul_tip','foul_bunt'}:
            x=float(rng.uniform(-.55,.55));z=float(rng.uniform(1.7,3.3))
            placement='Illustrative strike position; swinging strikes need not be in the real zone'
        elif result=='hit_by_pitch':
            x=-2. if batter_hand=='R' else 2.;z=2.8;placement='Illustrative HBP near generic batter'
        else:
            x=float(rng.uniform(-.35,.35));z=float(rng.uniform(2.2,2.8));placement='Neutral contact marker; location unspecified'
        rows.append(dict(pitch=int(row['step']),pitch_type=row['pitch_type'],result=result,
            x=x,y=0.,z=z,placement=placement,
            pre_count=f"{int(row['pre_balls'])}-{int(row['pre_strikes'])}",
            post_count=f"{int(row['post_balls'])}-{int(row['post_strikes'])}",
            terminal=row.get('terminal_event')))
    return pd.DataFrame(rows)


def pitch_scene(pitches, *, batter_hand='R', through=None):
    """Rotatable 3D schematic, with numbered endpoints and selected-pitch highlight."""
    import plotly.graph_objects as go
    figure=go.Figure()
    def line(points,color,width=5,name=None):
        p=np.asarray(points)
        figure.add_trace(go.Scatter3d(x=p[:,0],y=p[:,1],z=p[:,2],mode='lines',
            line=dict(color=color,width=width),name=name or '',showlegend=bool(name),hoverinfo='skip'))
    # Home plate, front plane and both batter's boxes (feet, schematic dimensions).
    line([[-.71,0,0],[.71,0,0],[.71,-.7,0],[0,-1.4,0],[-.71,-.7,0],[-.71,0,0]],'#e2e8f0',6,'Home plate')
    for sign in [-1,1]:
        x1,x2=sign*1.1,sign*3.1
        line([[x1,-2,0],[x2,-2,0],[x2,3,0],[x1,3,0],[x1,-2,0]],'#94a3b8',3)
    line([[-.71,0,1.5],[.71,0,1.5],[.71,0,3.5],[-.71,0,3.5],[-.71,0,1.5]],'#fbbf24',5,'Illustrative strike zone')
    side=-1 if batter_hand=='R' else 1
    center=side*2.1
    # Generic 3D body with a spherical head and connected limbs.
    u,v=np.mgrid[0:2*np.pi:18j,0:np.pi:12j]
    figure.add_trace(go.Surface(x=center+.27*np.cos(u)*np.sin(v),y=.2+.27*np.sin(u)*np.sin(v),z=5.2+.32*np.cos(v),
        colorscale=[[0,'#eab794'],[1,'#eab794']],showscale=False,hoverinfo='skip'))
    line([[center,.2,4.6],[center,.2,4.95]],'#eab794',10)
    cap_u,cap_v=np.mgrid[0:2*np.pi:18j,0:np.pi/2:8j]
    figure.add_trace(go.Surface(x=center+.29*np.cos(cap_u)*np.sin(cap_v),
        y=.2+.29*np.sin(cap_u)*np.sin(cap_v),z=5.2+.34*np.cos(cap_v),
        colorscale=[[0,'#1d4ed8'],[1,'#1d4ed8']],showscale=False,hoverinfo='skip'))
    torso=np.array([[center-.3,-.05,4.6],[center+.3,-.05,4.6],[center+.23,-.05,3.1],[center-.23,-.05,3.1],
                    [center-.3,.45,4.6],[center+.3,.45,4.6],[center+.23,.45,3.1],[center-.23,.45,3.1]])
    faces=np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]])
    figure.add_trace(go.Mesh3d(x=torso[:,0],y=torso[:,1],z=torso[:,2],i=faces[:,0],j=faces[:,1],k=faces[:,2],color='#60a5fa',opacity=1,hoverinfo='skip',showlegend=False))
    for leg in [-1,1]:line([[center+leg*.18,.2,3.1],[center+leg*.35,.3,1.6],[center+leg*.5,.5,0]],'#60a5fa',13)
    hands=[center-side*.4,-.05,4.1]
    line([[center-.3,.2,4.5],[center-.5,.0,3.9],hands],'#eab794',9)
    line([[center+.3,.2,4.5],[center+.5,.0,4.0],hands],'#eab794',9)
    line([hands,[center+side*.5,.2,5.9]],'#d6a66a',11,'Generic bat')
    shown=pitches if through is None else pitches.loc[pitches.pitch.le(through)]
    colors={'ball':'#38bdf8','called_strike':'#fbbf24','swinging_strike':'#fb7185','foul':'#c4b5fd','foul_tip':'#c4b5fd','foul_bunt':'#c4b5fd','in_play':'#4ade80','hit_by_pitch':'#f97316'}
    for row in shown.itertuples():
        selected=through is not None and row.pitch==through
        figure.add_trace(go.Scatter3d(x=[row.x],y=[row.y],z=[row.z],mode='markers+text',text=[str(row.pitch)],
            textposition='top center',textfont=dict(size=16,color='#f8fafc'),
            marker=dict(size=10 if selected else 7,color=colors.get(row.result,'white'),symbol='diamond' if row.result in {'in_play','foul'} else 'circle'),
            name=f'{row.pitch}: {row.pitch_type} · {row.result}',
            hovertemplate=f'Pitch {row.pitch}: {row.pitch_type}<br>{row.result}<br>Count: {row.pre_count}<br>{row.placement}<extra></extra>'))
    figure.update_layout(height=600,margin=dict(l=0,r=0,t=15,b=0),paper_bgcolor='#0f172a',font_color='#e2e8f0',
        scene=dict(bgcolor='#0f172a',xaxis=dict(title='Illustrative horizontal position',range=[-3.5,3.5]),
            yaxis=dict(title='Depth',range=[-2.5,3.5]),zaxis=dict(title='Illustrative height',range=[0,6.5]),
            aspectmode='data',camera=dict(eye=dict(x=.5,y=2.5,z=.7))),uirevision='schematic-camera')
    return figure
