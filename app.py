
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from pathlib import Path

st.set_page_config(
    page_title="Community Fire-Risk Early Warning",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
:root{--ink:#18212b;--muted:#657386;--line:#e6ebf0;--bg:#f5f7fa;--card:#fff;--accent:#c2410c;--soft:#fff1eb;--blue:#2563a9;--green:#157347}
.stApp{background:var(--bg);color:var(--ink)}
.block-container{max-width:1500px;padding-top:1.2rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:var(--ink)!important}
h1,h2,h3,h4{color:var(--ink)!important}
.hero{background:linear-gradient(135deg,#fff 0%,#fff5ef 52%,#f0f6ff 100%);border:1px solid var(--line);border-radius:24px;padding:28px 32px;box-shadow:0 12px 32px rgba(20,30,40,.05)}
.hero-title{font-size:2rem;font-weight:850;letter-spacing:-.035em}
.hero-sub{color:var(--muted);font-size:1rem;margin-top:7px;max-width:950px}
.badge{display:inline-block;border-radius:999px;padding:5px 10px;font-size:.74rem;font-weight:800;margin:12px 5px 0 0}
.orange{background:#fff0e8;color:#a83b08}.blue{background:#edf5ff;color:#245e9c}.green{background:#eaf7f0;color:#157347}
.card{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:18px 20px;box-shadow:0 6px 22px rgba(20,30,40,.035)}
.metric-label{color:var(--muted);font-size:.76rem;font-weight:800;text-transform:uppercase;letter-spacing:.06em}
.metric-value{font-size:1.9rem;font-weight:850;margin-top:4px}
.metric-note{color:var(--muted);font-size:.78rem}
.section{font-size:1.15rem;font-weight:850;margin:18px 0 12px}
.queue{display:flex;justify-content:space-between;align-items:center;padding:12px 0;border-bottom:1px solid var(--line)}
.queue:last-child{border-bottom:0}
.pill{padding:5px 10px;border-radius:999px;font-weight:800;font-size:.76rem}
.footer{color:#7b8794;text-align:center;font-size:.75rem;padding:28px}
</style>
""", unsafe_allow_html=True)

DATA = Path(__file__).parent/"data"
DATA.mkdir(exist_ok=True)

FEATURES=[
    "building_density_pct","electrical_complaints_30d","temperature_c",
    "wind_speed_kmh","rainfall_mm_7d","hydrant_distance_m",
    "hydrant_operational_pct","past_incidents_12m","road_access_score",
    "vegetation_dryness_pct"
]

def synthetic_training(n=1000, seed=42):
    rng=np.random.default_rng(seed)
    d=pd.DataFrame({
        "building_density_pct":rng.normal(62,18,n).clip(10,98),
        "electrical_complaints_30d":rng.poisson(3,n).clip(0,18),
        "temperature_c":rng.normal(29,5,n).clip(15,45),
        "wind_speed_kmh":rng.normal(18,8,n).clip(2,55),
        "rainfall_mm_7d":rng.gamma(2.0,18,n).clip(0,180),
        "hydrant_distance_m":rng.gamma(2.3,35,n).clip(2,220),
        "hydrant_operational_pct":rng.normal(88,12,n).clip(20,100),
        "past_incidents_12m":rng.poisson(1.5,n).clip(0,12),
        "road_access_score":rng.normal(72,16,n).clip(10,100),
        "vegetation_dryness_pct":rng.normal(55,20,n).clip(5,100)
    })
    logit=(
        .045*(d.building_density_pct-55)
        +.16*d.electrical_complaints_30d
        +.12*(d.temperature_c-27)
        +.035*(d.wind_speed_kmh-15)
        -.018*d.rainfall_mm_7d
        +.012*(d.hydrant_distance_m-30)
        -.035*(d.hydrant_operational_pct-80)
        +.32*d.past_incidents_12m
        -.025*(d.road_access_score-60)
        +.025*(d.vegetation_dryness_pct-50)
    )
    p=1/(1+np.exp(-logit))
    d["high_risk_label"]=(rng.random(n)<p).astype(int)
    return d

def train(df):
    m=Pipeline([
        ("scale",StandardScaler()),
        ("rf",RandomForestClassifier(
            n_estimators=280,max_depth=9,min_samples_leaf=3,
            class_weight="balanced",random_state=42
        ))
    ])
    m.fit(df[FEATURES],df.high_risk_label)
    return m

def band(p):
    if p>=.80:return "Critical"
    if p>=.60:return "High"
    if p>=.35:return "Moderate"
    return "Low"

def action(b):
    return {
        "Critical":"Immediate assessment",
        "High":"Priority inspection",
        "Moderate":"Enhanced monitoring",
        "Low":"Routine monitoring"
    }[b]

train_path=DATA/"training_data.csv"
reg_path=DATA/"zone_registry.csv"
if train_path.exists(): training=pd.read_csv(train_path)
else:
    training=synthetic_training()
    training.to_csv(train_path,index=False)

if reg_path.exists(): registry=pd.read_csv(reg_path)
else:
    rng=np.random.default_rng(8)
    registry=synthetic_training(60,8).drop(columns=["high_risk_label"])
    registry.insert(0,"zone_id",[f"FRZ-{1001+i}" for i in range(len(registry))])
    registry.insert(1,"zone_name",[f"Community Zone {i+1:02d}" for i in range(len(registry))])
    registry.insert(2,"ward",rng.choice(["Ward A","Ward B","Ward C","Ward D","Ward E"],len(registry)))
    registry.insert(3,"x",rng.uniform(0,100,len(registry)).round(2))
    registry.insert(4,"y",rng.uniform(0,100,len(registry)).round(2))
    registry.to_csv(reg_path,index=False)

missing=[x for x in FEATURES+["high_risk_label"] if x not in training.columns]
missing2=[x for x in FEATURES+["zone_id","zone_name","ward","x","y"] if x not in registry.columns]
if missing or missing2:
    st.error("Missing required columns. Check Data Lab.")
    st.stop()

model=train(training)
registry["risk_probability"]=model.predict_proba(registry[FEATURES])[:,1]
registry["risk_score"]=(registry.risk_probability*100).round().astype(int)
registry["risk_band"]=registry.risk_probability.apply(band)
registry["recommended_action"]=registry.risk_band.apply(action)

st.sidebar.markdown("## 🔥 FireWatch Local")
st.sidebar.caption("Community fire-risk intelligence")
st.sidebar.divider()
page=st.sidebar.radio("Workspace",["Situation Room","Zone Registry","Risk Investigator","Response Planner","Data Lab"],label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.markdown('<span class="badge green">LOCAL-FIRST</span><span class="badge blue">NO EXTERNAL API</span>',unsafe_allow_html=True)
st.sidebar.caption("Python • Pandas • scikit-learn • Plotly")

st.markdown("""
<div class="hero">
<div class="hero-title">🔥 Community Fire-Risk Early Warning</div>
<div class="hero-sub">Local-first screening of community zones using building density, electrical complaints, weather exposure, hydrant access, road access, vegetation dryness, and past incidents.</div>
<span class="badge orange">RISK SCREENING</span>
<span class="badge blue">EXPLAINABLE</span>
<span class="badge green">LOCAL PROCESSING</span>
</div>
""",unsafe_allow_html=True)

if page=="Situation Room":
    total=len(registry); critical=(registry.risk_band=="Critical").sum(); high=(registry.risk_band=="High").sum()
    moderate=(registry.risk_band=="Moderate").sum(); avg=registry.risk_score.mean()
    c=st.columns(5)
    vals=[("Monitored zones",total,"Local registry"),("Average risk",f"{avg:.0f}/100","Screening score"),("Critical",critical,"Immediate assessment"),("High",high,"Priority inspection"),("Elevated zones",critical+high+moderate,"Requires review")]
    for col,(a,b,d) in zip(c,vals):
        with col: st.markdown(f'<div class="card"><div class="metric-label">{a}</div><div class="metric-value">{b}</div><div class="metric-note">{d}</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="section">Community risk landscape</div>',unsafe_allow_html=True)
    left,right=st.columns([1.5,1])
    with left:
        fig=px.scatter(registry,x="x",y="y",size="risk_score",color="risk_band",
                       hover_name="zone_name",hover_data=["ward","risk_score","recommended_action"],
                       category_orders={"risk_band":["Critical","High","Moderate","Low"]},
                       labels={"x":"Local grid X","y":"Local grid Y"})
        fig.update_layout(height=460,margin=dict(l=10,r=10,t=10,b=10),paper_bgcolor="white",plot_bgcolor="#f8fafc")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown('<div class="section">Priority zones</div>',unsafe_allow_html=True)
        for _,r in registry.sort_values("risk_probability",ascending=False).head(8).iterrows():
            col={"Critical":"#b42318","High":"#b45309","Moderate":"#9a6700","Low":"#157347"}[r.risk_band]
            st.markdown(f'<div class="queue"><div><b>{r.zone_id} · {r.zone_name}</b><br><span style="color:#657386">{r.ward} • {r.recommended_action}</span></div><span class="pill" style="background:{col}18;color:{col}">{r.risk_score}/100</span></div>',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    with a:
        fig=px.histogram(registry,x="building_density_pct",nbins=16,title="Building density")
        fig.update_layout(height=260,paper_bgcolor="white")
        st.plotly_chart(fig,use_container_width=True)
    with b:
        fig=px.scatter(registry,x="electrical_complaints_30d",y="risk_score",color="risk_band",title="Electrical complaints vs risk")
        fig.update_layout(height=260,paper_bgcolor="white")
        st.plotly_chart(fig,use_container_width=True)
    with c:
        counts=registry.risk_band.value_counts().reindex(["Critical","High","Moderate","Low"]).fillna(0).reset_index()
        counts.columns=["Risk","Zones"]
        fig=px.bar(counts,x="Risk",y="Zones",title="Risk distribution")
        fig.update_layout(height=260,paper_bgcolor="white")
        st.plotly_chart(fig,use_container_width=True)

elif page=="Zone Registry":
    st.markdown("### Zone registry")
    f=st.columns(4)
    with f[0]: wards=st.multiselect("Ward",sorted(registry.ward.unique()))
    with f[1]: risks=st.multiselect("Risk",["Critical","High","Moderate","Low"])
    with f[2]: minscore=st.slider("Minimum risk score",0,100,0)
    with f[3]: maxscore=st.slider("Maximum risk score",0,100,100)
    v=registry.copy()
    if wards:v=v[v.ward.isin(wards)]
    if risks:v=v[v.risk_band.isin(risks)]
    v=v[(v.risk_score>=minscore)&(v.risk_score<=maxscore)]
    cols=["zone_id","zone_name","ward","risk_score","risk_band","recommended_action","building_density_pct","electrical_complaints_30d","temperature_c","wind_speed_kmh","hydrant_distance_m","past_incidents_12m"]
    st.dataframe(v[cols].sort_values("risk_score",ascending=False),use_container_width=True,hide_index=True,
                 column_config={"risk_score":st.column_config.ProgressColumn("Risk",min_value=0,max_value=100,format="%d")})
    st.download_button("Export scored zone registry",v.to_csv(index=False).encode(),file_name="fire_risk_scored_zones.csv",mime="text/csv")

elif page=="Risk Investigator":
    st.markdown("### Risk investigator")
    zone=st.selectbox("Select community zone",registry.zone_id.tolist())
    r=registry[registry.zone_id==zone].iloc[0]
    a,b,c=st.columns(3); a.metric("Risk score",f"{r.risk_score}/100"); b.metric("Risk band",r.risk_band); c.metric("Recommended action",r.recommended_action)
    left,right=st.columns([1,1])
    with left:
        mins=training[FEATURES].min(); maxs=training[FEATURES].max()
        norm=((r[FEATURES]-mins)/(maxs-mins+1e-9)*100).clip(0,100)
        labels=[x.replace("_"," ").title() for x in FEATURES]
        fig=go.Figure(go.Bar(x=norm.values,y=labels,orientation="h",text=[f"{x:.0f}" for x in norm.values],textposition="outside"))
        fig.update_layout(height=500,xaxis=dict(range=[0,110],title="Relative signal position"),yaxis=dict(autorange="reversed"),paper_bgcolor="white",plot_bgcolor="#f8fafc",margin=dict(l=10,r=35,t=20,b=20))
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("#### Signal interpretation")
        checks=[
            ("Building density","High exposure" if r.building_density_pct>=75 else "Moderate / lower density"),
            ("Electrical complaints","Elevated complaint signal" if r.electrical_complaints_30d>=6 else "No elevated complaint flag"),
            ("Weather","Heat / wind exposure elevated" if r.temperature_c>=35 or r.wind_speed_kmh>=30 else "No extreme weather flag"),
            ("Hydrant access","Access concern" if r.hydrant_distance_m>=100 or r.hydrant_operational_pct<70 else "Hydrant access comparatively favorable"),
            ("Past incidents","Recurring incident signal" if r.past_incidents_12m>=4 else "No strong recurring-incident flag"),
            ("Road access","Access concern" if r.road_access_score<50 else "Road access comparatively favorable"),
            ("Dry vegetation","Dryness elevated" if r.vegetation_dryness_pct>=75 else "No elevated dryness flag")
        ]
        for label,text in checks:
            st.markdown(f'<div class="card" style="margin-bottom:10px"><b>{label}</b><br><span style="color:#657386">{text}</span></div>',unsafe_allow_html=True)

elif page=="Response Planner":
    st.markdown("### Response planner")
    st.caption("A screening-based queue for human review. It does not dispatch emergency services automatically.")
    critical=registry[registry.risk_probability>=.80].copy()
    high=registry[(registry.risk_probability>=.60)&(registry.risk_probability<.80)].copy()
    moderate=registry[(registry.risk_probability>=.35)&(registry.risk_probability<.60)].copy()
    a,b,c=st.columns(3); a.metric("Critical review",len(critical)); b.metric("High priority",len(high)); c.metric("Moderate review",len(moderate))
    st.markdown("#### Suggested operating rules")
    st.table(pd.DataFrame([
        ("Critical","80–100","Immediate human assessment; verify hydrant/access and active risk signals."),
        ("High","60–79","Priority inspection; verify electrical, access, weather, and incident signals."),
        ("Moderate","35–59","Enhanced monitoring and local verification."),
        ("Low","0–34","Routine monitoring.")
    ],columns=["Level","Score","Suggested workflow"]))
    st.markdown("#### Priority queue")
    st.dataframe(registry.sort_values("risk_score",ascending=False)[["zone_id","zone_name","ward","risk_score","risk_band","recommended_action","hydrant_distance_m","electrical_complaints_30d","past_incidents_12m"]],use_container_width=True,hide_index=True)

else:
    st.markdown("### Data Lab")
    st.caption("Use local CSV files to replace the sample datasets.")
    st.markdown("#### Training CSV required columns")
    st.code(", ".join(FEATURES+["high_risk_label"]))
    st.markdown("#### Registry CSV required columns")
    st.code(", ".join(FEATURES+["zone_id","zone_name","ward","x","y"]))
    u1=st.file_uploader("Optional: replace local training dataset",type=["csv"],key="train")
    if u1:
        d=pd.read_csv(u1); miss=[x for x in FEATURES+["high_risk_label"] if x not in d.columns]
        if miss: st.error("Missing: "+", ".join(miss))
        else:
            d.to_csv(train_path,index=False); st.success("Training dataset saved locally. Restart Streamlit to reload the model.")
    u2=st.file_uploader("Optional: replace local zone registry",type=["csv"],key="reg")
    if u2:
        d=pd.read_csv(u2); miss=[x for x in FEATURES+["zone_id","zone_name","ward","x","y"] if x not in d.columns]
        if miss: st.error("Missing: "+", ".join(miss))
        else:
            d.to_csv(reg_path,index=False); st.success("Zone registry saved locally. Restart Streamlit to reload the registry.")
    pred=model.predict(training[FEATURES]); acc=accuracy_score(training.high_risk_label,pred)
    st.metric("Training-set accuracy",f"{acc*100:.1f}%")
    st.dataframe(pd.DataFrame(classification_report(training.high_risk_label,pred,output_dict=True,zero_division=0)).T.round(3),use_container_width=True)
    st.info("This application is an early-warning screening tool. It does not establish that a fire will occur, determine legal responsibility, or replace emergency response, fire-code inspection, or professional risk assessment.")

st.markdown('<div class="footer">Community Fire-Risk Early Warning • 100% local Python processing • No external APIs • Decision-support screening only</div>',unsafe_allow_html=True)
