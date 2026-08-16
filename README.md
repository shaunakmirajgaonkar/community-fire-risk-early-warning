# 🔥 Community Fire-Risk Early Warning System

A privacy-conscious, local-first fire-risk intelligence platform for screening community zones that may warrant additional fire-safety assessment using transparent building, electrical, weather, hydrant, road-access, vegetation, and historical-incident signals.

## Key capabilities

- 0–100 explainable fire-risk score
- Low / Moderate / High / Critical classification
- Building-density analysis
- Electrical-complaint analysis
- Temperature and wind exposure analysis
- Recent rainfall analysis
- Hydrant distance and operational-status analysis
- Past-incident analysis
- Road-access analysis
- Vegetation-dryness analysis
- Community zone profiles
- Factor-level risk interpretation
- Priority zone identification
- Human-review response planning
- Local CSV registration and scored export
- Interactive Plotly analytics
- Local Random Forest model
- Synthetic fire-risk datasets for testing and demonstration
- Automated model validation
- Input validation and data-quality controls
- Privacy-conscious zone identifiers
- 100% local processing without external APIs

## Important safety and interpretation note

A higher risk score is not proof that a fire will occur, and a lower score is not proof that a zone is safe. The score identifies zones that may deserve additional fire-safety review, electrical inspection, hydrant verification, access assessment, incident investigation, or operational monitoring.

This system is decision-support infrastructure, not a replacement for fire departments, emergency services, fire-safety professionals, electrical inspectors, municipal authorities, building-code inspectors, or applicable regulatory processes. It does not dispatch emergency services automatically and does not establish legal responsibility.

## Dashboard

### Situation Room
Provides a high-level community risk landscape, risk distribution, and priority-zone queue.

### Zone Registry
Filters and reviews the locally stored community-zone population.

### Risk Investigator
Shows factor-level signal positions and human-readable interpretations for a selected zone.

### Response Planner
Converts screening output into a human-review priority queue and suggested operating rules.

### Data Lab
Supports local CSV replacement and model validation.

## Technology

Python • Streamlit • Pandas • NumPy • scikit-learn • Plotly • Random Forest • Fire-Risk Analytics • Weather Analytics • Infrastructure Analytics • Risk Analytics • Explainable Scoring • Operational Analytics • CSV Processing • Local-First Computing • CivicTech • Responsible AI

## Local-first architecture

The application does not require cloud databases, online maps, or external APIs. Demonstration data is synthetic. Real deployments can use appropriately anonymized local datasets.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

Open `http://localhost:8501`.

## Data

### Training CSV

Required fields:

```text
building_density_pct
electrical_complaints_30d
temperature_c
wind_speed_kmh
rainfall_mm_7d
hydrant_distance_m
hydrant_operational_pct
past_incidents_12m
road_access_score
vegetation_dryness_pct
high_risk_label
```

### Zone registry CSV

Required fields:

```text
zone_id
zone_name
ward
x
y
building_density_pct
electrical_complaints_30d
temperature_c
wind_speed_kmh
rainfall_mm_7d
hydrant_distance_m
hydrant_operational_pct
past_incidents_12m
road_access_score
vegetation_dryness_pct
```

## License

MIT License.
