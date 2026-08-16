# Architecture

```text
Local CSV Data
     │
     ├── Training observations
     └── Community zone registry
             │
             ▼
       Pandas / NumPy
             │
             ▼
   StandardScaler + RandomForest
             │
             ▼
      Risk Probability
             │
       ┌─────┼─────┐
       ▼     ▼     ▼
   0–100   Risk    Action
    Score  Band    Queue
       │
       ▼
 Streamlit Dashboard
       │
 ┌─────┼──────────────┐
 ▼     ▼       ▼      ▼
Situation Zone    Risk  Response
Room      Registry Investigator Planner
```

All processing is local. External APIs and cloud databases are not required.
