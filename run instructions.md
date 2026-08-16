# Run Instructions

## macOS / Linux

```bash
cd ~/Downloads
unzip Community_Fire_Risk_Early_Warning_GitHub_Ready.zip
cd community-fire-risk-early-warning-github

python3 -m venv .venv
source .venv/bin/activate

python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt

python3 -m streamlit run app.py
```

Open:

`http://localhost:8501`

## Stop

Press `Ctrl + C`.

## Replace datasets

Use the Data Lab page to upload:
- a training CSV containing the required model fields plus `high_risk_label`
- a zone registry CSV containing the required model fields plus `zone_id`, `zone_name`, `ward`, `x`, and `y`

Restart Streamlit after replacing datasets so cached data and the model reload.
