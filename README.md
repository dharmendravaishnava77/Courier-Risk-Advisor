# Courier Allocation Risk Advisor

A Streamlit app that, before a consignment is handed over, estimates the chance it will be late against its promised TAT,
names the likely reasons, and suggests one of: **Keep** the proposed courier, **Keep with precaution**,
**Switch** to another courier, or **Escalate** (high risk with every courier).

The model is trained on synthetic data: courier names, hub codes, pincodes and city codes are coded, not real.

## Inputs

| Input | Required |
|---|---|
| Origin hub | yes (dropdown) |
| Consignee pincode | yes (dropdown, or type any 6-digit pincode) |
| Planned manifestation date and time | yes |
| Proposed courier | yes (dropdown) |
| Order creation date and time | optional |
| Chargeable weight (kg) | optional |

**Single consignment:** pick the inputs and press *Get suggestion*.
**Bulk upload:** download the CSV template inside the app, fill one row per consignment, upload. Rows that cannot be scored
are listed by row number and skipped. `sample_bulk.csv` is a 500-row test file with a few deliberately bad rows.

**Risk level:** one threshold in Settings (default 40%). At or above = High, below = Low.

## Files

| File | What it is |
|---|---|
| app.py | The Streamlit app |
| engine.py | Risk model: learns from the consignment history, scores couriers |
| advisor.py | Turns scores into reasons, precautions and the final suggestion |
| model.pkl | Trained model (plain Python objects, loads with any numpy / pandas version) |
| train.py | Retrains model.pkl from a history CSV with the same 45 columns |
| requirements.txt | Python packages |
| .streamlit/config.toml | App settings (theme, upload size) |
| sample_bulk.csv | Test file for bulk upload |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Retrain

```
python train.py path/to/history.csv
```
