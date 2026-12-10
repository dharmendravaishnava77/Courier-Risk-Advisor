"""Courier Allocation Risk Advisor.
Run locally:  streamlit run app.py"""
import os, re, datetime as dt
import numpy as np, pandas as pd, streamlit as st
from engine import RiskModel
from advisor import advise, capacity_guard, DEFAULTS, pct

HERE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title='Courier Allocation Risk Advisor', page_icon='🚚', layout='wide')


@st.cache_resource
def get_model():
    return RiskModel.load(os.path.join(HERE, 'model.pkl'))


M = get_model()
L = M.L

REQ = ['Origin hub', 'Consignee pincode', 'Planned manifestation date and time', 'Proposed courier']
OPT = ['Order creation date and time', 'Chargeable weight (kg)']
COLOR = {'Low': '#2e7d32', 'High': '#c62828'}

# ---------------------------------------------------------------- sidebar settings
with st.sidebar:
    st.header('Settings')
    high = st.slider('High risk above (%)', 5, 90, int(DEFAULTS['high'] * 100),
                     help='Late risk at or above this value is High; below it is Low.') / 100
    st.caption(f'Below {int(high * 100)}% = Low risk · {int(high * 100)}% and above = High risk')
    min_cn = st.number_input('Minimum past CNs on a pincode before another courier can be suggested', 1, 200, DEFAULTS['min_cn'])
    gap = st.slider('Suggest a switch only if the other courier is lower by at least (percentage points)', 1, 30,
                    int(DEFAULTS['gap_pp'] * 100)) / 100
    cap = st.slider('Bulk upload: most extra CNs one courier can receive (% of its own CNs in the file)', 0, 100,
                    int(DEFAULTS['cap_share'] * 100)) / 100
    st.divider()
    st.subheader('Holiday calendar')
    st.caption('No pickups or first attempts on these dates. Edit, then press Apply.')
    hol_df = st.data_editor(pd.DataFrame({'Date': pd.to_datetime(list(M.holidays.keys())).date, 'Name': list(M.holidays.values())}),
                            num_rows='dynamic', key='hol')
    if st.button('Apply holidays'):
        M.holidays = {str(pd.Timestamp(d).date()): n for d, n in zip(hol_df.Date, hol_df.Name) if pd.notna(d)}
        st.success('Holiday calendar applied.')
    st.divider()
    st.caption(f"History used: {L['period'][0]} to {L['period'][1]}.")

CFG = dict(high=high, min_cn=int(min_cn), gap_pp=gap, cap_share=cap)

st.title('🚚 Courier Allocation Risk Advisor')
st.caption('Estimates the chance a consignment will be late against its promised TAT, names the likely reasons, '
           'and suggests whether to keep the proposed courier, keep it with a precaution, or switch.')


def run(inp):
    X = M.expand(inp, min_cn=CFG['min_cn'])
    S = M.score(X)
    return advise(M, S, CFG), S


def risk_badge(b, p):
    return (f"<span style='background:{COLOR[b]};color:white;padding:4px 10px;border-radius:6px;font-weight:600'>"
            f"{b} risk: {pct(p)}</span>")


def clean_pin(x):
    """Accepts '400123', '400123  (CTY-001)', 400123.0 and returns '400123'."""
    m = re.search(r'\d{6}', str(x))
    return m.group(0) if m else str(x).strip()


tab1, tab2, tab3 = st.tabs(['Single consignment', 'Bulk upload (CSV)', 'How it works'])

# ---------------------------------------------------------------- single
with tab1:
    c1, c2 = st.columns(2)
    hub = c1.selectbox('Origin hub *', L['hubs'], index=0)
    pin_raw = c2.selectbox('Consignee pincode * (pick from the list or type a 6-digit pincode)', L['pins'],
                           index=0,
                           format_func=lambda p: f"{p}  ({L['pin_city'][p]})" if p in L['pin_city'] else str(p),
                           accept_new_options=True)
    c3, c4, c5 = st.columns(3)
    md = c3.date_input('Planned manifestation date *', dt.date.today())
    mt = c4.time_input('Planned manifestation time *', dt.time(15, 0), step=dt.timedelta(minutes=15))
    cr = c5.selectbox('Proposed courier *', L['couriers'])
    with st.expander('Optional inputs'):
        o1, o2, o3 = st.columns(3)
        use_crt = o1.checkbox('I know the order creation time')
        cd = o2.date_input('Order creation date', dt.date.today(), disabled=not use_crt)
        ct = o3.time_input('Order creation time', dt.time(11, 0), disabled=not use_crt, step=dt.timedelta(minutes=15))
        wt = st.number_input('Chargeable weight (kg), 0 = not known', 0.0, 5000.0, 0.0, step=0.5)

    if st.button('Get suggestion', type='primary'):
        pin = clean_pin(pin_raw)
        if not re.fullmatch(r'\d{6}', pin):
            st.error(f"'{pin_raw}' is not a 6-digit pincode.")
            st.stop()
        if pin not in L['pin_city']:
            st.warning(f'Pincode {pin} has no delivery history, so its city is unknown. The estimate uses courier and hub averages only.')
        inp = pd.DataFrame([dict(Orig=hub, Pin=pin, Man=pd.Timestamp(dt.datetime.combine(md, mt)), Proposed=cr,
                                 Crt=pd.Timestamp(dt.datetime.combine(cd, ct)) if use_crt else pd.NaT,
                                 Wt=wt if wt > 0 else np.nan)])
        A, S = run(inp)
        a = A.iloc[0]
        st.markdown(f"### {a.Suggestion}")
        st.markdown(risk_badge(a.Risk_band, a.Risk_overall) +
                    f" &nbsp; with **{a.Courier_proposed}** &nbsp;·&nbsp; Confidence: **{a.Confidence}**", unsafe_allow_html=True)
        st.write(a.Why)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Chance of late pickup', pct(a.Risk_pickup))
        m2.metric('Chance of late delivery (after pickup)', pct(a.Risk_delivery))
        m3.metric('Promised TAT (looked up)', f"{a.TAT_days} days")
        m4.metric('City', a.City)
        st.subheader('Likely reasons and precautions')
        if not a._reasons:
            st.write('No specific risk driver found.')
        for stage, wgt, why, fix, fixable in a._reasons[:5]:
            st.markdown(f"**{stage}** — {why}  \n➜ *{fix}*")


# ---------------------------------------------------------------- bulk
def _short(t):
    t = re.sub(r'\(.*?\)', '', t)
    t = re.sub(r'\bHUB-[A-Z]+\d*\b', '<hub>', t)
    t = re.sub(r'\b\d{6}\b', '<pincode>', t)
    t = re.sub(r'\d+(\.\d+)?', '#', t)
    for c in sorted(L['couriers'], key=len, reverse=True):
        t = t.replace(c, '<courier>')
    return re.sub(r'\s+', ' ', t).strip(' ,;:')


TEMPLATE = pd.DataFrame([{'Origin hub': L['hubs'][0], 'Consignee pincode': L['pins'][0],
                          'Planned manifestation date and time': (dt.date.today() + dt.timedelta(days=1)).strftime('%Y-%m-%d') + ' 17:30',
                          'Proposed courier': L['couriers'][0],
                          'Order creation date and time': dt.date.today().strftime('%Y-%m-%d') + ' 11:00', 'Chargeable weight (kg)': 0.4}])

with tab2:
    st.write('Upload a CSV with one row per consignment. Required columns: ' + ', '.join(REQ) +
             '. Optional: ' + ', '.join(OPT) + ' (can be blank). Dates as YYYY-MM-DD HH:MM.')
    st.download_button('Download CSV template', TEMPLATE.to_csv(index=False).encode(), 'courier_risk_template.csv', 'text/csv')
    up = st.file_uploader('Upload consignments CSV', type=['csv'])
    if up is not None:
        raw = pd.read_csv(up, dtype=str).fillna('')
        raw.columns = [c.strip() for c in raw.columns]
        miss = [c for c in REQ if c not in raw.columns]
        if miss:
            st.error('Missing columns: ' + ', '.join(miss))
            st.stop()
        for c in OPT:
            if c not in raw.columns:
                raw[c] = ''
        raw['Consignee pincode'] = raw['Consignee pincode'].map(clean_pin)
        man = pd.to_datetime(raw['Planned manifestation date and time'], errors='coerce')
        crt = pd.to_datetime(raw['Order creation date and time'], errors='coerce')
        wt = pd.to_numeric(raw['Chargeable weight (kg)'], errors='coerce')
        errs, ok = [], []
        for i, r in raw.iterrows():
            hard, soft = [], []
            if r['Origin hub'] not in L['hubs']:
                hard.append(f"unknown hub '{r['Origin hub']}'")
            if not re.fullmatch(r'\d{6}', r['Consignee pincode']):
                hard.append(f"pincode '{r['Consignee pincode']}' is not 6 digits")
            elif r['Consignee pincode'] not in L['pin_city']:
                soft.append(f"pincode {r['Consignee pincode']} has no history (courier and hub averages used)")
            if r['Proposed courier'] not in L['couriers']:
                hard.append(f"unknown courier '{r['Proposed courier']}'")
            if pd.isna(man[i]):
                hard.append('manifestation date/time missing or not readable')
            if r['Order creation date and time'] and pd.isna(crt[i]):
                soft.append('creation date/time not readable (ignored)')
            if hard:
                errs.append((i + 2, 'Skipped', '; '.join(hard + soft)))
            else:
                ok.append(i)
                if soft:
                    errs.append((i + 2, 'Scored', '; '.join(soft)))
        if errs:
            with st.expander(f'{len(errs)} row(s) with notes (row number as in Excel, header = row 1)', expanded=True):
                st.dataframe(pd.DataFrame(errs, columns=['Row', 'Status', 'Note']), hide_index=True, width='stretch')
        if ok:
            inp = pd.DataFrame({'Orig': raw.loc[ok, 'Origin hub'].values, 'Pin': raw.loc[ok, 'Consignee pincode'].values,
                                'Man': man[ok].values, 'Proposed': raw.loc[ok, 'Proposed courier'].values,
                                'Crt': crt[ok].values, 'Wt': wt[ok].values})
            exp_pick = inp.Man.dt.normalize() + pd.to_timedelta((inp.Man.dt.hour * 60 + inp.Man.dt.minute > 16 * 60).astype(int), unit='D')
            cnt = inp.groupby([inp.Proposed, inp.Orig, exp_pick]).Orig.transform('size')
            med = np.array([L['hub_med'].get((c, h), np.nan) for c, h in zip(inp.Proposed, inp.Orig)])
            use_load = st.checkbox('This file is the full day volume of each hub (heavy days raise pickup risk)', value=False)
            inp['load_ratio'] = np.where(use_load & ~np.isnan(med), cnt / np.nan_to_num(med, nan=1), 1.0)
            with st.spinner(f'Scoring {len(inp):,} consignments...'):
                A, S = run(inp)
                A = capacity_guard(A, S, CFG)
            A.insert(0, 'Input row', [ok[i] + 2 for i in A.row])
            k1, k2, k3, k4 = st.columns(4)
            k1.metric('Consignments scored', f"{len(A):,}")
            k2.metric('High risk', f"{(A.Risk_band == 'High').sum():,}")
            k3.metric('Switch suggested', f"{A.Suggestion.str.startswith('Switch').sum():,}")
            k4.metric('Average late risk', pct(A.Risk_overall.mean()))
            s1, s2 = st.columns(2)
            s1.write('**Suggestions**')
            s1.dataframe(A.Suggestion.str.replace(r' \(or switch.*', '', regex=True).value_counts().rename('CNs'), width='stretch')
            rs = A['_reasons'].map(lambda x: [f"{a}: {_short(b)}" for a, _, b, _, _ in x[:3]]).explode().dropna()
            s2.write('**Most common reasons**')
            s2.dataframe(rs.value_counts().head(8).rename('CNs'), width='stretch')
            show = A[['Input row', 'Courier_proposed', 'Origin_hub', 'Pincode', 'City', 'TAT_days', 'Risk_overall', 'Risk_band',
                      'Suggestion', 'Confidence', 'Reasons', 'Precautions', 'Why']]
            sh = show.copy()
            sh['Risk_overall'] = (sh.Risk_overall * 100).round(0)
            st.dataframe(sh, hide_index=True, width='stretch', height=420,
                         column_config={'Risk_overall': st.column_config.NumberColumn('Late risk', format='%d%%')})
            out = show.copy()
            out['Risk_overall'] = out.Risk_overall.round(3)
            st.download_button('Download results (CSV)', out.to_csv(index=False).encode(), 'courier_risk_results.csv', 'text/csv')

# ---------------------------------------------------------------- how it works
with tab3:
    st.markdown(f"""
**History.** The model learns from CN-level delivery history ({L['period'][0]} to {L['period'][1]}). Recent weeks count more
(a week three weeks old counts half). Courier, hub and pincode ratings use normal days only; holidays are a separate factor.

**What is estimated** for the proposed courier:
1. *Late pickup*: picked up after the due date (manifested by 4 PM = same day, otherwise next day).
2. *Late delivery*: first attempt later than pickup date + promised TAT.
3. *Late risk*: first attempt later than manifestation date + promised TAT. This sets the risk level and the suggestion.

**Risk level.** One threshold in Settings: at or above it is High, below it is Low.

**Factors** (only what is known when you allocate): courier x hub pickup record, courier x weekday, courier x hub x weekday,
4 PM cut-off, holiday on the pickup day, the day's load at the hub (bulk upload), courier x pincode and city record,
courier x destination hub, promised TAT, the weekday the TAT ends, weight band, cross-zone lane, holiday inside the delivery window.
Small groups fall back to wider averages (pincode → city → courier).

**Internal (shipper) risk** (late manifestation at the hub, or an order already past its due date) is shown as a reason and
precaution but is not counted in the courier's risk.

**Suggestions.** *Keep* · *Keep with precaution* (main cause can be fixed in advance) · *Switch* (another courier serving
the pincode, with enough history, is lower by at least the gap in Settings and by 30%) · *Escalate* (high with every courier).
In bulk upload, switches into one courier are capped at the share set in Settings.
""")
