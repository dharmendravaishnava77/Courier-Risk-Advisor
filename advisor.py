"""Turns scores into reasons, precautions and a final suggestion."""
import numpy as np, pandas as pd
from engine import logit, WD

DAYNAME=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
DEFAULTS=dict(high=0.40,min_cn=10,gap_pp=0.08,gap_rel=0.30,conf_hi=50,min_reason=0.15,cap_share=0.20,int_hi=0.20)

def pct(x): return f"{100*x:.0f}%"

def reasons(M,r):
    """List of (stage, weight, reason, precaution, fixable) for one scored row r (Series)."""
    out=[]; bP=M.bP; bD=M.bD; c=r.Cr
    # ---- pickup stage
    pc=[bP[1]*(logit(r.r_p_hub)-logit(r.r_p_cr)), bP[2]*(logit(r.r_p_wd)-logit(r.r_p_cr)), bP[3]*(logit(r.r_p_hubwd)-logit(r.r_p_hub)),
        bP[4]*(logit(r.r_p_hubcut)-logit(r.r_p_hub)), bP[5]*(logit(r.r_p_hwc)-logit(r.r_p_hubwd)), bP[6]*r.hol_pick, bP[7]*np.log(r.load_ratio)]
    day=DAYNAME[int(r.pwd)]
    txt=[(f"{c} often misses the due pickup at {r.Orig} ({pct(r.r_p_hub)} of pickups late here vs {pct(r.r_p_cr)} overall)",
          f"Agree a fixed pickup slot with {c} at {r.Orig}; hand over CNs manifested before 4 PM by 3 PM and get same-day lift confirmed.",True),
         (f"Pickup falls due on a {day}; {c}'s pickups due on {day}s are late {pct(r.r_p_wd)} of the time",
          (f"Manifest before Saturday 4 PM, or get {c} to confirm a Sunday pickup in writing." if day=='Sunday' else f"Confirm {day} pickup slot with {c}."),True),
         (f"At {r.Orig}, {c} is weaker on {day}s ({pct(r.r_p_hubwd)} late pickups)",
          f"Raise the {day} slot at {r.Orig} with {c}, or allocate {day} volume at this hub to the better courier.",True),
         (("Manifested after the 4 PM cut-off" if r.after_cut else "Manifested before the 4 PM cut-off")+f": at {r.Orig}, {c}'s late-pickup rate for this cut-off group is {pct(r.r_p_hubcut)}",
          "Manifest before 4 PM so pickup is due the same day.",True),
         ((f"At {r.Orig}, {c}'s pickups due on {day} after a "+("previous-evening manifest" if r.after_cut else "same-day manifest")+f" are late {pct(r.r_p_hwc)} of the time"),
          ("Manifest the previous day before 4 PM, or confirm the pickup slot with the courier." if not r.after_cut else "Confirm the pickup slot with the courier, or move this handover to the better courier."),True),
         ("Pickup due date is a holiday (no pickups on the holiday)","Manifest a day earlier, or plan for pickup on the next working day and tell the customer.",True),
         (f"Heavy day at {r.Orig}: about {r.load_ratio:.1f} x the usual daily volume for {c}","Book an extra vehicle with the courier or split the handover into two slots.",True)]
    rates=[r.r_p_hub,r.r_p_wd,r.r_p_hubwd,r.r_p_hubcut,r.r_p_hwc,1,1]
    for v,(a,b,f),rt in zip(pc,txt,rates):
        if v>0 and rt>=0.03: out.append(('Pickup (courier)',v*M.bM[1] if False else v,a,b,f))
    # ---- delivery stage
    d0=logit(r.r_d_cr)
    tday=DAYNAME[int(r.twd)]
    dc=[bD[1]*(logit(r.r_d_pin)-d0), bD[2]*(logit(r.r_d_dest)-d0), bD[3]*(logit(r.r_d_tat)-d0), bD[4]*(logit(r.r_d_twd)-d0),
        bD[5]*(logit(r.r_d_hub)-d0), bD[6]*(logit(r.r_d_wb)-d0), bD[7]*(1.0 if r.Lane=='Cross-zone' else 0.0), bD[8]*r.hol_win]
    dtxt=[(f"{c} is late to pincode {r.Pin} ({r.City}) {pct(r.r_d_pin)} of the time vs {pct(r.r_d_cr)} overall ({int(r.n_pin)} past CNs)",
           f"Consider another courier for {r.Pin}; if kept, flag the CN to {c}'s destination hub {r.Dest}.",False),
          (f"Destination hub {r.Dest} of {c} delivers late more often ({pct(r.r_d_dest)})",f"Escalate open CNs at {r.Dest} to {c}'s regional team.",False),
          (f"Promised TAT of {int(r.TAT)} days is tight for {c} ({pct(r.r_d_tat)} late at this TAT)",f"Check whether a {int(r.TAT)}-day TAT is realistic for this lane with {c}.",False),
          (f"TAT ends on a {tday}; {c} attempts fewer deliveries then ({pct(r.r_d_twd)} late)",
           (f"Ask {c} for a Sunday first attempt, or manifest earlier so the TAT ends on a working day." if tday=='Sunday' else f"Ask {c} to prioritise {tday} attempts."),True),
          (f"Shipments picked up at {r.Orig} by {c} arrive late more often ({pct(r.r_d_hub)})",f"Check line-haul connection from {r.Orig} with {c}.",False),
          (f"Weight band {r.WB} is late more often with {c} ({pct(r.r_d_wb)})","Confirm vehicle and handling for the heavier shipment with the courier.",True),
          ("Cross-zone lane (origin and destination in different zones)","Allow for line-haul; ask the courier to confirm same-night connection.",False),
          ("A holiday falls inside the delivery window (no pickups or attempts that day)","Inform the customer to expect about one extra day.",True)]
    drates=[r.r_d_pin,r.r_d_dest,r.r_d_tat,r.r_d_twd,r.r_d_hub,r.r_d_wb,1,1]
    for v,(a,b,f),rt in zip(dc,dtxt,drates):
        if v>0 and rt>=0.05: out.append(('Delivery (courier)',v,a,b,f))
    # ---- internal stage (shipper): not part of courier lateness, shown separately
    if pd.notna(r.get('int_days',np.nan)) and r.int_days>0:
        out.append(('Internal (shipper)',0.5+0.2*r.int_days,f"Order is already {int(r.int_days)} day(s) past its manifestation due date (2 PM creation rule)",
                    "Manifest today and hand over in the next pickup slot; the customer clock is already running.",True))
    elif r.int_hub>=DEFAULTS['int_hi']:
        out.append(('Internal (shipper)',0.3,f"Hub {r.Orig} manifests {pct(r.int_hub)} of orders after their due date",
                    f"Make sure this order is manifested on its due date at {r.Orig} (created by 2 PM = same day).",True))
    out.sort(key=lambda x:-x[1])
    return out

def confidence(n_pin,cfg):
    return 'High' if n_pin>=cfg['conf_hi'] else ('Medium' if n_pin>=cfg['min_cn'] else 'Low (little history on this pincode; city and courier averages used)')

def band(p,cfg): return 'High' if p>=cfg['high'] else 'Low'

def advise(M,S,cfg=None):
    """S = scored candidate rows (from RiskModel.score). Returns (summary per input row, candidate table)."""
    cfg={**DEFAULTS,**(cfg or {})}
    out=[]
    for i,g in S.groupby('row'):
        prop=g[g.is_prop].iloc[0]; p0=prop.p_all
        alts=g[(~g.is_prop)&(g.n_pin>=cfg['min_cn'])].sort_values('p_all')
        rs=reasons(M,prop); top=[x for x in rs if x[1]>=cfg['min_reason']] or rs[:1]
        courier_rs=[x for x in top if x[0]!='Internal (shipper)']
        fixable=bool(courier_rs) and courier_rs[0][4]
        best=alts.iloc[0] if len(alts) else None
        better=best is not None and (p0-best.p_all>=cfg['gap_pp']) and (best.p_all<=p0*(1-cfg['gap_rel']))
        b=band(p0,cfg)
        if b=='Low':
            if better:
                dec=f'Switch to {best.Cr}'; why=f"Risk is low with {prop.Cr} ({pct(p0)}), but {best.Cr} is clearly lower ({pct(best.p_all)}) with {int(best.n_pin)} past CNs on this pincode."
            else:
                dec='Keep '+prop.Cr; why=f'Low risk with the proposed courier ({pct(p0)}).'
        elif better and not fixable:
            dec=f'Switch to {best.Cr}'; why=f"{best.Cr} has {pct(best.p_all)} late risk on this consignment vs {pct(p0)} for {prop.Cr}, with {int(best.n_pin)} past CNs on this pincode."
        elif better and fixable:
            dec=f'Keep {prop.Cr} with precaution (or switch to {best.Cr})'; why=f"The main cause can be fixed in advance. If the precaution cannot be arranged, {best.Cr} is lower risk ({pct(best.p_all)} vs {pct(p0)})."
        elif best is None or best.p_all>=cfg['high']:
            dec='Escalate: high risk with every courier'; why='No courier serving this pincode is clearly better; apply the precautions and inform the customer.'
        else:
            dec=f'Keep {prop.Cr} with precaution'; why='Risk is high; the precautions below address the main causes.'
        out.append(dict(row=i,Courier_proposed=prop.Cr,Origin_hub=prop.Orig,Pincode=prop.Pin,City=prop.City,Manifest=prop.Man,
             TAT_days=int(prop.TAT),Risk_pickup=prop.p_pick,Risk_delivery=prop.p_del,Risk_overall=p0,Risk_band=b,Confidence=confidence(prop.n_pin,cfg),
             Suggestion=dec,Why=why,Best_alternative=(best.Cr if best is not None else ''),Alt_risk=(best.p_all if best is not None else np.nan),
             Reasons=' | '.join(f"[{x[0]}] {x[2]}" for x in top[:4]),Precautions=' | '.join(dict.fromkeys(x[3] for x in top[:4])),_reasons=top))
    return pd.DataFrame(out)

def capacity_guard(A,S,cfg):
    """Bulk: limit switches into one courier to cap_share of that courier's CNs in the file."""
    cfg={**DEFAULTS,**(cfg or {})}; A=A.copy()
    base=A.Courier_proposed.value_counts()
    sw=A[A.Suggestion.str.startswith('Switch to')].copy(); sw['to']=sw.Suggestion.str.replace('Switch to ','',regex=False)
    sw=sw.assign(gain=sw.Risk_overall-sw.Alt_risk).sort_values('gain',ascending=False)
    for to,g in sw.groupby('to'):
        cap=int(np.floor(cfg['cap_share']*max(base.get(to,0),1)))
        drop=g.index[cap:]
        A.loc[drop,'Suggestion']=A.loc[drop,'Courier_proposed'].map(lambda c:f'Keep {c} with precaution')
        A.loc[drop,'Why']=A.loc[drop,'Why']+f' (switch held back: {to} extra-load limit reached)'
    return A
