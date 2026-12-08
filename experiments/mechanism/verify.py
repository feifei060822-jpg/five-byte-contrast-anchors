"""Recalculate case-weighted effects and paired intervals from the released measurements."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

HERE=Path(__file__).resolve().parent
META=json.loads((HERE/'cases.json').read_text(encoding='utf-8'))
METRICS=('known_epe','native_tie','history_response','history_tie')


def load(name):
    filename=name+'_pairs.csv';path=HERE/'data'/filename;registered=META['files'][filename]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=registered['sha256']:
        raise ValueError(f'Checksum mismatch in {filename}')
    with path.open(encoding='utf-8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=registered['rows']:raise ValueError(f'Unexpected row count in {filename}')
    return rows


def statistics(cohort, blocks, matrix, columns):
    """Keep scenes equally weighted while sampling geographical blocks or scene IDs."""
    matrix=np.asarray(matrix,dtype=float)
    units,ids=np.unique(blocks,return_inverse=True)
    n=np.zeros((len(units),len(columns)),dtype=float); totals=np.zeros_like(n)
    finite=np.isfinite(matrix)
    np.add.at(n,ids,finite)
    np.add.at(totals,ids,np.where(finite,matrix,0))
    strata=defaultdict(list)
    for i,unit in enumerate(units):strata[unit.split('|')[0] if cohort=='FOTBCD' else 'all'].append(i)
    rng=np.random.default_rng(META['seed']);replicates=[]
    for _ in range(META['resamples']//250):
        weights=np.zeros((250,len(units)),dtype='int16')
        for group in strata.values():
            size=len(group);weights[:,group]=rng.multinomial(size,np.full(size,1/size),250)
        den=weights@n
        replicates.append(np.divide(weights@totals,den,out=np.full_like(den,np.nan),where=den>0))
    estimates=totals.sum(0)/n.sum(0);ci=np.nanquantile(np.vstack(replicates),[.025,.975],axis=0)
    return {key:dict(mean=float(estimates[j]),ci95=ci[:,j].tolist(),pairs=int(n[:,j].sum()),units=int((n[:,j]>0).sum()))
            for j,key in enumerate(columns)}


def grouped(rows,*columns):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[c] for c in columns)].append(r)
    return groups


def receiver_results(rows):
    out={}
    for (cohort,),items in grouped(rows,'cohort').items():
        panels=grouped(items,'scene','block');values=[];blocks=[];tx=defaultdict(list);rx=defaultdict(list)
        if len(panels)!=48:raise ValueError('Unexpected number of registered receiver comparisons')
        for (scene,block),panel in panels.items():
            arms={row['arm']:row for row in panel}
            if len(panel)!=3 or set(arms)!={'full','reduced','full_ecc'}:raise ValueError('Invalid receiver panel')
            if arms['full']['wire_bytes']!=arms['reduced']['wire_bytes']:raise ValueError('Unequal full and reduced frame length')
            full,light,ecc=[np.array([float(arms[m][k]) if arms[m][k] else np.nan for k in METRICS])
                            for m in ('full','reduced','full_ecc')]
            values.append(np.concatenate([full,light,ecc,light-full,light-ecc]));blocks.append(block)
            for method,source_key,receiver_key in [('full','on','on'),('reduced','corner','corner_ecc_refine')]:
                tx[source_key].append(float(arms[method]['source_cpu_ms']))
                rx[receiver_key].append(float(arms[method]['receiver_cpu_ms']))
        keys=[prefix+'/'+metric for prefix in ('full','reduced','full_ecc','reduced_minus_full','reduced_minus_full_ecc') for metric in METRICS]
        out[cohort]=dict(effects=statistics(cohort,blocks,values,keys),
            median_source_cpu_ms={m:float(np.median(v)) for m,v in tx.items()},median_receiver_cpu_ms={m:float(np.median(v)) for m,v in rx.items()})
    return out


def sign_results(rows):
    out={}
    for (cohort,),items in grouped(rows,'cohort').items():
        blocks=[];matrix=[];ties=0
        categories=('all','weak','strong','fine','middle')
        for r in items:
            n=int(r['ties']);ties+=n;den=2*32*n
            ctl,hist=int(r['controlled_hits']),int(r['historical_hits'])
            wb,wc,wh=(int(r[k]) for k in ('weak_bits','weak_controlled_hits','weak_historical_hits'))
            fc,fh=int(r['fine_controlled_hits']),int(r['fine_historical_hits'])
            counts=[(den,ctl,hist),(wb,wc,wh),(den-wb,ctl-wc,hist-wh),(2*29*n,fc,fh),(2*3*n,ctl-fc,hist-fh)]
            values=[];change={}
            for cat,(total,a,b) in zip(categories,counts):
                if not 0<=max(a,b)<=total or min(a,b)<0:raise ValueError('Invalid sign counts')
                ca,hi=(a/total,b/total) if total else (np.nan,np.nan)
                change[cat]=hi-ca;values.extend([ca,hi,hi-ca])
            ca_adv=ctl/den-int(r['controlled_neighbor_hits'])/(4*den)
            hi_adv=hist/den-int(r['historical_neighbor_hits'])/(4*den)
            values.extend([ca_adv,hi_adv,hi_adv-ca_adv,change['strong']-change['weak'],change['middle']-change['fine']]);matrix.append(values);blocks.append(r['block'])
        keys=[cat+'/'+s for cat in categories for s in ('controlled','historical','historical_minus_controlled')]
        keys+=['all/controlled_local_advantage','all/historical_local_advantage','all/local_advantage_change','weak_minus_strong/excess_loss','fine_minus_middle/excess_loss']
        out[cohort]=dict(pairs=len(items),ties=ties,proportions=statistics(cohort,blocks,matrix,keys))
    return out


def historical_results(rows):
    out={}
    for (cohort,),items in grouped(rows,'cohort').items():
        keys=['on','off','full_selector','comparator','on_minus_off','off_minus_selector','selector_minus_comparator','total']
        if cohort=='FOTBCD':keys+=['discrete_minus_off','on_minus_discrete']
        values=[]
        for r in items:
            a,b,c,d=[float(r[k]) for k in keys[:4]]
            add=[a-b,b-c,c-d]
            if abs(sum(add)-(a-d))>1e-12:raise ValueError('Additive decomposition failed')
            row=[a,b,c,d,*add,a-d]
            if cohort=='FOTBCD':row.extend([float(r['discrete'])-b,a-float(r['discrete'])])
            values.append(row)
        out[cohort]=statistics(cohort,[r['block'] for r in items],values,keys)
    return out


def sensitivity(rows, receivers):
    blocks_by_case={(r['cohort'],r['scene']):r['block'] for r in receivers}
    result=defaultdict(dict)
    for (cohort,setting),items in grouped(rows,'cohort','setting').items():
        source=['controlled_delta_px','history_delta_px']
        names=['controlled_delta','historical_response_delta']
        if setting in ('strict','permissive'):
            source+=['controlled_accepted','history_accepted']
            names+=['controlled_accepted','historical_accepted']
        blocks=[blocks_by_case[cohort,r['scene']] for r in items]
        values=[[float(r[k]) for k in source] for r in items]
        result[cohort][setting]=statistics(cohort,blocks,values,names)
    return dict(result)


def verify():
    receivers=load('receiver')
    r=receiver_results(receivers);s=sign_results(load('sign'));h=historical_results(load('historical'))
    tune=sensitivity(load('sensitivity'),receivers)
    expected=[(r['FOTBCD']['effects']['reduced_minus_full/known_epe']['mean'],-.0077),
              (r['S2-original']['effects']['reduced_minus_full/known_epe']['mean'],-.0301),
              (r['S2-original']['effects']['reduced_minus_full/history_tie']['mean'],-.4564),
              (s['FOTBCD']['proportions']['all/historical_minus_controlled']['mean'],-.1200),
              (s['S2-original']['proportions']['all/historical_minus_controlled']['mean'],-.0976),
              (s['S2-complement']['proportions']['all/historical_minus_controlled']['mean'],-.0956),
              (h['FOTBCD']['total']['mean'],.2425),(h['S2-complement']['total']['mean'],.1222)]
    if any(abs(actual-rounded)>.000051 for actual,rounded in expected):raise ValueError('Published numeric check failed')
    if sum(v['ties'] for v in s.values())!=35760:raise ValueError('Unexpected number of retained ties')
    return dict(receivers=r,signs=s,historical=h,sensitivity=tune)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--json',action='store_true');args=p.parse_args();result=verify()
    if args.json:print(json.dumps(result,allow_nan=False,indent=2))
    else:
        for cohort,values in result['receivers'].items():
            a=values['effects']['reduced_minus_full/known_epe'];print(f"{cohort} reduced minus full controlled EPE: {a['mean']:.4f} px, 95% CI {np.round(a['ci95'],4)}")
        for cohort,v in result['signs'].items():
            a=v['proportions']['all/historical_minus_controlled'];print(f"{cohort} sign agreement change: {100*a['mean']:.2f} pp, {v['pairs']} pairs / {v['ties']} ties")
        for cohort,v in result['historical'].items():print(f"{cohort} original historical gap: {v['total']['mean']:.4f} px")
