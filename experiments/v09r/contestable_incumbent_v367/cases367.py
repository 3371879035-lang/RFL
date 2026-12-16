"""Choose trace examples by source order and decision type, not by the best blind result."""
from summarize367 import *
def main():
    rec=get('direct_receipts');v=get('votes');cf=get('confirm');p=get('policies')
    cases=[];seen=set()
    for i in range(8):
        for b in range(8):
            for k in ('U','T'):
                kw=dict(source=str(i),bout=str(b),k=k,candidate='fit36')
                rr=sub(rec,**kw);vv=sub(v,**kw,method='direct');cc=sub(cf,**kw)[0]
                ix={row['cut']:row for row in vv};at6,at18,at36=[int(ix[f'n{a}']['gain']) for a in (6,18,36)]
                typ='overturned' if (at6>0)!=(at36>0) else 'vetoed' if at36>0 and int(cc['ordinary'])==0 else 'accepted' if at36>0 and int(cc['ordinary']) else ''
                if not typ or typ in seen:continue
                seen.add(typ);pv=sub(p,**kw,method='raw',cut='whole')[0];dep=sub(p,**kw,method='direct+ordinary',cut='n36')[0]
                cases.append(dict(type=typ,source=i,bout=b,history=k,physical_questions=len(rr),gain=[at6,at18,at36],on_ordinary=int(cc['vsI']),deployed=dep['chosen'],
                                      raw_blind=int(pv['vsI']),deployed_blind=int(dep['vsI']),first_six_receipts=[{q:row[q] for q in ('t','root','goal','I','C','no_request','request','sign')} for row in rr[:6]]))
    (R/'cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
