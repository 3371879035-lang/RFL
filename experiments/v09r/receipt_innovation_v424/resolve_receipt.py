"""V424B reader, stdlib only. Values are the V424 q-vs-original forecasts after trial 1.
It does not generate candidates, simulate a game, or read future utility."""
def issue(q,choice_with_condition,choice_without_condition,d1,d0,lam,gamma):
 if {choice_with_condition,choice_without_condition}!={-1,q}:return None
 m=d0+lam*(d1-d0)
 return {'q':q,'m':m,'unread':q if m>0 else -1,'outcomes':{z:(q if m+gamma*(z-m)>0 else -1) for z in (-2,-1,0,1,2)}}
def act(card,observed_signed_difference):return card['outcomes'][observed_signed_difference]
if __name__=='__main__':
 from pathlib import Path
 import json
 d=Path(__file__).resolve().parent;w=json.loads((d/'weights.json').read_text());cases=json.loads((d/'visible_cases.json').read_text())
 for r in cases:
  c=issue(*r['first'],w['lambda'],w['gamma']);assert c and c['unread']==r['unread'] and act(c,r['second'])==r['decision']
 print(f'{len(cases)} actual two-trial decisions reproduced')
