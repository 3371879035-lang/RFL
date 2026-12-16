from common414 import *
from actor414 import ARMS
from itertools import permutations
def measure(out):
 stats={a:0. for a in ARMS};alln=cn=0;full2=fixed2=0.;seq1={};seq2={};actual_census=0.;distinct=0.
 for i in read(out/'start.json')['ids']:
  z1=z2=0.;sn=sc=0
  for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
   for k in 'UT':
    for r in read(dp/(k+'_cases.json')):
     if 'q' not in r:continue
     alln+=1;sn+=1;q=r['q'];uq=r['first_test']['y'][str(q)][1];A,B=r['A'],r['B'];te=r['held'];m=len(programs(r['opts']));U=np.zeros((8,m+1),int);sy=np.zeros((8,m),int)
     for t,line in enumerate(te):
      for j,v in line['y'].items():U[t,int(j)]=v[1];sy[t,int(j)]=symbol(v)
     tot=U.sum(0);diff={}
     for arm in ARMS:
      a,b=A[arm],B[arm];ua=r['second']['y'][str(a)][1];v=0.
      for t in range(8):
       sel=samekeep(q,uq,a,ua,b,U[t,b]);v+=(tot[sel]-U[t,sel])/56
      stats[arm]+=v;diff[arm]=v
     z1+=diff['whole']-diff['committed']
     if not r['census']:continue
     cn+=1;sc+=1;rt=r['routes']['whole'];a=A['whole'];b0=B['committed'];s=sb=0.
     for t,u in permutations(range(8),2):
      b=rt[sy[t,a]];distinct+=int(b!=b0)/56
      j=samekeep(q,uq,a,U[t,a],b,U[u,b]);j0=samekeep(q,uq,a,U[t,a],b0,U[u,b0])
      s+=(tot[j]-U[t,j]-U[u,j])/336;sb+=(tot[j0]-U[t,j0]-U[u,j0])/336
     full2+=s;fixed2+=sb;z2+=s-sb;actual_census+=(tot[r['lock']['whole']]-tot[r['lock']['committed']])/8
  seq1[str(i)]=dict(diff=z1,n=sn);seq2[str(i)]=dict(diff=z2,n=sc)
 result=dict(all_n=alln,final_ticket_means={a:v/alln for a,v in stats.items()},final_ticket_diff=(stats['whole']-stats['committed'])/alln,by_source_late=seq1,census_n=cn,two_ticket_means=dict(whole=full2/cn,committed=fixed2/cn),two_ticket_diff=(full2-fixed2)/cn,actual_census_diff=actual_census/cn,rotated_ticket_changes_fraction=distinct/cn,by_source_two=seq2)
 dump(out/'rotation.json',result);print(result)
if __name__=='__main__':measure(H/sys.argv[1])

