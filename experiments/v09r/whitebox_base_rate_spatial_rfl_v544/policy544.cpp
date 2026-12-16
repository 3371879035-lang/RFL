#include <immintrin.h>
#include <cmath>
#include <algorithm>
#include <cstring>
using namespace std;
struct P{
 int x,y;
 P operator+(P b)const{return{x+b.x,y+b.y};}
 P operator-(P b)const{return{x-b.x,y-b.y};}
 P operator*(int n)const{return{x*n,y*n};}
 bool operator==(P b)const{return x==b.x&&y==b.y;}
 int norm()const{return max(abs(x),abs(y));}
 int k()const{return y*64+x;}
 int z()const{return 220+y*21+x;}
};
constexpr P dir[]={{1,0},{1,-1},{0,-1},{-1,-1},{-1,0},{-1,1},{0,1},{1,1}};
P point(int i){return{i%21-10,i/21-10};}
bool legal(const unsigned char*road,P p,int a){
 P d=dir[a],b=p+d;return b.x>=0&&b.x<64&&b.y>=0&&b.y<64&&road[b.k()]&&(!d.x||!d.y||road[p.k()+d.x]||road[p.k()+64*d.y]);}
template<int n> int arg(double(&s)[n]){return int(max_element(s,s+n)-s);}
// Direct-mapped local BFS cache. Hash collisions checked against full public patch.
struct Cell{unsigned char image[441]; int source,ds[441];};
static Cell cache[8192];
struct View{
 unsigned hash=2166136261u;
 unsigned char m[441];int reach[8]={},runs[8]={},land[8]={},arms=0;
 P mob[2],treasure[10];int nm=0,nt=0;
 void distances(int from,int*out){
 auto& rec=cache[((hash*31337u)^unsigned(from*7127))%8192];
 if(rec.source==from+1&&!memcmp(rec.image,m,441)){memcpy(out,rec.ds,sizeof(rec.ds));return;}
 int Q[441],b=0,e=1;Q[0]=from;fill(out,out+441,80);out[from]=0;
 while(b<e){int i=Q[b++];P p=point(i);
 for(P d:dir){P a=p+d;if(a.norm()>10)continue;int k=a.z();
 if(!m[k]||out[k]<80||(d.x&&d.y&&!m[i+d.x]&&!m[i+21*d.y]))continue;
 out[k]=out[i]+1;Q[e++]=k;}}rec.source=from+1;memcpy(rec.image,m,441);memcpy(rec.ds,out,sizeof(rec.ds));}
 void rays(){
 for(int i=0;i<8;i++){P d=dir[i];int diag=i%2,lim=diag?8:10;
 for(int j=1;j<=lim;j++){P p=d*j;int a=p.z();if(!m[a])continue;land[i]=j;
 if(runs[i]==j-1)runs[i]=j;
 if(j<=7&&reach[i]==j-1&&(!diag||m[a-d.x]||m[a-d.y*21]))reach[i]=j;}
 arms+=!diag&&reach[i]>=4;}}
 int refuge(P*path,int t,P target,int variant,int head,bool jump){
 // Memoization strictly on publicly visible arguments: image plus trace and visible threats.
 struct Record{P path[50],mob[2],target; unsigned char patch[441]; int variant,len,head,nm;bool jump;int action;};
 static Record recs[8192];
 int len=min(50,t+1);P* start=path+t+1-len;
 unsigned pos=path[t].k()*31337u+target.k()*411u+head*213u+variant*37u+jump;
 if(nm)pos+=mob[0].z()*1103u;
 if(nm==2)pos+=mob[1].z()*2311u;
 Record& rc=recs[pos%8192];
 if(rc.len==len&&rc.head==head&&rc.variant==variant&&rc.jump==jump&&rc.target==target&&rc.nm==nm&&!memcmp(rc.mob,mob,nm*sizeof(P))&&!memcmp(rc.path,start,len*sizeof(P))&&!memcmp(rc.patch,m,441))return rc.action;
 rc.len=len;rc.head=head;rc.variant=variant;rc.jump=jump;rc.target=target;rc.nm=nm;
 memcpy(rc.mob,mob,nm*sizeof(P));memcpy(rc.path,start,len*sizeof(P));memcpy(rc.patch,m,441);
 return rc.action=uncached(path,t,target,variant,head,jump);
 }
 int uncached(P*path,int t,P target,int variant,int head,bool jump){
 for(auto pixel:m)hash=(hash^pixel)*16777619u;
 int h[441],th[441],ds[441],vis[441]={};distances(220,h);fill(th,th+441,nm?80:24);
 for(int j=0;j<nm;j++){distances(mob[j].z(),ds);for(int k=0;k<441;k++)th[k]=min(th[k],ds[k]);}
 int c=variant%3;int lim[]={12,18,25};if(jump&&nm&&th[220]<=lim[c]){
 double s[8];for(int j=0;j<8;j++){int k=(dir[j]*land[j]).z();
 s[j]=land[j]<=2||th[k]<=3?-100:min(32,th[k])-min(32,th[220])+.25*min(24,h[k])+.55*(land[j]>runs[j]+1);}
 int a=arg(s);if(s[a]>=5+3*c)return a+8;}
 for(int j=max(0,t-49);j<=t;j++){P r=path[j]-path[t];if(r.norm()<=10)vis[r.z()]++;}
 double way[441];for(int k=0;k<441;k++){P p=point(k);way[k]=-1000;if(h[k]<5||h[k]>17)continue;
 way[k]=.5*min(30,th[k])+h[k]+2.8*(p.norm()==10)+.12*min((p-target).norm(),30)+.24*(p.x*dir[head].x+p.y*dir[head].y)-.9*vis[k];
 if(variant>=15)way[k]+=(p.x*(-target.y)+p.y*target.x)/double(1+target.norm())*.45;}
 double s[8];for(int j=0;j<8;j++){s[j]=-1e6;if(!reach[j])continue;int n=dir[j].z();distances(n,ds);double best=-1e9;
 __m256d b=_mm256_set1_pd(-1e9);
 for(int k=0;k<440;k+=4)b=_mm256_max_pd(b,_mm256_sub_pd(_mm256_loadu_pd(way+k),_mm256_mul_pd(_mm256_set1_pd(1.5),_mm256_cvtepi32_pd(_mm_loadu_si128((const __m128i*)(ds+k))))));
 double z[4];_mm256_storeu_pd(z,b);for(double r:z)best=max(best,r);best=max(best,way[440]-1.5*ds[440]);
 s[j]=best+.6*min(20,th[n])-2.5*vis[n]-.1*(j!=head)-80*(th[n]<=2);}
 return arg(s);}
};
// Signature = relative clear exits and visible pressure wrt proposed direction.
int mask8(const View& o,int head){
 int m=0;for(int d=0;d<8;d++)m|=(o.reach[(head+d)%8]>=3)<<d;return m;
}
P nearest(const View& o){
 if(!o.nm)return {0,0};
 return o.mob[o.nm==2&&o.mob[1].norm()<o.mob[0].norm()];
}
int pressure(const View& o,int danger,int h){
 P d=nearest(o);int dot=d.x*dir[h].x+d.y*dir[h].y;
 return (danger<=6?2:danger<=10?1:0)*3+1+(dot>0)-(dot<0);
}
struct Frame{View o; P hero;int a,head,danger,chosen;bool jump;double scr[8];int items[5];};
static_assert(sizeof(Frame)<=768);
extern "C" __declspec(dllexport) void replay(Frame* frames,int n,const int* plans,int count,int *answer){
 bool overlay=count<0;if(overlay)count=-count;P trail[257];for(int t=0;t<n;t++)trail[t]=frames[t].hero;
 for(int i=0;i<count;i++){
 const int* ed=plans+10*i+4; P target{ed[-3],ed[-2]};int code=ed[-1];int lockdir[2]={}; int hold[2]={};bool fired2[2]={},active=false;
 for(int j=0;j<2;j++)if(ed[j*3+2]>=28&&ed[j*3+2]<40){target={ed[j*3],ed[j*3+1]};code=ed[j*3+2];}
 for(int t=0;t<n;t++){
 const Frame& f=frames[t];View o=f.o;P hero=f.hero;int a=f.a,head=f.head,danger=f.danger;bool jump=f.jump,fork=o.arms>=3;const double*scr=f.scr;int r[40]={};memcpy(r+26,f.items,20);
 auto recent=[&](P p){for(int j=max(0,t-4);j<=t;j++)if(p==trail[j])return true;return false;};
  bool fast=overlay&&ed[5]>=0&&(ed[5]<28||ed[5]>=40);if(fast)a=f.chosen;else if(code>=28){if(!active&&(fork||((o.reach[0]>0)+(o.reach[2]>0)+(o.reach[4]>0)+(o.reach[6]>0)>=2))&&(hero-target).norm()<=12+11*((code-16)%3))active=true;
 if(active){int alt=o.refuge(trail,t,target-hero,code-16,head,jump);if(alt!=a){a=alt;r[31]=r[32]=1;}}}
 
 for(int z=fast;z<2;z++){
 int prev=a;const int* u=ed+3*z;int typ=u[2];P pt={u[0],u[1]};int dx=(pt-hero).norm();
 if(typ>=40){
  if(!fired2[z]&&dx<=9&&(danger<=8||!jump))fired2[z]=true;
  if(fired2[z]){o.hash=2166136261u;a=o.refuge(trail,t,pt-hero,typ==40?12:17,head,jump);}
  if(a!=prev)r[35+z]=1;continue;}
 if(typ>=28){if(active&&r[31])r[35+z]=1;continue;}
 if(typ<0)continue;
 if(typ<8){
  if(!fired2[z]&&fork){
   bool cond=u[0]>=256;
   int want=cond?(head+typ)%8:typ;
   int p=pressure(o,danger,want);
   int dif=cond?__popcnt((u[0]-256)^mask8(o,head))+abs(p/3-u[1]/3)+abs(p%3-u[1]%3):0;
   if(o.reach[want]>=3&&(cond?dif<=3:dx<=2)){
    hold[z]=4;fired2[z]=true;lockdir[z]=want;
   }
  }
  if(hold[z]&&o.reach[lockdir[z]]>0){a=lockdir[z];hold[z]--;}else hold[z]=0;
 }else if(dx<=10){
  if(typ==16&&a<8&&jump&&danger<=6&&o.reach[a]>=3)a+=8;
  if(typ==17&&a>=8&&danger>4&&o.reach[a%8]>0)a-=8;
  if(typ==19&&danger>8&&a<8){
   int goal=11;
   for(int k=0;k<r[26];k++){
    P buffpt{r[27+2*k],r[28+2*k]};
    for(int d=0;d<8;d++)if(buffpt.norm()<goal&&o.reach[d]>=buffpt.norm()&&dir[d]*buffpt.norm()==buffpt){goal=buffpt.norm();a=d;}
   }
  }
  if(typ==18&&danger<=8&&recent(hero+dir[a%8])){
   double s[8];for(int j=0;j<8;j++)s[j]=o.reach[j]?scr[j]*.3+o.reach[j]*.3+(recent(hero+dir[j])?0:3):-100;
   a=arg(s)+8*(jump&&danger<=6);
  }
 }
 if(a!=prev)r[35+z]=1;
 }

 if(a!=f.chosen){answer[2*i]=t;answer[2*i+1]=a;break;}
 }
 }
}
extern "C" __declspec(dllexport) int run(const unsigned char*road,const short*idx,const short*coords,const short*neighbor,const short*dist,int size,int mode,const short*start,const double*uni,int inc,int pol,int x,int y,int code,int cap,int*out,const int*ed,Frame* logs){
 auto get=[](const short*p){return P{p[0],p[1]};};
 P hero=get(start),mob[]={get(start+26),{-1,-1}},trail[257]={hero},target{x,y};int ready[2]={},cool=0,buff=0,head=0,heading=-1;bool taken[10]={},stuck=false,fired=false,active=false;P origin{};
 int lockdir[2]={}; int hold[2]={};bool fired2[2]={};
 for(int z=0;z<2;z++){const int* u=ed+3*z;if(u[2]>=28&&u[2]<40){target={u[0],u[1]};code=u[2];}}
 for(int t=0;t<cap;t++){
 int *r=out+t*40;View o{};P before=hero;
 for(int j=0;j<441;j++){P p=point(j)+hero;o.m[j]=p.x>=0&&p.x<64&&p.y>=0&&p.y<64&&road[p.k()];}
 for(P m:mob)if(m.x>=0&&(m-hero).norm()<=10)o.mob[o.nm++]=m-hero;
 for(int j=0;j<10;j++){P p=get(start+2+2*j)-hero;if(!taken[j]&&p.norm()<=10)o.treasure[o.nt++]=p;}
 for(int j=0;j<2;j++){P p=get(start+22+2*j)-hero;if(ready[j]<=t&&p.norm()<=10){r[27+2*r[26]]=p.x;r[28+2*r[26]]=p.y;r[26]++;}}
 if(r[26]==2&&(r[28]>r[30]||(r[28]==r[30]&&r[27]>r[29]))){swap(r[27],r[29]);swap(r[28],r[30]);}
 o.rays();int danger=99;double dx=dir[head].x,dy=dir[head].y;
 if(o.nm){P p=o.mob[0];if(o.nm==2&&o.mob[1].norm()<p.norm())p=o.mob[1];danger=p.norm();double k=danger<=6?1.8:.8;dx=dx*.85-p.x/double(max(1,danger))*k;dy=dy*.85-p.y/double(max(1,danger))*k;}
 else if(o.nt){P p=o.treasure[0];auto key=[](P a){return (abs(a.x)+abs(a.y))*441+a.z();};for(int j=1;j<o.nt;j++)if(key(o.treasure[j])<key(p))p=o.treasure[j];
 dx+=p.x/double(max(1,p.norm()))*.4;dy+=p.y/double(max(1,p.norm()))*.4;}
 double scr[8],rank[8];for(int j=0;j<8;j++){int l=o.reach[j];scr[j]=(dir[j].x*dx+dir[j].y*dy)/(j%2?1.4142:1)+min(4,l)*.12-(l?0:stuck?10:.45);
 rank[j]=l?scr[j]*.32+min(l,6)*.32:-100;r[13+j]=l;}
 int b=arg(scr);bool jump=!cool;int ref=b;if(danger<=3&&jump&&o.reach[b]>=2)ref+=8;
 if(!o.reach[b])ref=arg(rank)+(inc==3&&jump&&danger<=7?8:0);
 int a=ref;auto recent=[&](P p){for(int j=max(0,t-4);j<=t;j++)if(p==trail[j])return true;return false;};
 if(pol==2&&danger<=8&&recent(hero+dir[a%8])){
 for(int j=0;j<8;j++){int d=(j-head+8)%8;rank[j]=o.reach[j]?scr[j]*.3+o.reach[j]*.3+(recent(hero+dir[j])?0:3)+(d>=1&&d<=3?.7:0):-100;}
 a=arg(rank)+(jump&&danger<=6?8:0);}
 if(logs){logs[t]={o,hero,a,head,danger,0,jump};memcpy(logs[t].scr,scr,sizeof(scr));memcpy(logs[t].items,r+26,20);}
 bool fork=o.arms>=3,local=a!=ref;
 if(heading>=0&&((fork&&(hero-origin).norm()>=4)||!o.reach[heading]))heading=-1;
 if(code>=0&&code<16&&!fired&&fork&&(hero-target).norm()<=2&&o.reach[code%8]>=3){origin=hero;heading=code%8;fired=true;}
 if(heading>=0){int alt=heading+8*(code>=8&&jump&&danger<=10&&o.reach[heading]>=4);r[31]=alt!=a;a=alt;r[32]=1;}
 else{
 if(code>=28){if(!active&&(fork||((o.reach[0]>0)+(o.reach[2]>0)+(o.reach[4]>0)+(o.reach[6]>0)>=2))&&(hero-target).norm()<=12+11*((code-16)%3))active=true;
 if(active){int alt=o.refuge(trail,t,target-hero,code-16,head,jump);if(alt!=a){a=alt;r[31]=r[32]=1;}}}
 r[33]=local&&!r[31];}
 for(int z=0;z<2;z++){
 int prev=a;const int* u=ed+3*z;int typ=u[2];P pt={u[0],u[1]};int dx=(pt-hero).norm();
 if(typ>=40){
  if(!fired2[z]&&dx<=9&&(danger<=8||!jump))fired2[z]=true;
  if(fired2[z]){o.hash=2166136261u;a=o.refuge(trail,t,pt-hero,typ==40?12:17,head,jump);}
  if(a!=prev)r[35+z]=1;continue;}
 if(typ>=28){if(active&&r[31])r[35+z]=1;continue;}
 if(typ<0)continue;
 if(typ<8){
  if(!fired2[z]&&fork){
   bool cond=u[0]>=256;
   int want=cond?(head+typ)%8:typ;
   int p=pressure(o,danger,want);
   int dif=cond?__popcnt((u[0]-256)^mask8(o,head))+abs(p/3-u[1]/3)+abs(p%3-u[1]%3):0;
   if(o.reach[want]>=3&&(cond?dif<=3:dx<=2)){
    hold[z]=4;fired2[z]=true;lockdir[z]=want;
   }
  }
  if(hold[z]&&o.reach[lockdir[z]]>0){a=lockdir[z];hold[z]--;}else hold[z]=0;
 }else if(dx<=10){
  if(typ==16&&a<8&&jump&&danger<=6&&o.reach[a]>=3)a+=8;
  if(typ==17&&a>=8&&danger>4&&o.reach[a%8]>0)a-=8;
  if(typ==19&&danger>8&&a<8){
   int goal=11;
   for(int k=0;k<r[26];k++){
    P buffpt{r[27+2*k],r[28+2*k]};
    for(int d=0;d<8;d++)if(buffpt.norm()<goal&&o.reach[d]>=buffpt.norm()&&dir[d]*buffpt.norm()==buffpt){goal=buffpt.norm();a=d;}
   }
  }
  if(typ==18&&danger<=8&&recent(hero+dir[a%8])){
   double s[8];for(int j=0;j<8;j++)s[j]=o.reach[j]?scr[j]*.3+o.reach[j]*.3+(recent(hero+dir[j])?0:3):-100;
   a=arg(s)+8*(jump&&danger<=6);
  }
 }
 if(a!=prev)r[35+z]=1;
 }
 if(logs)logs[t].chosen=a; r[37]=head;r[38]=nearest(o).x;r[39]=nearest(o).y;
 r[0]=hero.x;r[1]=hero.y;r[4]=a;r[5]=fork;r[6]=fork&&danger>8;r[21]=jump;r[22]=danger;
 auto collect=[&](P p){for(int j=0;j<10;j++)if(get(start+2+j*2)==p)taken[j]=true;
 for(int j=0;j<2;j++)if(get(start+22+j*2)==p&&ready[j]<=t){ready[j]=t+100;buff=50;r[23]++;}};
 if(a>=8){int d=a%8;for(int k=o.land[d];k>=1;k--){if(k==o.land[d])hero=before+dir[d]*k;collect(before+dir[d]*(o.land[d]-k+1));}cool=32;}
 else{int n=buff?2:1;while(n--&&legal(road,hero,a)){hero=hero+dir[a];collect(hero);}}
 trail[t+1]=hero;auto caught=[&](){return (mob[0]-hero).norm()<=1||(mob[1].x>=0&&(mob[1]-hero).norm()<=1);};
 bool lost=caught();if(mode&&t==96){mob[1]=trail[86];lost=lost||caught();}
 int targeti=idx[hero.k()];
 for(int j=0;j<2&&!lost;j++)if(mob[j].x>=0)for(int m=0;m<(mode&&t>=160?2:1)&&!lost;m++){
 int node=idx[mob[j].k()];auto u=uni+t*8+j*4+m*2;int valid[8],n=0,low=dist[node*size+targeti];
 for(int k=0;k<8;k++){int w=neighbor[8*node+k];if(w<0)continue;
 if(u[0]<.9){int d=dist[w*size+targeti];if(d>=dist[node*size+targeti]||d>low)continue;if(d<low){low=d;n=0;}}
 valid[n++]=w;}
 if(n)mob[j]=get(coords+2*valid[min(n-1,int(u[1]*n))]);lost=caught();}
 cool=max(0,cool-1);buff=max(0,buff-1);r[2]=hero.x;r[3]=hero.y;r[24]=buff;r[25]=cool;r[34]=lost;
 for(int j=0;j<2;j++){P d=mob[j]-hero;if(mob[j].x>=0&&d.norm()<=10){r[7+3*j]=d.x;r[8+3*j]=d.y;r[9+3*j]=1;}}
 stuck=before==hero;head=(a+(stuck?2:0))%8;if(lost)return t+1;
 }return cap;}
