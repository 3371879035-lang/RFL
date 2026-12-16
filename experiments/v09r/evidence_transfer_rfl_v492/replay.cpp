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
 for(int k=0;k<441;k++)best=max(best,way[k]-1.5*ds[k]);
 s[j]=best+.6*min(20,th[n])-2.5*vis[n]-.1*(j!=head)-80*(th[n]<=2);}
 return arg(s);}
};
struct Frame{View o; P hero;int a,head,danger,chosen;bool jump;double scr[8];int items[5];};
static_assert(sizeof(Frame)<=768);
extern "C" __declspec(dllexport) void replay(Frame* frames,int n,const int* plans,int count,int *answer){
 // Only local to one immutable historical trajectory; refuge depends on frame, target and variant.
 struct Memo {int x,y,variant,value;};
 Memo mem[256][16]={};
 bool overlay=count<0;if(overlay)count=-count;P trail[257];for(int t=0;t<n;t++)trail[t]=frames[t].hero;
 for(int i=0;i<count;i++){
 const int* ed=plans+10*i+4; P target{ed[-3],ed[-2]};int code=ed[-1];int hold[2]={};bool fired2[2]={},active=false;
 for(int j=0;j<2;j++)if(ed[j*3+2]>=28&&ed[j*3+2]<40){target={ed[j*3],ed[j*3+1]};code=ed[j*3+2];}
 for(int t=0;t<n;t++){
 const Frame& f=frames[t];View o=f.o;P hero=f.hero;int a=f.a,head=f.head,danger=f.danger;bool jump=f.jump,fork=o.arms>=3;const double*scr=f.scr;int r[40]={};memcpy(r+26,f.items,20);
 auto recent=[&](P p){for(int j=max(0,t-4);j<=t;j++)if(p==trail[j])return true;return false;};
  bool fast=overlay&&ed[5]>=0&&(ed[5]<28||ed[5]>=40);if(fast)a=f.chosen;else if(code>=28){if(!active&&(fork||((o.reach[0]>0)+(o.reach[2]>0)+(o.reach[4]>0)+(o.reach[6]>0)>=2))&&(hero-target).norm()<=12+11*((code-16)%3))active=true;
 if(active){auto &tab=mem[t][(target.x*17+target.y*7+code)&15];
 int alt;
 if(tab.variant==code&&tab.x==target.x&&tab.y==target.y)alt=tab.value;
 else{alt=o.refuge(trail,t,target-hero,code-16,head,jump);tab={target.x,target.y,code,alt};}if(alt!=a){a=alt;r[31]=r[32]=1;}}}
 
 for(int z=fast;z<2;z++){
 int prev=a;const int* u=ed+3*z;int typ=u[2];P pt={u[0],u[1]};int dx=(pt-hero).norm();
 if(typ>=40){
  if(!fired2[z]&&dx<=9&&(danger<=8||!jump))fired2[z]=true;
  if(fired2[z]){o.hash=2166136261u;a=o.refuge(trail,t,pt-hero,typ==40?12:17,head,jump);}
  if(a!=prev)r[35+z]=1;continue;}
 if(typ>=28){if(active&&r[31])r[35+z]=1;continue;}
 if(typ<0)continue;
 if(typ<8){
  if(!fired2[z]&&fork&&dx<=2&&o.reach[typ]>=3){hold[z]=4;fired2[z]=true;}
  if(hold[z]&&o.reach[typ]>0){a=typ;hold[z]--;}else hold[z]=0;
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
