#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>
#include <ctime>
using namespace std; using Clock=chrono::steady_clock;
struct Node{int a,b,i; double v; int def,zero=0;};
using Tree=vector<Node>;
struct Cat{vector<int> idx; vector<float> border; vector<double> val;};
double sig(double x){return 1.0/(1.0+exp(-x));}
struct Model{
 int k; double threshold,intercept,coef[3],base,scale,bias; vector<Tree> xs,ls; vector<Cat> cs;
 Model(string p){ifstream f(p);string h;f>>h>>k>>threshold>>intercept>>coef[0]>>coef[1]>>coef[2]; if(h!="EDGE1"||k<1||k>1000)throw runtime_error("model header");int n,m;f>>base>>n;xs.resize(n);for(auto &t:xs){f>>m;t.resize(m);for(auto &v:t)f>>v.a>>v.b>>v.i>>v.v>>v.def;} f>>scale>>bias>>n;cs.resize(n);for(auto &t:cs){f>>m;t.idx.resize(m);t.border.resize(m);for(int i=0;i<m;i++)f>>t.idx[i]>>t.border[i];t.val.resize(size_t(1)<<m);for(auto &v:t.val)f>>v;} f>>n;ls.resize(n);for(auto &t:ls){f>>m;t.resize(m);for(auto &v:t)f>>v.a>>v.b>>v.i>>v.v>>v.def>>v.zero;} if(!f)throw runtime_error("model read");}
 array<double,4> pred(const double*x)const{
  float b=static_cast<float>(base); float a=-logf(1.0f/b-1.0f);for(const auto&t:xs){int i=0;while(t[i].a>=0){auto &v=t[i];i=(static_cast<float>(x[v.i])<static_cast<float>(v.v))?v.a:v.b;}a+=static_cast<float>(t[i].v);}float xp=1.0f/(1.0f+expf(-a));
  double ca=0;for(const auto&t:cs){size_t idx=0;for(size_t j=0;j<t.idx.size();j++)idx|=size_t(static_cast<float>(x[t.idx[j]])>t.border[j])<<j;ca+=t.val[idx];}double cp=sig(scale*ca+bias);
  double la=0;for(const auto&t:ls){int i=0;while(t[i].a>=0){auto &v=t[i];double z=x[v.i];bool left=(v.zero&&fabs(z)<=1e-35)?bool(v.def):z<=v.v;i=left?v.a:v.b;}la+=t[i].v;}double lp=sig(la); return {xp,cp,lp,sig(intercept+coef[0]*xp+coef[1]*cp+coef[2]*lp)};
 }
};
struct Data{uint32_t n,k; vector<double>a;Data(string p){ifstream f(p,ios::binary);f.read((char*)&n,4);f.read((char*)&k,4);if(!f||!n||k>1000)throw runtime_error("data header");a.resize(size_t(n)*(k+5));f.read((char*)a.data(),a.size()*8);if(!f)throw runtime_error("data read");} const double* row(size_t i)const{return a.data()+i*(k+5);}};
double epoch(){return chrono::duration<double>(chrono::system_clock::now().time_since_epoch()).count();}
double cpu(){return double(clock())/CLOCKS_PER_SEC;}
long mem(const string& key){ifstream f("/proc/self/status");string s;while(getline(f,s))if(s.find(key)==0)return stol(s.substr(key.size()));return -1;}
long rss(){return mem("VmRSS:");}
double q(vector<double>&a,double p){return a[size_t(ceil(p*a.size()))-1];}
int main(int argc,char**argv){try{if(argc<3)throw runtime_error("usage: edge verify|bench model_dir [seconds]");string dir=argv[2];Model m(dir+"/model.txt");long model_rss=rss();Data d(dir+"/data.bin");if(m.k!=int(d.k))throw runtime_error("dimension mismatch");cout<<setprecision(17);if(string(argv[1])=="verify"){
 array<double,4> mx={}; array<double,4> sum={};size_t mismatch=0;for(size_t i=0;i<d.n;i++){auto x=d.row(i);auto p=m.pred(x);for(int j=0;j<4;j++){double e=fabs(p[j]-x[d.k+j]);if(!isfinite(e))throw runtime_error("nonfinite prediction");mx[j]=max(mx[j],e);sum[j]+=e;}mismatch+=((p[3]>=m.threshold)!=bool(x[d.k+4]));}bool ok=mismatch==0&&mx[0]<=2e-6&&mx[1]<=2e-6&&mx[2]<=2e-6&&mx[3]<=5e-6;cout<<dir<<","<<d.n;for(auto v:mx)cout<<","<<v;for(auto v:sum)cout<<","<<v/d.n;cout<<","<<mismatch<<","<<ok<<endl;return ok?0:2;}
 if(string(argv[1])!="bench"||argc!=4)throw runtime_error("invalid command");double sec=stod(argv[3]); if(sec<5||sec>600)throw runtime_error("seconds out of range"); volatile double checksum=0;for(size_t i=0;i<min<size_t>(1000,d.n);i++)checksum+=m.pred(d.row(i))[3];vector<double> lat;lat.reserve(2000000);auto base_rss=rss();auto t0=Clock::now();double c0=cpu(),start=epoch();size_t count=0;while(true){auto t=Clock::now();checksum+=m.pred(d.row(count%d.n))[3];auto e=Clock::now();if(lat.size()<2000000)lat.push_back(chrono::duration<double,milli>(e-t).count());count++;if(chrono::duration<double>(e-t0).count()>=sec)break;}double stop=epoch(),c1=cpu(),duration=chrono::duration<double>(Clock::now()-t0).count();struct rusage u;getrusage(RUSAGE_SELF,&u);auto end_rss=rss();double sum=0;for(auto x:lat)sum+=x;sort(lat.begin(),lat.end());cout<<start<<","<<stop<<","<<duration<<","<<count<<","<<lat.size()<<","<<sum/lat.size()<<","<<q(lat,.5)<<","<<q(lat,.95)<<","<<q(lat,.99)<<","<<count/duration<<","<<100*(c1-c0)/duration<<","<<model_rss<<","<<base_rss<<","<<end_rss<<","<<mem("VmHWM:")<<","<<checksum<<endl;return 0;}catch(exception&e){cerr<<e.what()<<endl;return 1;}}
