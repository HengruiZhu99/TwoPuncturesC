// Host-only Cartesian jet bridge to the native Liu/Etienne/Shapiro seeds.
// No elliptic operator, finite differences, or evolution equations live here.
#include "HiSpID_geometry_kernels.hpp"
#include <cstddef>
#include <cmath>
#include "hyperboloidal_cpu_threads.hpp"

namespace {
using hispid::Jet;
constexpr int width = 349;
Jet spatial_scale(const Jet& a, double factor, double k) {
  Jet b(a.v*factor);
  for(int i=1;i<4;++i){b.d[i]=a.d[i]*factor/k;
    for(int j=1;j<4;++j)b.h[i][j]=a.h[i][j]*factor/(k*k);}
  return b;
}
Jet radius(const Jet x[3],const double* center=nullptr) {
  Jet r2;
  for(int i=0;i<3;++i){Jet d=x[i]-Jet(center?center[i]:0);r2=r2+d*d;}
  // Callers only differentiate a radius where its switch is nonconstant.
  return r2.v>0?hispid::sqrt(r2):Jet(0);
}
Jet outer_weight(const Jet& r,double lo,double hi){
  if(r.v<=lo)return Jet(1);
  if(r.v>=hi)return Jet(0);
  Jet z=(r-Jet(lo))/Jet(hi-lo),p(1),s;
  // I_z(7,7), written with exact integer coefficients. C6 at both ends.
  const long double coefficients[7]={1716,-9009,20020,-24024,16380,-6006,924};
  for(int j=0;j<7;++j)p=p*z;
  for(int j=0;j<7;++j){s=s+Jet(coefficients[j])*p;p=p*z;}
  return Jet(1)-s;
}
Jet boost_weight(const Jet& r2,double rb,int profile){
  if(profile==0||rb<=0)return Jet(1);
  Jet s=r2/Jet(rb*rb);
  Jet s3=s*s*s;
  if(profile==1){
    if(s3.v>=40.0L)return Jet(1);
    return -hispid::expm1(-s3);
  }
  return s3/(Jet(1)+s3);
}
void value(double*&out,const Jet&a){*out++=double(a.v);}
void gradient(double*&out,const Jet&a){for(int k=1;k<4;++k)*out++=double(a.d[k]);}
void hessian(double*&out,const Jet&a){for(int k=1;k<4;++k)for(int l=1;l<4;++l)*out++=double(a.h[k][l]);}

int point(const double*x0,double k,const HiSpID_Hole*holes,int nholes,
          const double*orbital_momenta,
          double outer_lo,double outer_hi,double inner_lo,double inner_hi,
          bool isolated,bool scalar_sum,bool companion_rational4,double*out,
          double boost_blend_radius=0.0,int boost_blend_profile=0,bool bowen_york=false){
  Jet x[3];for(int i=0;i<3;++i)x[i]=Jet::variable(x0[i],i+1);
  Jet F=isolated?Jet(1):outer_weight(radius(x),outer_lo,outer_hi);
  Jet h[3][3],hinv[3][3],C[3][3][3],rawM[3][3],BYup[3][3],M[3][3],Mup[3][3];
  Jet K,psi(1/std::sqrt(k));
  for(int i=0;i<3;++i)h[i][i]=Jet(1);
  // Exactly flat zero-seed exterior is evaluated without touching singular
  // interior seed geometry. K_ref is supplied independently by Python.
  if(F.v!=0){
    if(bowen_york){
      for(int a=0;a<nholes;++a){
        if(holes[a].mass==0)continue;
        Jet dx[3],r2;
        for(int i=0;i<3;++i){dx[i]=x[i]-Jet(k*holes[a].center[i]);r2=r2+dx[i]*dx[i];}
        if(!(r2.v>0))return hispid::geometry_nonfinite;
        Jet r=hispid::sqrt(r2);
        // Exact Brill-Lindquist bare puncture scalar in compact coords x=k X:
        // psi_compact = 1/sqrt(k) + sum_a (sqrt(k) * m_bare_a) / (2 * |x - x_a|).
        psi=psi+Jet(0.5L*std::sqrt(static_cast<long double>(k))*static_cast<long double>(holes[a].mass))/r;
        if(!isolated){
          Jet n[3],pn,ns[3];
          for(int i=0;i<3;++i){n[i]=dx[i]/r;pn=pn+Jet(orbital_momenta[3*a+i]/k)*n[i];}
          // n x S (matching TP_Equations.c::BY_Aijofxyz; S has NO 1/k factor since r_c^3 = k^3 R^3).
          const double*S=holes[a].spin;
          ns[0]=n[1]*Jet(S[2])-n[2]*Jet(S[1]);
          ns[1]=n[2]*Jet(S[0])-n[0]*Jet(S[2]);
          ns[2]=n[0]*Jet(S[1])-n[1]*Jet(S[0]);
          Jet r3=r2*r;
          for(int i=0;i<3;++i)for(int j=0;j<3;++j){
            BYup[i][j]=BYup[i][j]+F*(
              Jet(1.5L)/r2*(Jet(orbital_momenta[3*a+i]/k)*n[j]+Jet(orbital_momenta[3*a+j]/k)*n[i]
                            -(Jet(i==j)-n[i]*n[j])*pn)
              -Jet(3.0L)/r3*(ns[i]*n[j]+ns[j]*n[i]));
          }
        }
      }
    }else{
    double X[3];for(int i=0;i<3;++i)X[i]=x0[i]/k;
    for(int a=0;a<nholes;++a){
      if(holes[a].mass==0)continue;
      Jet f(1);
      if(!isolated && inner_hi>0)for(int b=0;b<nholes;++b){
        if(a==b||holes[b].mass==0)continue;
        if(companion_rational4){
          // Different free-data family: preserve retained-seed jets through
          // cubic order while suppressing the companion to quartic order.
          // Squared distances avoid a nonsmooth square root at either focus.
          Jet own2,other2; double separation2=0;
          for(int j=0;j<3;++j){
            Jet da=x[j]-Jet(k*holes[a].center[j]);
            Jet db=x[j]-Jet(k*holes[b].center[j]);
            own2=own2+da*da;other2=other2+db*db;
            double sep=k*(holes[a].center[j]-holes[b].center[j]);separation2+=sep*sep;
          }
          const double L=.5*(inner_lo+inner_hi);
          const double ratio4=L*L*L*L/(separation2*separation2);
          Jet own4=own2*own2,other4=other2*other2;
          Jet denominator=other4+Jet(ratio4)*own4;
          // Differentiate the small deficit directly near the retained
          // puncture; the two branches are the same rational function.
          if(own2.v<=other2.v)f=f*(Jet(1)-Jet(ratio4)*own4/denominator);
          else f=f*other4/denominator;
        }else{
          double center[3];for(int j=0;j<3;++j)center[j]=k*holes[b].center[j];
          f=f*hispid::inner(radius(x,center),inner_lo,inner_hi);
        }
      }
      if(f.v==0&&!scalar_sum)continue;
      const double v2=holes[a].velocity[0]*holes[a].velocity[0]
                     +holes[a].velocity[1]*holes[a].velocity[1]
                     +holes[a].velocity[2]*holes[a].velocity[2];
      bool do_blend=(boost_blend_profile>0&&boost_blend_radius>0.0&&v2>0.0);
      Jet g_a(1);
      if(do_blend){
        Jet r2_a;
        for(int j=0;j<3;++j){Jet da=x[j]-Jet(k*holes[a].center[j]);r2_a=r2_a+da*da;}
        g_a=boost_weight(r2_a,boost_blend_radius,boost_blend_profile);
        if(g_a.v>=1.0L)do_blend=false;
      }
      if(!do_blend){
        hispid::Seed seed;
        int status=hispid::seed_geometry(holes[a],0,X,seed,true,HISPID_SEED_LIU);
        if(status!=hispid::geometry_ok)return status;
        // Native background_geometry adds psi_a-1 without companion f_a.
        // The optional sum changes only the scalar unknown's analytic split.
        psi=psi+(scalar_sum?Jet(1):f)*spatial_scale(seed.psi-Jet(1),1/std::sqrt(k),k);
        if(f.v==0)continue;
        K=K+F*f*spatial_scale(seed.K,1,k);
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){
          h[i][j]=h[i][j]+F*f*spatial_scale(seed.metric[i][j]-Jet(i==j),1,k);
          rawM[i][j]=rawM[i][j]+F*f*spatial_scale(seed.A[i][j],1/(k*k*k),k);
        }
      }else{
        HiSpID_Hole hole_rest=holes[a];
        hole_rest.velocity[0]=hole_rest.velocity[1]=hole_rest.velocity[2]=0.0;
        hispid::Seed seed_rest;
        int status_r=hispid::seed_geometry(hole_rest,0,X,seed_rest,true,HISPID_SEED_LIU);
        if(status_r!=hispid::geometry_ok)return status_r;
        const bool need_boost=(g_a.v>0.0L||g_a.d[1]!=0.0L||g_a.d[2]!=0.0L||g_a.d[3]!=0.0L);
        hispid::Seed seed_boost;
        if(need_boost){
          int status_b=hispid::seed_geometry(holes[a],0,X,seed_boost,true,HISPID_SEED_LIU);
          if(status_b!=hispid::geometry_ok)return status_b;
        }
        // CRITICAL: scale physical-derivative seeds to compact-coordinate Jets BEFORE multiplying by g_a.
        Jet dpsi_r=spatial_scale(seed_rest.psi-Jet(1),1/std::sqrt(k),k);
        Jet dpsi_a=need_boost?(dpsi_r+g_a*(spatial_scale(seed_boost.psi-Jet(1),1/std::sqrt(k),k)-dpsi_r)):dpsi_r;
        psi=psi+(scalar_sum?Jet(1):f)*dpsi_a;
        if(f.v==0)continue;
        if(need_boost)K=K+F*f*(g_a*spatial_scale(seed_boost.K,1,k));
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){
          Jet dh_r=spatial_scale(seed_rest.metric[i][j]-Jet(i==j),1,k);
          Jet dA_r=spatial_scale(seed_rest.A[i][j],1/(k*k*k),k);
          if(need_boost){
            Jet dh_b=spatial_scale(seed_boost.metric[i][j]-Jet(i==j),1,k);
            Jet dA_b=spatial_scale(seed_boost.A[i][j],1/(k*k*k),k);
            h[i][j]=h[i][j]+F*f*(dh_r+g_a*(dh_b-dh_r));
            rawM[i][j]=rawM[i][j]+F*f*(dA_r+g_a*(dA_b-dA_r));
          }else{
            h[i][j]=h[i][j]+F*f*dh_r;
            rawM[i][j]=rawM[i][j]+F*f*dA_r;
          }
        }
      }
      if(!isolated){
        Jet dx[3],r2,pn;
        for(int i=0;i<3;++i){dx[i]=x[i]-Jet(k*holes[a].center[i]);r2=r2+dx[i]*dx[i];}
        Jet r=hispid::sqrt(r2),n[3];
        for(int i=0;i<3;++i){n[i]=dx[i]/r;pn=pn+Jet(orbital_momenta[3*a+i]/k)*n[i];}
        // Define Bowen-York as a FLAT UPPER tensor before projecting with h.
        // The compact conformal gauge converts physical P to P_c=P/k.
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)
          BYup[i][j]=BYup[i][j]+F*f*Jet(1.5L)/r2*
            (Jet(orbital_momenta[3*a+i]/k)*n[j]+Jet(orbital_momenta[3*a+j]/k)*n[i]
             -(Jet(i==j)-n[i]*n[j])*pn);
      }
    }
    }
  }
  if(!hispid::invert_checked(h,hinv))return hispid::geometry_determinant;
  hispid::connection(h,hinv,C);
  // Lower with the final h. The common projection below is equivalent to
  // removing (1/3)h^ij tr_h(BY) before lowering, and differentiates all h's.
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)
    for(int a=0;a<3;++a)for(int b=0;b<3;++b)rawM[i][j]=rawM[i][j]+h[i][a]*h[j][b]*BYup[a][b];
  Jet tr;
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)tr=tr+hinv[i][j]*rawM[i][j];
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)M[i][j]=rawM[i][j]-h[i][j]*tr/Jet(3);
  for(int i=0;i<3;++i)for(int j=0;j<3;++j)
    for(int a=0;a<3;++a)for(int b=0;b<3;++b)Mup[i][j]=Mup[i][j]+hinv[i][a]*hinv[j][b]*M[a][b];
  double Ricci[3][3]={},R=0,div[3]={};
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){
    long double rij=0;
    for(int a=0;a<3;++a){
      rij+=C[a][i][j].d[a+1]-C[a][i][a].d[j+1];
      for(int b=0;b<3;++b)rij+=C[a][i][j].v*C[b][a][b].v-C[b][i][a].v*C[a][j][b].v;
    }
    Ricci[i][j]=double(rij);R+=double(hinv[i][j].v*rij);
  }
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){
    div[i]+=double(Mup[i][j].d[j+1]);
    for(int a=0;a<3;++a)div[i]+=double(C[i][j][a].v*Mup[a][j].v+C[j][j][a].v*Mup[i][a].v);
  }
  double*p=out;
  for(auto& row:h)for(auto& a:row)value(p,a);
  for(auto& row:h)for(auto& a:row)gradient(p,a);
  for(auto& row:h)for(auto& a:row)hessian(p,a);
  for(auto& row:hinv)for(auto& a:row)value(p,a);
  for(auto& plane:C)for(auto& row:plane)for(auto& a:row)value(p,a);
  for(auto& plane:C)for(auto& row:plane)for(auto& a:row)gradient(p,a);
  for(auto& row:Ricci)for(auto a:row)*p++=a;
  *p++=R;value(p,K);gradient(p,K);
  for(auto& row:M)for(auto& a:row)value(p,a);
  for(auto& row:M)for(auto& a:row)gradient(p,a);
  for(auto& row:Mup)for(auto& a:row)value(p,a);
  for(auto& row:Mup)for(auto& a:row)gradient(p,a);
  for(double a:div)*p++=a;
  value(p,psi);gradient(p,psi);hessian(p,psi);
  value(p,F);gradient(p,F);hessian(p,F);
  if(p-out!=width)return -2;
  for(int i=0;i<width;++i)if(!std::isfinite(out[i]))return hispid::geometry_nonfinite;
  return hispid::geometry_ok;
}
}

extern "C" int hyperboloidal_hispid_width(){return width;}
extern "C" int hyperboloidal_hispid_abi(){return 3;}
// Holes use the original API's physical units and lab velocities. points use
// compact coordinates x=k X. All outputs have compact derivative slots last.
extern "C" int hyperboloidal_hispid_sample(std::size_t count,const double*xyz,
    double k,const HiSpID_Hole*holes,int nholes,const double*orbital_momenta,const double*windows,
    int isolated,int scalar_sum,int companion_rational4,double*out,int*status){
  if(!(k>0)||nholes<1||nholes>2)return -1;
  if(companion_rational4){
    const double L=.5*(windows[2]+windows[3]);
    if(!(L>0)||!std::isfinite(L))return -1;
    if(nholes==2){
      double separation2=0;
      for(int j=0;j<3;++j){double d=holes[0].center[j]-holes[1].center[j];separation2+=d*d;}
      if(!(separation2>0)||!std::isfinite(separation2))return -1;
    }
  }
  #pragma omp parallel for schedule(static) num_threads(hyperboloidal_cpu_threads()) if(count >= 512)
  for(std::size_t n=0;n<count;++n){
    int s=point(xyz+3*n,k,holes,nholes,orbital_momenta,windows[0],windows[1],windows[2],windows[3],isolated!=0,scalar_sum!=0,companion_rational4!=0,out+width*n,0.0,0);
    status[n]=s;
  }
  return 0;
}

extern "C" int hyperboloidal_hispid_sample_boosted(std::size_t count,const double*xyz,
    double k,const HiSpID_Hole*holes,int nholes,const double*orbital_momenta,const double*windows,
    int isolated,int scalar_sum,int companion_rational4,double boost_blend_radius,
    int boost_blend_profile,double*out,int*status){
  if(!(k>0)||nholes<1||nholes>2)return -1;
  if(boost_blend_profile<0||boost_blend_profile>2)return -1;
  if(!std::isfinite(boost_blend_radius)||boost_blend_radius<0.0)return -1;
  if(boost_blend_profile>0&&!(boost_blend_radius>0.0))return -1;
  if(companion_rational4){
    const double L=.5*(windows[2]+windows[3]);
    if(!(L>0)||!std::isfinite(L))return -1;
    if(nholes==2){
      double separation2=0;
      for(int j=0;j<3;++j){double d=holes[0].center[j]-holes[1].center[j];separation2+=d*d;}
      if(!(separation2>0)||!std::isfinite(separation2))return -1;
    }
  }
  #pragma omp parallel for schedule(static) num_threads(hyperboloidal_cpu_threads()) if(count >= 512)
  for(std::size_t n=0;n<count;++n){
    int s=point(xyz+3*n,k,holes,nholes,orbital_momenta,windows[0],windows[1],windows[2],windows[3],
                isolated!=0,scalar_sum!=0,companion_rational4!=0,out+width*n,
                boost_blend_radius,boost_blend_profile,false);
    status[n]=s;
  }
  return 0;
}

extern "C" int hyperboloidal_hispid_sample_bowen_york(std::size_t count,const double*xyz,
    double k,const HiSpID_Hole*holes,int nholes,const double*orbital_momenta,const double*windows,
    int isolated,double*out,int*status){
  if(!(k>0)||nholes<1||nholes>2)return -1;
  #pragma omp parallel for schedule(static) num_threads(hyperboloidal_cpu_threads()) if(count >= 512)
  for(std::size_t n=0;n<count;++n){
    int s=point(xyz+3*n,k,holes,nholes,orbital_momenta,windows[0],windows[1],windows[2],windows[3],
                isolated!=0,true,false,out+width*n,0.0,0,true);
    status[n]=s;
  }
  return 0;
}
