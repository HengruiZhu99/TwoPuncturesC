#ifndef Z4C_FASTFLOW_SURFACE_HPP_
#define Z4C_FASTFLOW_SURFACE_HPP_
#include <array>
#include <vector>
#include "utils/spherical_harm.hpp"

// A copy of an accepted FastFlow surface, using exactly its real-harmonic basis.
// Bounds avoid harmonic evaluation away from the narrow surface band.
struct FastFlowSurface {
  int lmax=-1;
  std::array<Real,3> center{};
  std::vector<Real> a0,ac,as;
  Real lower=0,upper=0;
  bool Valid()const{return lmax>=1 && a0.size()==size_t(lmax+1) && ac.size()==size_t((lmax+1)*(lmax+1)) && as.size()==ac.size();}
  void Bound(){
    Real nonconstant=0;const Real mean=a0.at(0)/std::sqrt(4*M_PI);
    for(int l=1;l<=lmax;++l){const Real bound=std::sqrt((2*l+1)/(4*M_PI));
      nonconstant+=std::abs(a0[l])*bound;
      for(int m=1;m<=l;++m){const int k=lmindex(l,m,lmax);nonconstant+=std::sqrt(2.)*(std::abs(ac[k])+std::abs(as[k]))*bound;}}
    lower=std::max(Real(0),mean-nonconstant);upper=mean+nonconstant;
  }
  Real Radius(Real theta,Real phi)const{
    Real r=0;
    for(int l=0;l<=lmax;++l){Real re,im;SphericalHarm(&re,&im,l,0,theta,phi);r+=a0[l]*re;
      for(int m=1;m<=l;++m){SphericalHarm(&re,&im,l,m,theta,phi);const int k=lmindex(l,m,lmax);r+=std::sqrt(2.)*(ac[k]*re+as[k]*im);}}
    return r;
  }
  bool Outside(const Real*x)const{
    const Real dx=x[0]-center[0],dy=x[1]-center[1],dz=x[2]-center[2],r=std::sqrt(dx*dx+dy*dy+dz*dz);
    if(r>upper)return true;
    if(r<=lower || r==0)return false;
    return r>Radius(std::acos(std::clamp(dz/r,Real(-1),Real(1))),std::atan2(dy,dx));
  }
};
#endif
