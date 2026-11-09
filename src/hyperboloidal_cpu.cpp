// Host kernels for the existing spectral CTT scheme. No changed equations,
// basis, precision, boundary rows, symmetry assumptions or reduction across points.
#include <cstddef>
#include "hyperboloidal_cpu_threads.hpp"

extern "C" int hyperboloidal_cpu_abi() { return 1; }
extern "C" int hyperboloidal_cpu_thread_count() { return hyperboloidal_cpu_threads(); }

extern "C" void hyperboloidal_assemble(
    std::size_t n, int nm, int nc, int repeat, int order,
    const double* p0, const double* pt, const double* pe,
    const double* ptt, const double* pte, const double* pee,
    const double* gt, const double* ge, const double* ht, const double* he,
    const double* bv, const double* bg, const double* bh,
    double* value, double* grad, double* hess) {
  #pragma omp parallel for schedule(static) num_threads(hyperboloidal_cpu_threads()) if(n >= 512)
  for (std::size_t p=0; p<n; ++p) {
    for (int c=0; c<nc; ++c) {
      double v=0, g[3]={}, h[9]={};
      for (int m=0; m<nm; ++m) {
        const auto a=((p/repeat)*nm+m)*nc+c;
        const auto b=p*nm+m;
        double pg[3];
        for (int i=0; i<3; ++i) pg[i]=pt[a]*gt[p*3+i]+pe[a]*ge[p*3+i];
        v+=bv[b]*p0[a];
        for (int i=0; i<3; ++i) {
          g[i]+=bv[b]*pg[i]+p0[a]*bg[b*3+i];
          if (order==2) for (int j=0; j<3; ++j) {
            const int ij=3*i+j;
            double ph=pt[a]*ht[p*9+ij]+pe[a]*he[p*9+ij]
                +ptt[a]*(gt[p*3+i]*gt[p*3+j])
                +pee[a]*(ge[p*3+i]*ge[p*3+j])
                +pte[a]*(gt[p*3+i]*ge[p*3+j]+ge[p*3+i]*gt[p*3+j]);
            h[ij]+=bv[b]*ph+p0[a]*bh[b*9+ij]
                +bg[b*3+i]*pg[j]+pg[i]*bg[b*3+j];
          }
        }
      }
      const auto q=p*nc+c;
      value[q]=v;
      for(int i=0;i<3;++i) grad[q*3+i]=g[i];
      if(order==2) for(int ij=0;ij<9;++ij) hess[q*9+ij]=h[ij];
    }
  }
}

extern "C" void hyperboloidal_longitudinal(
    std::size_t n,const double* inverse,const double* dinverse,
    const double* gamma,const double* dgamma,const double* W,
    const double* first,const double* second,double* Lout,double* divout) {
  #pragma omp parallel for schedule(static) num_threads(hyperboloidal_cpu_threads()) if(n >= 512)
  for(std::size_t p=0;p<n;++p) {
    const auto inv=inverse+9*p; const auto di=dinverse+27*p;
    const auto G=gamma+27*p; const auto dG=dgamma+81*p;
    const auto w=W+3*p; const auto f=first+9*p; const auto s=second+27*p;
    double cov[9],dcov[27],one[9],done[27],L[9],dL[27];
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
      double a=0; for(int k=0;k<3;++k) a+=G[(i*3+j)*3+k]*w[k];
      cov[i*3+j]=f[i*3+j]+a;
      for(int m=0;m<3;++m) {
        double a=0,b=0;
        for(int k=0;k<3;++k) {a+=dG[((i*3+j)*3+k)*3+m]*w[k]; b+=G[(i*3+j)*3+k]*f[k*3+m];}
        dcov[(i*3+j)*3+m]=s[(i*3+j)*3+m]+a+b;
      }
    }
    const double div=cov[0]+cov[4]+cov[8];
    double dd[3];for(int m=0;m<3;++m) dd[m]=dcov[m]+dcov[12+m]+dcov[24+m];
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
      double a=0;for(int k=0;k<3;++k) a+=cov[i*3+k]*inv[j*3+k];
      one[i*3+j]=a;
      for(int m=0;m<3;++m) {
        double a=0,b=0;for(int k=0;k<3;++k) {a+=dcov[(i*3+k)*3+m]*inv[j*3+k]; b+=cov[i*3+k]*di[(j*3+k)*3+m];}
        done[(i*3+j)*3+m]=a+b;
      }
    }
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
      L[i*3+j]=one[i*3+j]+one[j*3+i]-(2./3.)*div*inv[i*3+j];
      Lout[p*9+i*3+j]=L[i*3+j];
      for(int m=0;m<3;++m) dL[(i*3+j)*3+m]=done[(i*3+j)*3+m]+done[(j*3+i)*3+m]
          -(2./3.)*(dd[m]*inv[i*3+j]+div*di[(i*3+j)*3+m]);
    }
    for(int i=0;i<3;++i) {
      double a=0,b=0,c=0;
      for(int j=0;j<3;++j) {
        a+=dL[(i*3+j)*3+j];
        for(int k=0;k<3;++k) {b+=G[(i*3+j)*3+k]*L[k*3+j]; c+=G[(j*3+j)*3+k]*L[i*3+k];}
      }
      divout[p*3+i]=a+b+c;
    }
  }
}

extern "C" void hyperboloidal_tensor_product(std::size_t n,const double* metric,
    const double* A,const double* B,double* out) {
  #pragma omp parallel for schedule(static) num_threads(hyperboloidal_cpu_threads()) if(n >= 512)
  for(std::size_t p=0;p<n;++p) {
    const auto h=metric+9*p;const auto a=A+9*p;const auto b=B+9*p;
    double hb[9]={},lower[9]={},v=0;
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) for(int k=0;k<3;++k) hb[i*3+j]+=h[i*3+k]*b[k*3+j];
    for(int i=0;i<3;++i) for(int j=0;j<3;++j) for(int k=0;k<3;++k) lower[i*3+j]+=hb[i*3+k]*h[j*3+k];
    for(int i=0;i<9;++i) v+=a[i]*lower[i];
    out[p]=v;
  }
}
