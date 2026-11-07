// Read-only native oracle. Build with -I<hyperboloidal>/src; no Kokkos needed.
// Geometry comes from the production header; the local frame/gauge conversion
// reproduces api.cpp and is source-hash pinned by the Python test.
#include "z4c/hyperboloidal/native_wormhole.hpp"
#include <iomanip>
#include <iostream>

int main(int argc, char **argv) {
  try {
    using N = z4c::hyperboloidal::NativeWormhole;
    const double tolerance = argc > 1 ? std::stod(argv[1]) : 2e-13;
    const double end = argc > 2 ? std::stod(argv[2]) : .97;
    N native(1./3., tolerance, 20, 40, N::TransitionProfile::polynomial_c6, end);
    const double a = native.InnerRadius(), outer = a+.25*(1-a), begin = a+.35*(1-a);
    const double c = std::sqrt(.42*native.IsotropicScale())/6;
    std::cout << std::setprecision(17);
    std::cout << "# r0 k shape c join_residual\n# " << a << ' ' << native.IsotropicScale()
              << ' ' << native.CompactShape() << ' ' << c << ' ' << native.CompactJoinResidual() << '\n';
    std::cout << "r,omega,domega,ddomega,phi,chi,Abar_rr,K,q,lapse,shift,R\n";
    double r;
    while (std::cin >> r) {
      const auto n = native.Point(r);
      double o = .42, op = 0, opp = 0;
      if (r >= outer) { o=(1-r)*(1+r)/2; op=-r; opp=-1; }
      else if (r > a) {
        const double width=outer-a, z=(r-a)/width, t=std::min(z,1-z);
        const double p=std::pow(t,7)*(1716+t*(-9009+t*(20020+t*(-24024+t*(16380+t*(-6006+924*t))))));
        const double s=z<=.5?p:1-p, sp=12012*std::pow(z*(1-z),6)/width;
        const double spp=72072*std::pow(z*(1-z),5)*(1-2*z)/(width*width);
        const double delta=(1-r*r)/2-.42;
        o=.42+s*delta; op=sp*delta-s*r; opp=spp*delta-2*sp*r-s;
      }
      double chi=1, Ar=0, alpha=1, beta=-1, q=0;
      if (r < 1) {
        const double old=(1-r)*(1+r)/2, ratio=o/old;
        chi=n.chi/(ratio*ratio); Ar=n.ar/ratio; alpha=n.lapse*ratio; beta=0;
        if (r > a) {
          const double S=-n.trace/3+old*n.ar/2;
          const double stationary=o*std::sqrt(1-2/(3*n.areal)+n.areal*n.areal*S*S);
          const double z=std::clamp((r-a)/(begin-a),0.,1.);
          const double blend=std::pow(z,5)*(126+z*(-420+z*(540+z*(-315+70*z))));
          alpha=(1-blend)*alpha+blend*stationary; beta=-S*r;
        }
        q=Ar/(o*o*std::pow(chi,1.5));
      }
      std::cout << r << ',' << o << ',' << op << ',' << opp << ',' << std::pow(chi,-.25)
                << ',' << chi << ',' << Ar << ',' << n.trace << ',' << q
                << ',' << alpha << ',' << beta << ',' << n.areal << '\n';
    }
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
