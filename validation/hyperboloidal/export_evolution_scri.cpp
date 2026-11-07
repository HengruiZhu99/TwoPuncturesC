// Host-only audit of CURRENT production continuum/scri kernels, not mesh rows.
#include "athena.hpp"
#include "z4c/hyperboloidal/central_z4c_configuration.hpp"
#include "z4c/hyperboloidal/current_spherical.hpp"
#include "z4c/hyperboloidal/stationary_gauge_reference.hpp"
#include <iomanip>
#include <iostream>
namespace h=z4c::hyperboloidal;
namespace s=h::current_spherical;
void array(const char*name,const s::State&a){std::cout<<",\""<<name<<"\":[";
 for(int i=0;i<s::count;++i){if(i)std::cout<<',';std::cout<<a[i];}std::cout<<']';}
int main(){try{
 h::CentralZ4cConfiguration cfg;cfg.compact_slicing_end=.97;
 auto p=cfg.Resolve().gauge;p.separated_shift_speeds=false;p.outer_lapse_damping=.25;p.Validate();
 h::StationaryGaugeReference source(p);
 std::cout<<std::setprecision(17);
 double r;
 while(std::cin>>r){s::State q{},d{},dd{};
  for(double&v:q)if(!(std::cin>>v))throw std::runtime_error("incomplete values");
  for(double&v:d)if(!(std::cin>>v))throw std::runtime_error("incomplete first jets");
  for(double&v:dd)if(!(std::cin>>v))throw std::runtime_error("incomplete second jets");
  const auto j=s::Lift(r,q.data(),d.data(),dd.data());const double x[3]{r,0,0};
  const auto parts=s::Evaluate(x,j,p,source.At(r));
  const auto constraints=h::EvolvedConstraints(j.u,parts.omega);
  std::cout<<"{\"r\":"<<r<<",\"hamiltonian\":"<<constraints.hamiltonian
    <<",\"momentum_radial\":"<<constraints.momentum[0]
    <<",\"null_residual\":"<<constraints.null_residual;
  array("regular",parts.regular);array("pole",parts.pole);array("traces",parts.trace);
  if(r==1){const auto dual=h::TensorPoleNormalJet(j.u,parts.omega,x,x,p.kappa1,p.kappa2,
      1.,p.outer_lapse_damping,true,true);
   auto normal=s::Pack(h::TensorScriLimit(h::Z4cRHS<double>{},dual,1.));
   normal[s::alpha]=dual.lapse.derivative;normal[s::driver]=normal[s::lambda];
   normal[s::beta]=-p.restoring*(d[s::beta]+1);
   s::State unpenalized{};
   for(int f=0;f<s::count;++f)unpenalized[f]=parts.regular[f]-normal[f];
   double required_D=0,clock=0;
   const auto rate=s::ScriRate(j,parts,normal,1.,1.,p,required_D,clock);
   const double auxiliary_rhs=rate[s::lambda]-p.damping*q[s::driver]
       +q[s::beta]*(d[s::driver]-d[s::lambda]);
   array("normal_pole",normal);array("unpenalized_limit",unpenalized);array("scri_rate",rate);
   std::cout<<",\"clock_defect\":"<<clock<<",\"required_D\":"<<required_D
    <<",\"algebraic_D_defect\":"<<q[s::driver]-required_D
    <<",\"differential_D_defect\":"<<rate[s::driver]-auxiliary_rhs
    <<",\"unprojected_shift_limit\":"<<parts.regular[s::beta]-normal[s::beta];
  }
  std::cout<<"}\n";
 }
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
