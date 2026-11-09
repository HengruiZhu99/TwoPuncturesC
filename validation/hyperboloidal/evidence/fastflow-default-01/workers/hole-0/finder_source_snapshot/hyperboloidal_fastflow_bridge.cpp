// Thin C ABI for the production FastFlow external geometry callback.
// The finder, spherical harmonics, quadrature, flow, and spin integrals are
// compiled directly from the production checkout; none is reimplemented.
#include "globals.hpp"
#include "parameter_input.hpp"
#include "z4c/fastflow.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace {std::mutex lock;bool own_kokkos=false,own_mpi=false;}
extern "C" {
// callback: Cartesian x -> gamma[9],Kcov[9],dgamma[27] (derivative LAST).
typedef int (*horizon_callback)(const double*,double*,void*);
typedef int (*horizon_batch_callback)(int,const double*,double*,void*);
int hyperboloidal_fastflow_find_v3(const double*center,double radius,int lmax,
    int ntheta,int iterations,double flow_alpha,double expansion_tolerance,
    double mass_tolerance,double seconds,long long maximum_samples,
    const char*prefix,horizon_callback callback,void*user,
    horizon_batch_callback batch_callback,int diagnostics,const char*flow,double*out,
    char*error,int error_size){
  std::lock_guard<std::mutex> guard(lock);
  const double unavailable=std::numeric_limits<double>::quiet_NaN();
  std::fill(out,out+16,unavailable);
  out[0]=out[1]=0;
  try{
    if(!(radius>0&&seconds>0&&maximum_samples>0&&flow_alpha>0)
        ||!std::isfinite(flow_alpha)||!callback)
      throw std::invalid_argument("invalid finder radius, budget, or callback");
    if(!flow||(std::strcmp(flow,"standard")&&std::strcmp(flow,"shear")
              &&std::strcmp(flow,"expansion")))
      throw std::invalid_argument("unknown native FastFlow weighting");
    #if MPI_PARALLEL_ENABLED
      int initialized=0;MPI_Initialized(&initialized);
      if(!initialized){int supplied=0;MPI_Init_thread(nullptr,nullptr,MPI_THREAD_FUNNELED,&supplied);own_mpi=true;}
      MPI_Comm_rank(MPI_COMM_WORLD,&global_variable::my_rank);
      MPI_Comm_size(MPI_COMM_WORLD,&global_variable::nranks);
      if(global_variable::nranks!=1)throw std::runtime_error("standalone callback bridge requires one MPI rank");
    #else
      global_variable::my_rank=0;global_variable::nranks=1;
    #endif
    if(!Kokkos::is_initialized()){Kokkos::initialize();own_kokkos=true;}
    ParameterInput pin;
    std::ostringstream input;
    input<<std::setprecision(17)<<"<job>\nbasename="<<prefix
      <<"\n<fastflow>\nnum_horizons=1\nntheta="<<ntheta<<"\nlmax="<<lmax
      <<"\nflow="<<flow<<"\nflow_iterations_0="<<iterations
      <<"\nflow_alpha_beta_const_0="<<flow_alpha<<"\ninitial_radius_0="<<radius
      <<"\nmass_tol_0="<<mass_tolerance<<"\nexpansion_rms_tol_0="<<expansion_tolerance
      <<"\nhmean_tol_0=1e8\nstart_time_0=0\nstop_time_0=1\noutput_ylm=false\nverbose=true\n"
      <<"center_x_0="<<center[0]<<"\ncenter_y_0="<<center[1]<<"\ncenter_z_0="<<center[2]<<'\n';
    std::istringstream stream(input.str());pin.LoadFromStream(stream);
    const auto start=std::chrono::steady_clock::now();long long count=0;
    bool entered_callback=false;
    FastFlow finder(nullptr,&pin,0,[&](const Real*x,z4c::HorizonGeometry<Real>&q){
      entered_callback=true;
      if(count>=maximum_samples||std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)
        throw std::runtime_error("FastFlow callback sample/wall budget exceeded");
      ++count; // Count callbacks dispatched, excluding the blocked next sample.
      double point[3]={x[0],x[1],x[2]},values[45];
      if(callback(point,values,user)!=0)throw std::runtime_error("physical geometry callback failed");
      q.valid=true;
      for(int i=0;i<3;++i)for(int j=0;j<3;++j){q.metric[i][j]=values[3*i+j];q.curvature[i][j]=values[9+3*i+j];
        for(int k=0;k<3;++k)q.derivative[k][i][j]=values[18+9*i+3*j+k];}
      return true;
    });
    if (batch_callback) finder.SetBatchGeometrySampler([&](int n,const Real*x,
        z4c::HorizonGeometry<Real>*q,int*owned){
      entered_callback=true;
      if(count>=maximum_samples||std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)
        throw std::runtime_error("FastFlow callback sample/wall budget exceeded");
      const int available=std::min<long long>(n,maximum_samples-count);
      std::vector<double> positions(x,x+3*available),values(45*available);
      count+=available;
      if(batch_callback(available,positions.data(),values.data(),user)!=0)
        throw std::runtime_error("physical batch geometry callback failed");
      for(int p=0;p<available;++p){
        q[p].valid=true;owned[p]=1;
        for(int i=0;i<3;++i)for(int j=0;j<3;++j){
          q[p].metric[i][j]=values[45*p+3*i+j];
          q[p].curvature[i][j]=values[45*p+9+3*i+j];
          for(int k=0;k<3;++k)q[p].derivative[k][i][j]=values[45*p+18+9*i+3*j+k];
        }
      }
      if(available<n)throw std::runtime_error("FastFlow callback sample/wall budget exceeded");
    });
    std::ofstream history;
    FastFlow::IterationDiagnostics last_trial{};
    bool have_trial=false;
    auto number=[](std::ostream&s,double value){if(std::isfinite(value))s<<value;else s<<"null";};
    auto array=[&](std::ostream&s,const auto&values){s<<'[';bool first=true;
      for(const auto value:values){if(!first)s<<',';first=false;number(s,value);}s<<']';};
    auto write_trial=[&](std::ostream&s,const FastFlow::IterationDiagnostics&d,bool angular){
      s<<std::setprecision(17)<<"{\"iteration\":"<<d.iteration<<",\"area\":";number(s,d.area);
      s<<",\"expansion_rms\":";number(s,d.expansion_rms);
      s<<",\"expansion_mean\":";number(s,d.expansion_mean);
      s<<",\"spin\":";array(s,d.spin);s<<",\"a0\":";array(s,d.surface.a0);
      s<<",\"ac\":";array(s,d.surface.ac);s<<",\"as\":";array(s,d.surface.as);
      if(angular){s<<",\"theta\":";array(s,d.theta);s<<",\"phi\":";array(s,d.phi);
        s<<",\"weights\":";array(s,d.weights);s<<",\"flow_source\":";array(s,d.flow_source);}
      s<<"}\n";
    };
    if(diagnostics){
      history.open(std::string(prefix)+".iterations.jsonl");
      if(!history)throw std::runtime_error("cannot open FastFlow diagnostic history");
      finder.SetIterationObserver([&](const FastFlow::IterationDiagnostics&d){
        write_trial(history,d,false);history.flush();last_trial=d;have_trial=true;
      });
    }
    // Keep the finder alive when sampling is interrupted. Its constructor
    // initializes charge storage to NaN, and Find resets sampled diagnostics.
    // GetResult.iterations is the current ATTEMPTED iteration; the last_*
    // values describe the preceding fully integrated trial surface.
    std::string failure;
    try{
      finder.Find(0,0);
      if(finder.ah_found)finder.Write(0,0);
    }catch(const std::exception&e){failure=e.what();}
    if(have_trial){std::ofstream angular(std::string(prefix)+".last_trial.json");
      if(!angular)throw std::runtime_error("cannot open FastFlow last trial diagnostic");
      write_trial(angular,last_trial,true);}
    const auto r=finder.GetResult();
    const bool interrupted=!failure.empty();
    const bool found=!interrupted&&r.found;
    // complete_surface can still refer to the preceding iteration if its
    // replacement was interrupted, so never expose it as complete on failure.
    // Charge/current-surface fields are only meaningful for a found horizon.
    const bool have_last=std::isfinite(r.last_expansion_rms)&&r.last_expansion_rms>=0
      &&std::isfinite(r.last_mean_radius)&&r.last_mean_radius>0
      &&std::isfinite(r.last_max_radius)&&r.last_max_radius>0;
    const double values[]={double(found),double(!interrupted&&r.complete_surface),
      (!interrupted||entered_callback)?double(r.iterations):unavailable,
      found?r.area:unavailable,found?r.areal_radius:unavailable,
      found?r.irreducible_mass:unavailable,found?r.mass:unavailable,
      found?r.mean_radius:unavailable,found?r.min_radius:unavailable,
      found?r.expansion_rms:unavailable,found?r.expansion_mean:unavailable,
      have_last?r.last_expansion_rms:unavailable,
      have_last?r.last_mean_radius:unavailable,have_last?r.last_max_radius:unavailable,double(count),
      std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()};
    std::copy(values,values+16,out);
    if(interrupted)throw std::runtime_error(failure);
    return 0;
  }catch(const std::exception&e){if(error_size>0){std::strncpy(error,e.what(),error_size-1);error[error_size-1]=0;}return 1;}
}
// Preserve ABI2's C-flow weighting and callback/budget semantics.
int hyperboloidal_fastflow_find_v2(const double*center,double radius,int lmax,
    int ntheta,int iterations,double flow_alpha,double expansion_tolerance,
    double mass_tolerance,double seconds,long long maximum_samples,
    const char*prefix,horizon_callback callback,void*user,
    horizon_batch_callback batch_callback,int diagnostics,double*out,
    char*error,int error_size){
  return hyperboloidal_fastflow_find_v3(center,radius,lmax,ntheta,iterations,
    flow_alpha,expansion_tolerance,mass_tolerance,seconds,maximum_samples,
    prefix,callback,user,batch_callback,diagnostics,"standard",out,error,error_size);
}
// Retain the original pointwise C ABI, including its exact budget semantics.
int hyperboloidal_fastflow_find(const double*center,double radius,int lmax,
    int ntheta,int iterations,double flow_alpha,double expansion_tolerance,
    double mass_tolerance,double seconds,long long maximum_samples,
    const char*prefix,horizon_callback callback,void*user,double*out,
    char*error,int error_size){
  return hyperboloidal_fastflow_find_v2(center,radius,lmax,ntheta,iterations,
    flow_alpha,expansion_tolerance,mass_tolerance,seconds,maximum_samples,
    prefix,callback,user,nullptr,0,out,error,error_size);
}
void hyperboloidal_fastflow_finalize(){
  std::lock_guard<std::mutex> guard(lock);
  if(own_kokkos&&Kokkos::is_initialized()){Kokkos::finalize();own_kokkos=false;}
  #if MPI_PARALLEL_ENABLED
    int finalized=0;MPI_Finalized(&finalized);if(own_mpi&&!finalized){MPI_Finalize();own_mpi=false;}
  #endif
}
}
