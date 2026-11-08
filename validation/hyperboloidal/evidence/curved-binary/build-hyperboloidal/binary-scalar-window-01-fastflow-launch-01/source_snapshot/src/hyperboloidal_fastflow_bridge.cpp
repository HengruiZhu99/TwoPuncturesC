// Thin C ABI for the production FastFlow external geometry callback.
// The finder, spherical harmonics, quadrature, flow, and spin integrals are
// compiled directly from the production checkout; none is reimplemented.
#include "globals.hpp"
#include "parameter_input.hpp"
#include "z4c/fastflow.hpp"
#include <chrono>
#include <cstring>
#include <iomanip>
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
int hyperboloidal_fastflow_find(const double*center,double radius,int lmax,
    int ntheta,int iterations,double flow_alpha,double expansion_tolerance,
    double mass_tolerance,double seconds,long long maximum_samples,
    const char*prefix,horizon_callback callback,void*user,double*out,
    char*error,int error_size){
  std::lock_guard<std::mutex> guard(lock);
  try{
    if(!(radius>0&&seconds>0&&maximum_samples>0)||!callback)
      throw std::invalid_argument("invalid finder radius, budget, or callback");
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
      <<"\nflow=standard\nflow_iterations_0="<<iterations
      <<"\nflow_alpha_beta_const_0="<<flow_alpha<<"\ninitial_radius_0="<<radius
      <<"\nmass_tol_0="<<mass_tolerance<<"\nexpansion_rms_tol_0="<<expansion_tolerance
      <<"\nhmean_tol_0=1e8\nstart_time_0=0\nstop_time_0=1\noutput_ylm=true\n"
      <<"center_x_0="<<center[0]<<"\ncenter_y_0="<<center[1]<<"\ncenter_z_0="<<center[2]<<'\n';
    std::istringstream stream(input.str());pin.LoadFromStream(stream);
    const auto start=std::chrono::steady_clock::now();long long count=0;
    FastFlow finder(nullptr,&pin,0,[&](const Real*x,z4c::HorizonGeometry<Real>&q){
      if(++count>maximum_samples||std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>seconds)
        throw std::runtime_error("FastFlow callback sample/wall budget exceeded");
      double point[3]={x[0],x[1],x[2]},values[45];
      if(callback(point,values,user)!=0)throw std::runtime_error("physical geometry callback failed");
      q.valid=true;
      for(int i=0;i<3;++i)for(int j=0;j<3;++j){q.metric[i][j]=values[3*i+j];q.curvature[i][j]=values[9+3*i+j];
        for(int k=0;k<3;++k)q.derivative[k][i][j]=values[18+9*i+3*j+k];}
      return true;
    });
    finder.Find(0,0);const auto r=finder.GetResult();
    if(r.found)finder.Write(0,0);
    const double values[]={double(r.found),double(r.complete_surface),double(r.iterations),r.area,
      r.areal_radius,r.irreducible_mass,r.mass,r.mean_radius,r.min_radius,r.expansion_rms,
      r.expansion_mean,r.last_expansion_rms,r.last_mean_radius,r.last_max_radius,double(count),
      std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()};
    std::copy(values,values+16,out);return 0;
  }catch(const std::exception&e){if(error_size>0){std::strncpy(error,e.what(),error_size-1);error[error_size-1]=0;}return 1;}
}
void hyperboloidal_fastflow_finalize(){
  std::lock_guard<std::mutex> guard(lock);
  if(own_kokkos&&Kokkos::is_initialized()){Kokkos::finalize();own_kokkos=false;}
  #if MPI_PARALLEL_ENABLED
    int finalized=0;MPI_Finalized(&finalized);if(own_mpi&&!finalized){MPI_Finalize();own_mpi=false;}
  #endif
}
}
