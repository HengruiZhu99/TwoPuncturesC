// Two full CPU production RHS evaluations on the actual N12/SMR topology.
// No timestep is taken. Input fields are sampled externally at these nodes.
#include "athena.hpp"
#include "refined_configuration.hpp"
#include "endpoint_policy/static_mesh.hpp"
#include "z4c/hyperboloidal/spherical_transfer_3d.hpp"
#include <filesystem>
#include <iostream>
namespace h=z4c::hyperboloidal;namespace fs=std::filesystem;
using V=std::vector<double>;
void save(const fs::path&p,const V&v){std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(v.data()),v.size()*8);if(!f)throw std::runtime_error("write failed: "+p.string());}
V read(const fs::path&p,size_t n){V v(n);std::ifstream f(p,std::ios::binary|std::ios::ate);if(!f||size_t(f.tellg())!=8*n)throw std::runtime_error("bad input shape: "+p.string());f.seekg(0);f.read(reinterpret_cast<char*>(v.data()),8*n);if(!f)throw std::runtime_error("read failed");return v;}
struct Result {V rhs,edge,diagnostics;double clock=0,normal=0,null=0,differential=0,pole=0,trace=0;};
double geometry_max(const h::Z4cRHS<double>&a){double m=std::max({std::abs(a.chi),std::abs(a.trace),std::abs(a.theta)});for(int i=0;i<3;++i){m=std::max(m,std::abs(a.lambda[i]));for(int j=0;j<3;++j)m=std::max({m,std::abs(a.metric[i][j]),std::abs(a.a[i][j])});}return m;}
Result evaluate(h::SphericalTransfer3D&e,const V&volume,const V&surface,const fs::path&out,const std::string&name){
 e.state=volume;e.scri.values=surface;e.Materialize(e.state);std::fill(e.correction.begin(),e.correction.end(),0);
 Result result;result.rhs=e.RHS3D(e.state,0.,result.edge);result.clock=e.clock;result.normal=e.normal_defect;
 auto residual=e.Residuals(e.state);result.diagnostics.resize(12*e.scri.rows.size());
 for(size_t p=0;p<e.scri.rows.size();++p){const auto&row=e.scri.rows[p];const auto j=e.EdgeJet(p,residual.first,residual.second,true);
  const auto u=e.PhysicalJet(row.geometry.x,j);const auto b=e.Boundary(p,j);const auto D=e.VectorJetAt(j,25);
  auto omega=e.parameters.profile.At(row.geometry.x);omega.omega=0;h::SetStationaryOmegaNormal(u.alpha.value,u.beta.value,u.alpha.d,u.beta.d,omega);
  auto parts=h::ConformalRHS(u,omega,e.parameters.kappa1,e.parameters.kappa2);
  if(!h::HyperbolicDamping(row.geometry.x,u,omega,parts,e.parameters))throw std::runtime_error("invalid audit pole");
  const auto traces=h::ScriRegularityTraces(u,omega);const auto geo=h::Geometry(u.metric);
  double Q=0;for(int a=0;a<3;++a)for(int c=0;c<3;++c)Q+=geo.inverse[a][c]*row.geometry.x[a]*row.geometry.x[c];
  const double pole=geometry_max(parts.pole),trace=std::max({geometry_max(traces),std::abs(u.chi.value-1/Q),std::abs(u.trace.value+3),std::abs(u.theta.value)});
  result.pole=std::max(result.pole,pole);result.trace=std::max(result.trace,trace);
  auto*d=&result.diagnostics[12*p];d[0]=b.clock;
  for(int a=0;a<3;++a){double functional=0,transport=0;
   for(int i=0;i<5;++i){const int donor=e.grid.ActiveIndex(row.block,e.grid.n-5+i,row.j,row.k);functional+=e.OutgoingWeight(i)*(result.rhs[31*donor+25+a]-result.rhs[31*donor+15+a]);}
   for(int k=0;k<3;++k)transport+=u.beta.value[k]*(D.d[k][a]-u.lambda.d[k][a]);
   d[1+a]=b.defect[a];d[4+a]=functional-transport+e.parameters.damping*D.value[a];
   result.differential=std::max(result.differential,std::abs(d[4+a]));}
  d[7]=e.NullResidual(row.geometry.x,&e.scri.values[31*p]);d[8]=pole;d[9]=trace;d[10]=row.radial_spacing;
  for(int a=0;a<3;++a)d[11]=std::max(d[11],std::abs(e.correction[3*p+a]));result.null=std::max(result.null,d[7]);
 }
 save(out/(name+"-boundary-diagnostics.bin"),result.diagnostics);
 save(out/(name+"-boundary-materialized.bin"),e.scri.values);
 save(out/(name+"-rhs.bin"),result.rhs);save(out/(name+"-boundary-rhs.bin"),result.edge);
 std::cout<<name<<" RHS complete clock="<<result.clock<<" normal="<<result.normal<<std::endl;
 return result;
}
void summary(std::ostream&out,const char*name,const Result&r){out<<'"'<<name<<"\":{\"clock\":"<<r.clock<<",\"normal_defect\":"<<r.normal<<",\"null\":"<<r.null<<",\"differential_D\":"<<r.differential<<",\"pole\":"<<r.pole<<",\"trace\":"<<r.trace<<'}';}
int main(int argc,char**argv){Kokkos::initialize(argc,argv);int status=0;try{
 if(argc!=3)throw std::invalid_argument("configuration output-directory");const fs::path out=argv[2];
 hyperbolic_reproduction::RefinedConfiguration cfg;cfg.Load(argv[1],hyperbolic_reproduction::ContinuousCoreMesh(12));
 if(cfg.core_subdivisions!=3||cfg.smr_levels!=1||cfg.gauge.separated_shift_speeds||cfg.compact_slicing_end!=.97)throw std::runtime_error("unexpected current topology/gauge configuration");
 auto mesh=EndpointStaticMesh(cfg,12);mesh.ghosts=4;mesh.outer_radial_endpoint_grid=true;
 std::cout<<"Constructing complete N12 SMR mesh"<<std::endl;
 h::SphericalTransfer3D e(std::move(mesh),cfg.gauge);e.workers=8;e.ko=.1;
 e.deadline=std::chrono::steady_clock::now()+std::chrono::seconds(480);
 const V native=e.state,native_surface=e.scri.values;
 V positions(3*e.grid.active.size()),surface(3*e.scri.rows.size()),metadata(5*e.grid.active.size());
 int cartesian=0,shells=0;for(const auto&b:e.grid.mesh.blocks){if(b.face<0)++cartesian;else++shells;}
 for(size_t p=0;p<e.grid.active.size();++p){for(int a=0;a<3;++a)positions[3*p+a]=e.grid.geometry[p].x[a];const auto&c=e.grid.cells[p];const auto&b=e.grid.mesh.blocks[c.block];
  metadata[5*p]=c.block;metadata[5*p+1]=b.face;metadata[5*p+2]=b.layer;metadata[5*p+3]=c.i;metadata[5*p+4]=e.Radius(e.grid.geometry[p].x);}
 for(size_t p=0;p<e.scri.rows.size();++p)for(int a=0;a<3;++a)surface[3*p+a]=e.scri.rows[p].geometry.x[a];
 save(out/"coordinates.bin",positions);save(out/"surface-coordinates.bin",surface);save(out/"metadata.bin",metadata);
 save(out/"native-fields.bin",native);save(out/"native-boundary.bin",native_surface);
 std::ofstream(out/"topology.json")<<"{\"n\":12,\"cartesian_leaf_blocks\":"<<cartesian<<",\"shell_blocks\":"<<shells<<",\"volume_points\":"<<e.grid.active.size()<<",\"surface_points\":"<<e.scri.rows.size()<<",\"surface_radial_nodes\":"<<e.scri.radial_nodes<<",\"outer_radial_endpoint_grid\":true,\"ko\":0.1,\"evolutions\":0}\n";
 std::ofstream(out/"configuration.txt")<<cfg.identity<<'\n';
 std::cout<<"READY "<<e.grid.active.size()<<' '<<e.scri.rows.size()<<std::endl;
 std::string command;std::cin>>command;if(command!="RUN")throw std::runtime_error("expected RUN after external export");
 const auto solved=read(out/"solved-fields.bin",native.size()),solved_surface=read(out/"solved-boundary.bin",native_surface.size());
 const auto baseline=evaluate(e,native,native_surface,out,"native");
 const auto candidate=evaluate(e,solved,solved_surface,out,"solved");
 std::ofstream report(out/"coupled-result.json");report<<std::setprecision(17)<<'{';summary(report,"native",baseline);report<<',';summary(report,"solved",candidate);report<<",\"rhs_calls\":"<<e.calls<<",\"evolutions\":0}\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';status=1;}
 Kokkos::finalize();return status;}
