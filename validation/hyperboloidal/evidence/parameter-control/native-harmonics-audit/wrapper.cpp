#include "/Users/hz0693/.codex/worktrees/scri-ko01/hyperboloidal/src/utils/spherical_harm.hpp"
extern "C" void evaluate(int l,int m,double theta,double phi,double *o) {
  SphericalHarmSecondDerivs(o,o+1,o+2,o+3,o+4,o+5,o+6,o+7,o+8,o+9,o+10,o+11,l,m,theta,phi);
}
