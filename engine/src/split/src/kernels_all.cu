// The whole kernel world as one translation unit, for the tools/ benches that reach into the kernels' anonymous
// namespaces (hcflat, hcshape, q8s_bench, router_bench, gdn_tc_test): the same sources the strata-split-N targets
// compile as separate objects under src/kernels/. kcommon.cuh's #pragma once makes the shared base appear once.
#include "kernels/kquant.cu"
#include "kernels/kdense.cu"
#include "kernels/kmoe.cu"
#include "kernels/khc.cu"
#include "kernels/kgdn.cu"
#include "kernels/kattn.cu"
#include "kernels/kring.cu"
#include "kernels/kq8split.cu"
