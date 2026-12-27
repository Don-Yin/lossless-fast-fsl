#ifdef _OPENMP
#include <omp.h>
#endif
#pragma once
// Share immutable one-dimensional spline geometry across all displacement components.
#include "basisfield/splinefield.h"
#include "newimage/newimageall.h"
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <iostream>

namespace research_wide {
using Vec=double __attribute__((vector_size(32)));
struct AxisPoint {unsigned first,last;std::vector<double> weights;};
inline void fill(const std::vector<std::shared_ptr<BASISFIELD::basisfield>>& fields,
                 const NEWIMAGE::volume4D<float>* cached_interior,
                 NEWIMAGE::volume4D<float>& out,unsigned xoff,unsigned yoff,unsigned zoff){
 #pragma clang fp contract(off)
 if(fields.size()!=3 || out.tsize()!=3)throw std::invalid_argument("Three displacement fields required");
 const auto* prototype=dynamic_cast<const BASISFIELD::splinefield*>(fields[0].get());
 if(!prototype || prototype->Order()!=3)throw std::invalid_argument("Cubic spline field required");
 const std::array<unsigned,3> shape{prototype->FieldSz_x(),prototype->FieldSz_y(),prototype->FieldSz_z()};
 const std::array<unsigned,3> csz{prototype->CoefSz_x(),prototype->CoefSz_y(),prototype->CoefSz_z()};
 const std::array<unsigned,3> knots{prototype->Ksp_x(),prototype->Ksp_y(),prototype->Ksp_z()};
 const std::array<unsigned,3> offsets{xoff,yoff,zoff};
 const std::array<unsigned,3> size{static_cast<unsigned>(out.xsize()),static_cast<unsigned>(out.ysize()),static_cast<unsigned>(out.zsize())};
 for(unsigned axis=0;axis<3;++axis)if(size[axis]<shape[axis]+offsets[axis])throw std::invalid_argument("Padded image too small");
 std::array<const double*,3> coefficients{};
 for(unsigned d=0;d<3;++d){
  const auto* p=dynamic_cast<const BASISFIELD::splinefield*>(fields[d].get());
  if(!p || p->Order()!=3 || p->FieldSz_x()!=shape[0] || p->FieldSz_y()!=shape[1] || p->FieldSz_z()!=shape[2]
     || p->CoefSz_x()!=csz[0] || p->CoefSz_y()!=csz[1] || p->CoefSz_z()!=csz[2]
     || p->Ksp_x()!=knots[0] || p->Ksp_y()!=knots[1] || p->Ksp_z()!=knots[2]
     || p->Vxs_x()!=prototype->Vxs_x() || p->Vxs_y()!=prototype->Vxs_y() || p->Vxs_z()!=prototype->Vxs_z() || !p->GetCoef())
    throw std::invalid_argument("Inconsistent spline geometry or absent coefficients");
  coefficients[d]=p->GetCoef()->Store();
 }
 std::vector<Vec> packed(static_cast<size_t>(csz[0])*csz[1]*csz[2]);
 #pragma omp parallel for schedule(static)
 for(size_t k=0;k<packed.size();++k)packed[k]=Vec{coefficients[0][k],coefficients[1][k],coefficients[2][k],0};
 std::array<std::vector<AxisPoint>,3> axes;
 for(unsigned d=0;d<3;++d){
  BASISFIELD::Spline1D<double> spline(3,knots[d]);axes[d].resize(size[d]);
  for(unsigned p=0;p<size[d];++p){
   auto& a=axes[d][p];double coordinate=double(p)-double(offsets[d]);
   spline.RangeOfSplines(coordinate,csz[d],a.first,a.last);
   a.weights.resize(a.last-a.first);
   for(unsigned c=a.first;c<a.last;++c)a.weights[c-a.first]=spline.SplineValueAtVoxel(coordinate,c);
  }
 }
 const size_t plane=static_cast<size_t>(size[0])*size[1],count=plane*size[2];
 float* destination=out.nsfbegin();
 const bool use_cached = cached_interior &&
     cached_interior->tsize() == 3 &&
     static_cast<unsigned>(cached_interior->xsize()) == shape[0] &&
     static_cast<unsigned>(cached_interior->ysize()) == shape[1] &&
     static_cast<unsigned>(cached_interior->zsize()) == shape[2];
 if (use_cached) {
  const float* cbase = cached_interior->fbegin();
  const size_t icount = static_cast<size_t>(shape[0]) * shape[1] * shape[2];
  #pragma omp parallel for collapse(3) schedule(static)
  for(unsigned d=0;d<3;++d)for(unsigned z=0;z<shape[2];++z)for(unsigned y=0;y<shape[1];++y)
   std::memcpy(destination+d*count+(z+zoff)*plane+(y+yoff)*size[0]+xoff,
               cbase+d*icount+(static_cast<size_t>(z)*shape[1]+y)*shape[0],shape[0]*sizeof(float));
 } else {
  for(unsigned d=0;d<3;++d){
   NEWIMAGE::volume<float> interior(shape[0],shape[1],shape[2]);
   interior.setdims(fields[d]->Vxs_x(),fields[d]->Vxs_y(),fields[d]->Vxs_z());fields[d]->AsVolume(interior);
   const float* input=interior.fbegin();
   for(unsigned z=0;z<shape[2];++z)for(unsigned y=0;y<shape[1];++y)
    std::memcpy(destination+d*count+(z+zoff)*plane+(y+yoff)*size[0]+xoff,
                input+(static_cast<size_t>(z)*shape[1]+y)*shape[0],shape[0]*sizeof(float));
  }
 }
 const char* option=std::getenv("FNIRT_RESEARCH_WIDE_FMA");
 if(option && std::strcmp(option,"0")!=0)throw std::invalid_argument("Strict wide geometry requires FMA=0");
 const bool fused=false;
 #pragma omp parallel for collapse(2) schedule(static,4)
 for(unsigned z=0;z<size[2];++z)for(unsigned y=0;y<size[1];++y)for(unsigned x=0;x<size[0];++x){
  if(x>=xoff && x<xoff+shape[0] && y>=yoff && y<yoff+shape[1] && z>=zoff && z<zoff+shape[2])continue;
  const auto& ax=axes[0][x];const auto& ay=axes[1][y];const auto& az=axes[2][z];Vec sum{};
  for(unsigned k=az.first;k<az.last;++k)for(unsigned j=ay.first;j<ay.last;++j){
   const double yz=az.weights[k-az.first]*ay.weights[j-ay.first];
   for(unsigned i=ax.first;i<ax.last;++i){
    const double weight=yz*ax.weights[i-ax.first];const Vec factor{weight,weight,weight,weight};
    const Vec c=packed[(static_cast<size_t>(k)*csz[1]+j)*csz[0]+i];
    sum+=c*factor;
   }
  }
  const size_t index=z*plane+y*size[0]+x;
  for(unsigned d=0;d<3;++d)destination[d*count+index]=static_cast<float>(sum[d]);
 }
 std::cerr<<"RESEARCH_WIDE_GEOMETRY shared=3 fused="<<fused<<" dimensions="<<size[0]<<","<<size[1]<<","<<size[2]<<std::endl;
}
}
