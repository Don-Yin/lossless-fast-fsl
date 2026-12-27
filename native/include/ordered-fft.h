#pragma once
#include <armadillo>
#include <cmath>
#include <vector>
#include <complex>
#include <map>
#include <memory>
#include <iostream>
#ifndef FFT_LANES
#define FFT_LANES 4
#endif
namespace ordered_fft {
using uword=arma::uword;
using arma::arma_bktprint;
using Vec=double __attribute__((vector_size(FFT_LANES*8)));
struct Packed {
 Vec r{},i{};
 Packed()=default;
 Packed(Vec re,Vec im):r(re),i(im){}
 Vec real()const{return r;} Vec imag()const{return i;}
 Packed& operator+=(const Packed& b){r+=b.r;i+=b.i;return *this;}
 Packed& operator*=(double x){r*=x;i*=x;return *this;}
};
inline Packed operator+(Packed a,const Packed& b){return a+=b;}
inline Packed operator-(const Packed& a,const Packed& b){return {a.r-b.r,a.i-b.i};}
inline Packed operator*(double s,const Packed& a){return {s*a.r,s*a.i};}
inline Packed operator*(const Packed& a,const std::complex<double>& b){
 #if defined(__clang__)
 #pragma clang fp contract(off)
 #endif
 return {a.r*b.real()-a.i*b.imag(),a.r*b.imag()+a.i*b.real()};
}
template<class T>class podarray {
 std::vector<T> values;
public:
 void set_size(uword n){values.resize(n);}
 void set_min_size(uword n){if(values.size()<n)values.resize(n);}
 T* memptr(){return values.data();} const T* memptr()const{return values.data();}
 T& operator[](uword i){return values[i];}const T& operator[](uword i)const{return values[i];}
};
#include "ordered-kissfft.h"
template<bool inverse>fft_engine_kissfft<Packed,inverse>& worker(int n){
 static thread_local std::map<int,std::unique_ptr<fft_engine_kissfft<Packed,inverse>>> workers;
 auto& p=workers[n];
 if(!p){p=std::make_unique<fft_engine_kissfft<Packed,inverse>>(n);(void)0;}
 return *p;
}
template<bool inverse>void transform(int n,Packed* output,const Packed* input){
 if(n==1)output[0]=input[0];else worker<inverse>(n).run(output,input);
 if constexpr(inverse){const double scale=1.0/double(n);for(int k=0;k<n;++k)output[k]*=scale;}
}
template<bool inverse>void transform_real(int n,Packed* output,const Packed* input){
 if(n==1)output[0]=input[0];else worker<inverse>(n).run_real(output,input);
 if constexpr(inverse){const double scale=1.0/double(n);for(int k=0;k<n;++k)output[k]*=scale;}
}
template<bool inverse>fft_engine_kissfft<Packed,inverse,true>& worker_wfta(int n){
 static thread_local std::map<int,std::unique_ptr<fft_engine_kissfft<Packed,inverse,true>>> workers;
 auto& p=workers[n];
 if(!p){p=std::make_unique<fft_engine_kissfft<Packed,inverse,true>>(n);}
 return *p;
}
template<bool inverse>void transform_wfta(int n,Packed* output,const Packed* input){
 if(n==1)output[0]=input[0];else worker_wfta<inverse>(n).run(output,input);
 if constexpr(inverse){const double scale=1.0/double(n);for(int k=0;k<n;++k)output[k]*=scale;}
}
}
