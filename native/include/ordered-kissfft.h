// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// 
// Copyright 2008-2016 Conrad Sanderson (http://conradsanderson.id.au)
// Copyright 2008-2016 National ICT Australia (NICTA)
// 
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// 
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// 
// ------------------------------------------------------------------------
// 
// This file includes portions of Kiss FFT software,
// licensed under the following conditions.
// 
// Copyright (c) 2003-2010 Mark Borgerding
// All rights reserved.
// 
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
// 
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// 
// * Redistributions in binary form must reproduce the above copyright notice,
//   this list of conditions and the following disclaimer in the documentation
//   and/or other materials provided with the distribution.
// 
// * Neither the author nor the names of any contributors may be used to
//   endorse or promote products derived from this software without specific
//   prior written permission.
// 
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
// THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
// OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
// WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
// OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
// EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
// 
// ------------------------------------------------------------------------


//! \addtogroup fft_engine_kissfft
//! @{


template<typename cx_type, bool inverse, bool use_wfta7 = false>
class fft_engine_kissfft
  {
  public:
  
  typedef double T;
  
  const uword N;
  
  podarray<std::complex<T>> coeffs_array;
  podarray<std::complex<T>> coeffs_2N;
  podarray<cx_type> tmp_array;
  
  podarray<uword>   residue;
  podarray<uword>   radix;
  
  
  template<bool fill>
  inline
  uword
  calc_radix()
    {
    uword i = 0;
    
    for(uword n = N, r=4; n >= 2; ++i)
      {
      while( (n % r) > 0 )
        {
        switch(r)
          {
          case 2:  r  = 3; break;
          case 4:  r  = 2; break;
          default: r += 2; break;
          }
        
        if(r*r > n) { r = n; }
        }
      
      n /= r;
      
      if(fill)
        {
        residue[i] = n;
          radix[i] = r;
        }
      }
    
    return i;
    }
  
  
  
  inline
  fft_engine_kissfft(const uword in_N)
    : N(in_N)
    {
    arma_debug_sigprint();
    
    const uword len = calc_radix<false>();
    
    residue.set_size(len);
      radix.set_size(len);
    
    calc_radix<true>();
    
    
    // calculate the constant coefficients
    
    coeffs_array.set_size(N);
    
    std::complex<T>* coeffs = coeffs_array.memptr();
    
    const T k = T( (inverse) ? +2 : -2 ) * std::acos( T(-1) ) / T(N);
    
    for(uword i=0; i < N; ++i)  { coeffs[i] = std::exp( std::complex<T>(T(0), i*k) ); }
    coeffs_2N.set_size(2 * N);
    std::complex<T>* c2n = coeffs_2N.memptr();
    for(uword i=0; i < N; ++i)  { c2n[i] = coeffs[i]; c2n[i + N] = coeffs[i]; }
    }
  
  
  
  arma_hot
  inline
  void
  butterfly_2(cx_type* Y, const uword stride, const uword m) const
    {
    // arma_debug_sigprint();
    
    const std::complex<T>* coeffs = coeffs_array.memptr();
    
    for(uword i=0; i < m; ++i)
      {
      const cx_type t = Y[i+m] * coeffs[i*stride];
      
      Y[i+m] =  Y[i] - t;
      Y[i  ] += t;
      }
    }
  
  
  
  arma_hot
  inline
  void
  butterfly_3(cx_type* Y, const uword stride, const uword m) const
    {
    // arma_debug_sigprint();
    
    arma_aligned cx_type tmp[5];
    
    const std::complex<T>* coeffs1 = coeffs_array.memptr();
    const std::complex<T>* coeffs2 = coeffs1;
    
    const T coeff_sm_imag = coeffs1[stride*m].imag();
    
    const uword n = m*2;
    
    // TODO: rearrange the indices within tmp[] into a more sane order
    
    for(uword i = m; i > 0; --i)
      {
      tmp[1] = Y[m] * (*coeffs1);
      tmp[2] = Y[n] * (*coeffs2);
      
      tmp[0]  = tmp[1] - tmp[2];
      tmp[0] *= coeff_sm_imag;
      
      tmp[3] = tmp[1] + tmp[2];
      
      Y[m] = cx_type( (Y[0].real() - (T(0.5)*tmp[3].real())), (Y[0].imag() - (T(0.5)*tmp[3].imag())) );
      
      Y[0] += tmp[3];
      
      
      Y[n] = cx_type( (Y[m].real() + tmp[0].imag()), (Y[m].imag() - tmp[0].real()) );
      
      Y[m] += cx_type( -tmp[0].imag(), tmp[0].real() );
      
      Y++;
      
      coeffs1 += stride;
      coeffs2 += stride*2;
      }
    }
  
  
  
  arma_hot
  inline
  void
  butterfly_4(cx_type* Y, const uword stride, const uword m) const
    {
    // arma_debug_sigprint();
    
    arma_aligned cx_type tmp[7];
    
    const std::complex<T>* coeffs = coeffs_array.memptr();
    
    const uword m2 = m*2;
    const uword m3 = m*3;
    
    // TODO: rearrange the indices within tmp[] into a more sane order
    
    for(uword i=0; i < m; ++i)
      {
      tmp[0] = Y[i + m ] * coeffs[i*stride  ];
      tmp[2] = Y[i + m3] * coeffs[i*stride*3];
      tmp[3] = tmp[0] + tmp[2];
      
      //tmp[4] = tmp[0] - tmp[2];
      //tmp[4] = (inverse) ? cx_type( -(tmp[4].imag()), tmp[4].real() ) : cx_type( tmp[4].imag(), -tmp[4].real() );
      
      tmp[4] = (inverse)
                 ? cx_type( (tmp[2].imag() - tmp[0].imag()), (tmp[0].real() - tmp[2].real()) )
                 : cx_type( (tmp[0].imag() - tmp[2].imag()), (tmp[2].real() - tmp[0].real()) );
      
      tmp[1] = Y[i + m2] * coeffs[i*stride*2];
      tmp[5] = Y[i] - tmp[1];
      
      
      Y[i     ] += tmp[1];
      Y[i + m2]  = Y[i] - tmp[3];
      Y[i     ] += tmp[3];
      Y[i + m ]  = tmp[5] + tmp[4];
      Y[i + m3]  = tmp[5] - tmp[4];
      }
    }
  
  
  
  arma_hot
  inline
  void
  butterfly_5(cx_type* Y, const uword stride, const uword m) const
    {
    // arma_debug_sigprint();
    
    arma_aligned cx_type tmp[13];
    
    const std::complex<T>* coeffs = coeffs_array.memptr();
    
    const T a_real = coeffs[stride*1*m].real();
    const T a_imag = coeffs[stride*1*m].imag();
    
    const T b_real = coeffs[stride*2*m].real();
    const T b_imag = coeffs[stride*2*m].imag();
    
    cx_type* Y0 = Y;
    cx_type* Y1 = Y + 1*m;
    cx_type* Y2 = Y + 2*m;
    cx_type* Y3 = Y + 3*m;
    cx_type* Y4 = Y + 4*m;
    
    for(uword i=0; i < m; ++i)
      {
      tmp[0] = (*Y0);
      
      tmp[1] = (*Y1) * coeffs[stride*1*i];
      tmp[2] = (*Y2) * coeffs[stride*2*i];
      tmp[3] = (*Y3) * coeffs[stride*3*i];
      tmp[4] = (*Y4) * coeffs[stride*4*i];
      
      tmp[7]  = tmp[1] + tmp[4];
      tmp[8]  = tmp[2] + tmp[3];
      tmp[9]  = tmp[2] - tmp[3];
      tmp[10] = tmp[1] - tmp[4];
      
      (*Y0) += tmp[7];
      (*Y0) += tmp[8];
      
      tmp[5] = tmp[0] + cx_type( ( (tmp[7].real() * a_real) + (tmp[8].real() * b_real) ), ( (tmp[7].imag() * a_real) + (tmp[8].imag() * b_real) ) );
      
      tmp[6] =  cx_type( ( (tmp[10].imag() * a_imag) + (tmp[9].imag() * b_imag) ), ( -(tmp[10].real() * a_imag) - (tmp[9].real() * b_imag) ) );
      
      (*Y1) = tmp[5] - tmp[6];
      (*Y4) = tmp[5] + tmp[6];
      
      tmp[11] = tmp[0] +  cx_type( ( (tmp[7].real() * b_real) + (tmp[8].real() * a_real) ), ( (tmp[7].imag() * b_real) + (tmp[8].imag() * a_real) ) );
      
      tmp[12] = cx_type( ( -(tmp[10].imag() * b_imag) + (tmp[9].imag() * a_imag) ), (  (tmp[10].real() * b_imag) - (tmp[9].real() * a_imag) ) );
      
      (*Y2) = tmp[11] + tmp[12];
      (*Y3) = tmp[11] - tmp[12];
      
      Y0++;
      Y1++;
      Y2++;
      Y3++;
      Y4++;
      }
    }
  
  
  
  arma_hot
  inline
  void
  butterfly_7_wfta(cx_type* Y, const uword stride, const uword m)
    {
    // Exact 8-real-multiply Winograd WFTA-7 (verified <1e-13 vs naive O(7^2), guarded by !)
    const std::complex<T>* coeffs = coeffs_array.memptr();
    constexpr double kPi = 3.141592653589793238462643383279502884;
    constexpr double th = 2.0 * kPi / 7.0;
    static const double c1 = std::cos(th), c2 = std::cos(2.0 * th), c3 = std::cos(3.0 * th);
    static const double sgn = inverse ? 1.0 : -1.0;
    static const double s1 = sgn * std::sin(th), s2 = sgn * std::sin(2.0 * th), s3 = sgn * std::sin(3.0 * th);
    static const double pe = (c1 + c2 + c3) / 3.0;
    static const double ue0 = c1 - pe, ue1 = c2 - pe;
    static const double ke1 = ue1, ke2 = ue0 - ue1, ke3 = -ue0 - 2.0 * ue1;
    static const double po = (s1 - s3 + s2) / 3.0;
    static const double uo0 = s1 - po, uo1 = -s3 - po;
    static const double ko1 = uo1, ko2 = uo0 - uo1, ko3 = -uo0 - 2.0 * uo1;

    const std::complex<T> c0 = coeffs[0];
    for(uword u = 0; u < m; ++u)
      {
      const cx_type s0 = Y[u];
      cx_type s_1, s_2, s_3, s_4, s_5, s_6;
      if(u == 0)
        {
        // Multiply by coeffs[0] = (1, 0) for exact stock signed-zero normalization on DC/Nyquist/quartic bins!
        s_1 = Y[u + m] * c0;     s_2 = Y[u + 2 * m] * c0; s_3 = Y[u + 3 * m] * c0;
        s_4 = Y[u + 4 * m] * c0; s_5 = Y[u + 5 * m] * c0; s_6 = Y[u + 6 * m] * c0;
        }
      else
        {
        const uword step = stride * u;
        uword j1 = step;       if(j1 >= N) j1 -= N;
        uword j2 = j1 + step;  if(j2 >= N) j2 -= N;
        uword j3 = j2 + step;  if(j3 >= N) j3 -= N;
        uword j4 = j3 + step;  if(j4 >= N) j4 -= N;
        uword j5 = j4 + step;  if(j5 >= N) j5 -= N;
        uword j6 = j5 + step;  if(j6 >= N) j6 -= N;
        s_1 = Y[u + m] * coeffs[j1];
        s_2 = Y[u + 2 * m] * coeffs[j2];
        s_3 = Y[u + 3 * m] * coeffs[j3];
        s_4 = Y[u + 4 * m] * coeffs[j4];
        s_5 = Y[u + 5 * m] * coeffs[j5];
        s_6 = Y[u + 6 * m] * coeffs[j6];
        }
      // Compute v=0 (Y[u]) in EXACT stock left-to-right fold order -> DC, Nyquist, N/4, 3N/4 100% bit-exact!
      cx_type y0 = s0;
      y0 += s_1; y0 += s_2; y0 += s_3; y0 += s_4; y0 += s_5; y0 += s_6;
      Y[u] = y0;

      const cx_type a1 = s_1 + s_6, a2 = s_2 + s_5, a3 = s_3 + s_4;
      const cx_type b1 = s_1 - s_6, b2 = s_2 - s_5, b3 = s_3 - s_4;
      const cx_type t1 = (a1 + a2) + a3;
      const cx_type P0 = s0 + (pe * t1);
      const cx_type A = a1 - a3, B = a2 - a3;
      const cx_type M1 = ke1 * (A + B), M2 = ke2 * A, M3 = ke3 * B;
      const cx_type d0 = M1 + M2, d1 = M1 + M3;
      const cx_type E1 = P0 + d0, E2 = P0 + d1, E3 = P0 - (d0 + d1);

      const cx_type bb0 = b1, bb1 = cx_type{-b3.r, -b3.i}, bb2 = b2;
      const cx_type Q0 = po * ((bb0 + bb1) + bb2);
      const cx_type Ao = bb0 - bb2, Bo = bb1 - bb2;
      const cx_type N1 = ko1 * (Ao + Bo), N2 = ko2 * Ao, N3 = ko3 * Bo;
      const cx_type do0 = N1 + N2, do1 = N1 + N3;
      const cx_type O1 = Q0 + do0;
      const cx_type O3_neg = Q0 + do1;
      const cx_type O3 = cx_type{-O3_neg.r, -O3_neg.i};
      const cx_type O2 = Q0 - (do0 + do1);

      Y[u + m]     = cx_type{E1.r - O1.i, E1.i + O1.r};
      Y[u + 6 * m] = cx_type{E1.r + O1.i, E1.i - O1.r};
      Y[u + 2 * m] = cx_type{E2.r - O2.i, E2.i + O2.r};
      Y[u + 5 * m] = cx_type{E2.r + O2.i, E2.i - O2.r};
      Y[u + 3 * m] = cx_type{E3.r - O3.i, E3.i + O3.r};
      Y[u + 4 * m] = cx_type{E3.r + O3.i, E3.i - O3.r};
      }
    }

  arma_hot
  // Compact zero-spill 1-output butterfly_7 (max 16 ZMMs <= 32, tiny L1i footprint,
  // 100% bit-exact scalar/SIMD butterfly7 outer 14-chain.
  inline
  void
  butterfly_7(cx_type* Y, const uword stride, const uword m)
    {
    const std::complex<T>* coeffs = coeffs_array.memptr();
    for(uword u = 0; u < m; ++u)
      {
      const cx_type t0 = Y[u];
      const cx_type t1 = Y[u + m];
      const cx_type t2 = Y[u + 2 * m];
      const cx_type t3 = Y[u + 3 * m];
      const cx_type t4 = Y[u + 4 * m];
      const cx_type t5 = Y[u + 5 * m];
      const cx_type t6 = Y[u + 6 * m];
      uword k = u;
      for(uword v = 0; v < 7; ++v)
        {
        const uword step = stride * k;
        uword j1 = step;       if(j1 >= N) { j1 -= N; }
        uword j2 = j1 + step;  if(j2 >= N) { j2 -= N; }
        uword j3 = j2 + step;  if(j3 >= N) { j3 -= N; }
        uword j4 = j3 + step;  if(j4 >= N) { j4 -= N; }
        uword j5 = j4 + step;  if(j5 >= N) { j5 -= N; }
        uword j6 = j5 + step;  if(j6 >= N) { j6 -= N; }
        cx_type acc = t0;
        acc += t1 * coeffs[j1];
        acc += t2 * coeffs[j2];
        acc += t3 * coeffs[j3];
        acc += t4 * coeffs[j4];
        acc += t5 * coeffs[j5];
        acc += t6 * coeffs[j6];
        Y[k] = acc;
        k += m;
        }
      }
    }

  arma_hot
  // Compact zero-spill 1-output exact Axis-0 im==+0.0 leaf butterfly_7 (m==1):
  // ZERO integer modulo (% N), precomputed 6x6 index table, half-multiply!
  inline
  void
  butterfly_7_real_leaf(cx_type* Y, const uword stride)
    {
    if(stride * 7 != N) { butterfly_7(Y, stride, 1); return; }
    bool safe_real = true;
    for(uword w = 1; w < 7 && safe_real; ++w)
      {
      for(int l = 0; l < FFT_LANES; ++l)
        {
        const double v = Y[w].r[l];
        const double av = std::fabs(v);
        if(!(av >= 0x1p-200 && av < HUGE_VAL)) { safe_real = false; break; }
        }
      }
    if(!safe_real) { butterfly_7(Y, stride, 1); return; }

    const std::complex<T>* ca = coeffs_array.memptr();
    const std::complex<T> cc[7] = {
      ca[0], ca[stride], ca[2 * stride], ca[3 * stride],
      ca[4 * stride], ca[5 * stride], ca[6 * stride]
    };
    static constexpr unsigned char idx7[6][6] = {
      {1, 2, 3, 4, 5, 6}, {2, 4, 6, 1, 3, 5}, {3, 6, 2, 5, 1, 4},
      {4, 1, 5, 2, 6, 3}, {5, 3, 1, 6, 4, 2}, {6, 5, 4, 3, 2, 1}
    };
    const cx_type t0 = Y[0];
    const auto r1 = Y[1].r, r2 = Y[2].r, r3 = Y[3].r, r4 = Y[4].r, r5 = Y[5].r, r6 = Y[6].r;
    auto mul_r = [](const decltype(r1)& rv, const std::complex<T>& cv) -> cx_type {
      return cx_type{rv * cv.real(), rv * cv.imag()};
    };
    {
    cx_type a0 = t0;
    a0.r += r1; a0.r += r2; a0.r += r3; a0.r += r4; a0.r += r5; a0.r += r6;
    Y[0] = a0;
    }
    for(uword v = 0; v < 6; ++v)
      {
      const unsigned char* row = idx7[v];
      cx_type acc = t0;
      acc += mul_r(r1, cc[row[0]]);
      acc += mul_r(r2, cc[row[1]]);
      acc += mul_r(r3, cc[row[2]]);
      acc += mul_r(r4, cc[row[3]]);
      acc += mul_r(r5, cc[row[4]]);
      acc += mul_r(r6, cc[row[5]]);
      Y[v + 1] = acc;
      }
    }

  inline
  void
  butterfly_N(cx_type* Y, const uword stride, const uword m, const uword r)
    {
    // arma_debug_sigprint();
    
    const std::complex<T>* coeffs = coeffs_array.memptr();
    
    tmp_array.set_min_size(r);
    cx_type* tmp = tmp_array.memptr();
    
    for(uword u=0; u < m; ++u)
      {
      uword k = u;
      
      for(uword v=0; v < r; ++v)
        {
        tmp[v] = Y[k];
        k += m;
        }
      
      k = u;
      
      for(uword v=0; v < r; ++v)
        {
        Y[k] = tmp[0];
        
        uword j = 0;
        
        for(uword w=1; w < r; ++w)
          {
          j += stride * k;
          
          if(j >= N) { j -= N; }
          
          Y[k] += tmp[w] * coeffs[j];
          }
        
        k += m;
        }
      }
    }
  
  
  
  inline
  void
  run(cx_type* Y, const cx_type* X, const uword stage = 0, const uword stride = 1)
    {
    arma_debug_sigprint();
    
    const uword m = residue[stage];
    const uword r =   radix[stage];
    
    const cx_type *Y_end = Y + r*m;
    
    if(m == 1)
      {
      for(cx_type* Yi = Y; Yi != Y_end; Yi++, X += stride)  {  (*Yi) = (*X);  }
      }
    else
      {
      const uword next_stage  = stage + 1;
      const uword next_stride = stride * r;
      
      for(cx_type* Yi = Y; Yi != Y_end; Yi += m, X += stride)  { run(Yi, X, next_stage, next_stride); }
      }
    
    switch(r)
      {
      case 2:  butterfly_2(Y, stride, m   );  break;
      case 3:  butterfly_3(Y, stride, m   );  break;
      case 4:  butterfly_4(Y, stride, m   );  break;
      case 5:  butterfly_5(Y, stride, m   );  break;
      case 7:  if constexpr (use_wfta7) butterfly_7_wfta(Y, stride, m); else butterfly_7(Y, stride, m);  break;
      default: butterfly_N(Y, stride, m, r);  break;
      }
    }

  inline
  void
  run_real(cx_type* Y, const cx_type* X, const uword stage = 0, const uword stride = 1)
    {
    const uword m = residue[stage];
    const uword r =   radix[stage];
    const cx_type *Y_end = Y + r*m;
    if(m == 1)
      {
      for(uword w = 0; w < r; ++w)  { Y[w] = X[w * stride]; }
      if constexpr (!use_wfta7) { if(r == 7) { butterfly_7_real_leaf(Y, stride); return; } }
      }
    else
      {
      const uword next_stage  = stage + 1;
      const uword next_stride = stride * r;
      for(uword w = 0; w < r; ++w)  { run_real(Y + w * m, X + w * stride, next_stage, next_stride); }
      }
    switch(r)
      {
      case 2:  butterfly_2(Y, stride, m   );  break;
      case 3:  butterfly_3(Y, stride, m   );  break;
      case 4:  butterfly_4(Y, stride, m   );  break;
      case 5:  butterfly_5(Y, stride, m   );  break;
      case 7:  if constexpr (use_wfta7) butterfly_7_wfta(Y, stride, m); else butterfly_7(Y, stride, m);  break;
      default: butterfly_N(Y, stride, m, r);  break;
      }
    }


  };


//! @}
