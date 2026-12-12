// Match the frozen NumPy X86_V4 float32 ufunc arithmetic, including its rounding.
// The exp rational coefficients/order are from NumPy 2.4, BSD-3-Clause;
// see licenses/numpy.txt and numpy/_core/src/umath/loops_exponent_log.dispatch.c.src.
// The scalar expf table/polynomial is from Arm optimized-routines v23.01,
// copyright (c) 2017-2019 Arm Limited, under MIT; see licenses/arm-math.txt.
// The log1pf arithmetic below is from Sun fdlibm:
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this software is freely
// granted, provided that this notice is preserved.

__device__ __constant__ uint64_t ref_exp_table[32] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};

__device__ float reference_scalar_exp(float x) {
    if (isnan(x) || x == INFINITY) return x;
    if (x < -0x1.9fe368p6f) return 0.f;
    if (x > 0x1.62e42ep6f) return INFINITY;
    double z = (0x1.71547652b82fep+0*32)*double(x);
    double kd = z+0x1.8p+52;
    uint64_t ki = __double_as_longlong(kd);
    kd -= 0x1.8p+52;
    double r = z-kd;
    double scale = __longlong_as_double(ref_exp_table[ki%32]+(ki << 47));
    double p = fma(0x1.c6af84b912394p-5/32/32/32, r, 0x1.ebfce50fac4f3p-3/32/32);
    double y = fma(0x1.62e42ff0c52d6p-1/32, r, 1.);
    return float(fma(p, r*r, y)*scale);
}

__device__ float reference_log1p(float x) {
    // This caller supplies exp(-abs(logit)), hence 0 <= x <= 1.
    float f = x, correction = 0.f;
    int k = 0, hu = 1;
    int bits = __float_as_int(x);
    if (bits < 0x31000000) return bits < 0x24800000 ? x : x-x*x*.5f;
    if (bits >= 0x3ed413d7) {
        float u = 1.f+x;
        hu = __float_as_int(u); k = (hu >> 23)-127;
        correction = (k > 0 ? 1.f-(u-x) : x-(u-1.f))/u;
        hu &= 0x007fffff;
        if (hu < 0x3504f7) u = __int_as_float(hu|0x3f800000);
        else { ++k; u = __int_as_float(hu|0x3f000000); hu = (0x00800000-hu) >> 2; }
        f = u-1.f;
    }
    float half = .5f*f*f, r;
    constexpr float hi = 6.9313812256e-01f, lo = 9.0580006145e-06f;
    if (!hu) {
        if (f == 0.f) return k ? k*hi+(correction+k*lo) : 0.f;
        r = half*(1.f-0.66666666666666666f*f);
        return k ? k*hi-((r-(k*lo+correction))-f) : f-r;
    }
    float s = f/(2.f+f), z = s*s;
    r = z*(6.6666668653e-01f+z*(4.0000000596e-01f+z*(2.8571429849e-01f+
        z*(2.2222198546e-01f+z*(1.8183572590e-01f+z*(1.5313838422e-01f+z*1.4798198640e-01f))))));
    return k ? k*hi-((half-(s*(half+r)+(k*lo+correction)))-f) : f-(half-s*(half+r));
}

__device__ float reference_logsig(float x) {
    if (x == 0.f) return -0.6931471805599453094f;
    float small = reference_log1p(reference_scalar_exp(-fabsf(x)));
    return x > 0 ? -small : -(small-x);
}

__device__ float reference_exp(float x) {
    if (isnan(x)) return x;
    if (x >= 88.72283935546875f) return INFINITY;
    if (x <= -103.97208404541015625f) return 0.f;
    float k = x*1.4426950408889634074f;
    k = (k+0x1.8p23f)-0x1.8p23f;
    float r = fmaf(k, -6.93145752e-1f, x);
    r = fmaf(k, -1.42860677e-6f, r);
    float p = fmaf(5.082762527590693718096e-04f, r, 6.757896990527504603057e-03f);
    p = fmaf(p, r, 5.114512081637298353406e-02f);
    p = fmaf(p, r, 2.473615434895520810817e-01f);
    p = fmaf(p, r, 7.257664613233124478488e-01f);
    p = fmaf(p, r, 9.999999999980870924916e-01f);
    float q = fmaf(2.159509375685829852307e-02f, r, -2.742335390411667452936e-01f);
    q = fmaf(q, r, 1.f);
    return scalbnf(p/q, int(k));
}
