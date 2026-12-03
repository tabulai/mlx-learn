#include <metal_stdlib>
using namespace metal;

// Inputs and offsets carry the raw IEEE-754 words. Apple GPUs do not expose
// float64 arithmetic; subtract nearby doubles' significands before rounding.
inline float ridge_f32(uint2 x) {
    uint lo=x.x, hi=x.y, e=(hi>>20)&2047u, sign=hi&0x80000000u;
    if (e>=897 && e<=1150) {
        uint kept=((hi&0xfffffu)<<3)|(lo>>29), tail=lo&0x1fffffffu;
        uint up=(tail>0x10000000u || (tail==0x10000000u && (kept&1u)));
        return as_type<float>(sign|(((e-896u)<<23)+kept+up));
    }
    if (e==2047) return as_type<float>(sign|0x7f800000u|(((hi&0xfffffu)|lo)?0x00400000u:0u));
    ulong m=(ulong(hi&0xfffffu)<<32)|lo;
    if(e) m|=1ul<<52;
    return ldexp(sign ? -float(m) : float(m), int(max(1u,e))-1075);
}

inline float ridge_center64(uint2 x, uint2 mean) {
    int ex=(x.y>>20)&2047, em=(mean.y>>20)&2047, xe=max(ex,1), me=max(em,1);
    if(ex<2047 && em<2047 && !((x.y^mean.y)>>31) && abs(xe-me)<=1) {
        ulong a=(ulong(x.y&0xfffffu)<<32)|x.x, b=(ulong(mean.y&0xfffffu)<<32)|mean.x;
        if(ex) a|=1ul<<52;
        if(em) b|=1ul<<52;
        int e=min(xe,me);
        long delta=long(a<<(xe-e))-long(b<<(me-e));
        return ldexp(float((x.y>>31)?-delta:delta),e-1075);
    }
    return ridge_f32(x)-ridge_f32(mean);
}

template<bool Wide>
inline float read_x(device const uint *x, uint i, uint2 mean, bool center) {
    if (Wide) {
        uint2 value=reinterpret_cast<device const uint2*>(x)[i];
        return center ? ridge_center64(value,mean) : ridge_f32(value);
    } else {
        float value=as_type<float>(x[i]);
        return center ? (value-as_type<float>(mean.x))-as_type<float>(mean.y) : value;
    }
}

// Shape is (samples, features, center, weighted). Both pack variants write a
// matrix whose rows are contiguous for all later normal-matrix products.
#define PACK_ARGS(Storage) device const uint *x [[buffer(0)]], device const uint2 *mean [[buffer(1)]], \
    device const float *weight [[buffer(2)]], device const float *y [[buffer(3)]], \
    device Storage *design [[buffer(4)]], device float2 *moments [[buffer(5)]], \
    constant uint4 &s [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], uint2 block [[threadgroup_position_in_grid]]

template<typename Storage>
inline void store_design(device Storage* dest, uint rows, uint columns, uint i, uint j, float value) {
    dest[i*columns+j]=Storage(value);
}

// A lane group shares one scale. The appended scales preserve small and
// large rows independently; both moments above and host residuals use the
// original precision, so rounding here affects the iterative inverse only.
inline void store_design(device short* dest, uint rows, uint columns, uint i, uint j, float value) {
    float unit=simd_max(abs(value))/32767.f;
    float quantized=(unit>0 && isfinite(unit))?rint(value/unit):0.f;
    dest[i*columns+j]=short(clamp(quantized,-32767.f,32767.f));
    if(j%32==0) {
        device float* scales=reinterpret_cast<device float*>(dest+rows*columns);
        scales[i*((columns+31)/32)+j/32]=unit;
    }
}

// Preserve an overflow in the reported trace, including when an unsampled
// row was the only value outside the binary16 range.
template<typename Storage>
inline bool packable(device Storage*, float value) { return true; }
inline bool packable(device half*, float value) { return abs(value) <= 65504.f; }

template<bool Wide, typename Storage>
inline void pack_rows(device const uint *x, device const uint2 *mean, device const float *weight,
                      device const float *y,device Storage *design,device float2 *moments,uint4 s,uint tid,uint2 block) {
    uint j=block.x*128+tid;
    if(j>=s.y) return;
    uint2 off=s.z?mean[j]:uint2(0);
    float2 m=0;
    for(uint i=block.y*64;i<min(s.x,(block.y+1)*64);++i) {
        uint at=i*s.y+j;
        float a=read_x<Wide>(x,at,off,s.z);
        if(s.w) a*=weight[i];
        store_design(design,s.x,s.y,i,j,a);
        m=fma(float2(a),float2(a,y[i]),m);
        if (!packable(design,a)) m.x=INFINITY;
    }
    moments[block.y*s.y+j]=m;
}

template<bool Wide, typename Storage>
inline void pack_cols(device const uint *x, device const uint2 *mean, device const float *weight,
                      device Storage *design,device float2 *moments,uint4 s,uint tid,uint2 block,
                      threadgroup float (&tile)[32][65]) {
    uint lane=tid%32,group=tid/32,row0=32*block.y,col0=64*block.x;
    for(uint i=group;i<32;i+=8) {
        uint row=row0+i;
        float sq=0;
        for(uint h=0;h<2;++h) {
            uint c=lane+32*h, col=col0+c;
            float a=0;
            if(row<s.x && col<s.y) {
                a=read_x<Wide>(x,row*s.y+col,s.z?mean[col]:uint2(0),s.z);
                if(s.w) a*=weight[row];
            }
            tile[i][c]=a;
            sq=fma(a,a,sq);
        }
        sq=simd_sum(sq);
        if(lane==0 && row<s.x) moments[block.x*s.x+row]=float2(sq,0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row=row0+lane;
    for(uint j=group;j<64;j+=8) {
        uint col=col0+j;
        if(row<s.x && col<s.y) store_design(design,s.y,s.x,col,row,tile[lane][j]);
    }
}

#define PACK(NAME,WIDE) \
kernel void ridge_rows_##NAME(PACK_ARGS(float)) { pack_rows<WIDE>(x,mean,weight,y,design,moments,s,tid,block); } \
kernel void ridge_cols_##NAME(PACK_ARGS(float)) { threadgroup float tile[32][65]; pack_cols<WIDE>(x,mean,weight,design,moments,s,tid,block,tile); }
kernel void ridge_sketch_rows_f32(PACK_ARGS(half)) { pack_rows<false>(x,mean,weight,y,design,moments,s,tid,block); }
kernel void ridge_sketch_rows_f64(PACK_ARGS(half)) { pack_rows<true>(x,mean,weight,y,design,moments,s,tid,block); }
PACK(f32,false)
PACK(f64,true)
kernel void ridge_rows_i16(PACK_ARGS(short)) { pack_rows<false>(x,mean,weight,y,design,moments,s,tid,block); }
kernel void ridge_cols_i16(PACK_ARGS(short)) {
    threadgroup float tile[32][65]; pack_cols<false>(x,mean,weight,design,moments,s,tid,block,tile);
}

// cfg = (side, row panels, dual); one feature per thread.
kernel void ridge_moments(device const float2 *part [[buffer(0)]], device const float *y [[buffer(1)]],
                          device float *rhs [[buffer(2)]], device float *inverse [[buffer(3)]],
                          device float *diag [[buffer(4)]],constant uint4 &cfg [[buffer(5)]],
                          constant float &alpha [[buffer(6)]],uint j [[thread_position_in_grid]]) {
    if(j>=cfg.x) return;
    float2 s=0;
    for(uint b=0;b<cfg.y;++b) s+=part[b*cfg.x+j];
    rhs[j]=cfg.z?y[j]:s.y;
    diag[j]=s.x;
    inverse[j]=1/(s.x+alpha);
}

inline float tg_sum(float a,uint t,threadgroup float *scratch) {
    a=simd_sum(a);
    if(t%32==0) scratch[t/32]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a=scratch[0]+scratch[1]+scratch[2]+scratch[3]+scratch[4]+scratch[5]+scratch[6]+scratch[7];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return a;
}

kernel void ridge_init(device const float *rhs [[buffer(0)]],device const float *inv [[buffer(1)]],
                       device const float *diag [[buffer(2)]],device float *x [[buffer(3)]],device float *r [[buffer(4)]],
                       device float *p [[buffer(5)]],device float4 *meta [[buffer(6)]],constant uint &d [[buffer(7)]],
                       uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    float peak=0, trace=0;
    for(uint j=t;j<d;j+=256) { peak=max(peak,abs(rhs[j])); trace+=diag[j]; }
    peak=simd_max(peak);
    if(t%32==0) scratch[t/32]=peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak=max(max(max(scratch[0],scratch[1]),max(scratch[2],scratch[3])),max(max(scratch[4],scratch[5]),max(scratch[6],scratch[7])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale=peak>0 ? peak : 1.f;
    float rr=0;
    for(uint j=t;j<d;j+=256) {
        float residual=rhs[j]/scale, direction=residual*inv[j];
        x[j]=0;r[j]=residual;p[j]=direction;
        rr=fma(residual,direction,rr);
    }
    rr=tg_sum(rr,t,scratch);trace=tg_sum(trace,t,scratch);
    if(t==0) meta[0]=float4(rr,rr*1e-15f,scale,trace);
}

// Each row's data remain in registers through both halves of A.T @ A @ p.
// Fixed register bounds, chosen for the feature width, let one pipeline serve
// many shapes with no runtime Metal compilation or function specialization.
template<uint Tiles,uint Threads,uint Rows,bool Compact=false>
inline void hvp(device const float4 *a,device const float4 *p,device float4 *part,uint2 s,
                uint t,uint block, threadgroup float *scratch) {
    uint width=s.y/4;
    float4 acc[Tiles];
    for(uint q=0;q<Tiles;++q) acc[q]=0;
    for(uint i=block*Rows;i<min(s.x,(block+1)*Rows);++i) {
        float4 row[Tiles];
        float dotp=0;
        for(uint q=0;q<Tiles;++q) {
            uint j=t+q*Threads;
            row[q]=0;
            if(j<width) {
                if(Compact) {
                    device const short4* values=reinterpret_cast<device const short4*>(a);
                    device const float* scales=reinterpret_cast<device const float*>(values+s.x*width);
                    row[q]=float4(values[i*width+j])*scales[i*((s.y+31)/32)+j/8];
                } else {
                    row[q]=a[i*width+j];
                }
            }
            if(j<width) dotp+=dot(row[q],p[j]);
        }
        dotp=simd_sum(dotp);
        if(t%32==0) scratch[t/32]=dotp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total=0;
        for(uint k=0;k<Threads/32;++k) total+=scratch[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint q=0;q<Tiles;++q) acc[q]=fma(row[q],total,acc[q]);
    }
    for(uint q=0;q<Tiles;++q) {
        uint j=t+q*Threads;
        if(j<width) part[block*width+j]=acc[q];
    }
}
#define HVP(NAME,TILES,THREADS,ROWS,COMPACT) \
kernel void ridge_hvp_##NAME(device const float4*a [[buffer(0)]], device const float4*p [[buffer(1)]], \
        device float4*part [[buffer(2)]],constant uint2&s [[buffer(3)]],uint t [[thread_index_in_threadgroup]], \
        uint block [[threadgroup_position_in_grid]]) { threadgroup float scratch[THREADS/32]; \
        hvp<TILES,THREADS,ROWS,COMPACT>(a,p,part,s,t,block,scratch); }
HVP(512,1,128,16,false)
HVP(1024,2,128,16,false)
HVP(2048,4,128,32,false)
HVP(4096,8,128,32,false)
HVP(8192,8,256,64,false)
HVP(16384,16,256,64,false)
HVP(i16_1024,2,128,16,true)
HVP(i16_2048,4,128,32,true)
HVP(i16_4096,8,128,32,true)

// A tile covers 32 consecutive features and 32 panel partials.
kernel void ridge_reduce_chunks(device const float *part [[buffer(0)]],device float *down [[buffer(1)]],
        constant uint2 &shape [[buffer(2)]], uint t [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    uint lane=t%32, simd=t/32, j=group.x*32+lane;
    threadgroup float terms[256];
    float sum=0;
    for(uint r=group.y*32+simd;r<min(shape.y,(group.y+1)*32);r+=8)
        if(j<shape.x) sum+=part[r*shape.x+j];
    terms[t]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(simd==0 && j<shape.x) {
        float a=terms[lane]+terms[32+lane],b=terms[64+lane]+terms[96+lane];
        float c=terms[128+lane]+terms[160+lane],d=terms[192+lane]+terms[224+lane];
        down[group.y*shape.x+j]=(a+b)+(c+d);
    }
}

kernel void ridge_product(device const float *part [[buffer(0)]],device const float *p [[buffer(1)]],
                          device float *hp [[buffer(2)]],constant uint2 &s [[buffer(3)]],
                          constant float &alpha [[buffer(4)]],uint j [[thread_position_in_grid]]) {
    if(j>=s.x) return;
    float v=0;
    for(uint b=0;b<s.y;++b) v+=part[b*s.x+j];
    hp[j]=fma(alpha,p[j],v);
}

kernel void ridge_update(device float *x [[buffer(0)]],device float *r [[buffer(1)]],device float *p [[buffer(2)]],
                         device const float *hp [[buffer(3)]],device const float *inv [[buffer(4)]],
                         device float4 *meta [[buffer(5)]],constant uint &d [[buffer(6)]],uint t [[thread_index_in_threadgroup]]) {
    threadgroup float scratch[8];
    float4 m=meta[0];
    float den=0;
    for(uint j=t;j<d;j+=256) den=fma(p[j],hp[j],den);
    den=tg_sum(den,t,scratch);
    if(!(m.x>m.y && den>0)) return;
    float step=m.x/den, rr=0;
    for(uint j=t;j<d;j+=256) {
        r[j]=fma(-step,hp[j],r[j]);
        x[j]=fma(step,p[j],x[j]);
        rr=fma(r[j],r[j]*inv[j],rr);
    }
    rr=tg_sum(rr,t,scratch);
    float beta=rr/m.x;
    for(uint j=t;j<d;j+=256) p[j]=fma(beta,p[j],r[j]*inv[j]);
    if(t==0) meta[0]=float4(rr,m.yzw);
}

// Original-data residual for one in-command-buffer correction of a wide
// double design. The two words retain roughly 48 significand bits for the
// products. The independent CPU residual remains the acceptance test.
inline float2 two_add(float2 a,float2 b) {
    float h=a.x+b.x;
    float b0=h-a.x;
    float l=(a.x-(h-b0))+(b.x-b0)+(a.y+b.y);
    float r=h+l;
    return float2(r,l-(r-h));
}
// Split IEEE binary64 into two binary32 words directly in the normal branch.
inline float2 two_read(uint2 a) {
    uint e=(a.y>>20)&2047, lo=a.x, sign=a.y&0x80000000u;
    if(e>=950 && e<=1150) {
        uint keep=((a.y&0xfffffu)<<3)|(lo>>29),tail=lo&0x1fffffffu;
        float hi=as_type<float>(sign|(((e-896u)<<23)+keep));
        float low=float(tail)*as_type<float>(sign|((e-948u)<<23));
        return float2(hi,low);
    }
    return float2(ridge_f32(a),0.);
}
inline float2 two_fma(float2 acc,float2 a,float2 b) {
    float prod=a.x*b.x;
    float err=fma(a.x,b.x,-prod)+(a.x*b.y+a.y*b.x);
    float s=acc.x+prod, bp=s-acc.x;
    return float2(s,acc.y+(err+(acc.x-(s-bp))+(prod-bp)));
}
kernel void ridge_dual_adj(device const uint2* a [[buffer(0)]], device const float* z [[buffer(1)]],
    device const float4* meta [[buffer(2)]], device const float2* off [[buffer(3)]],
    device float2* partial [[buffer(4)]],constant uint2& dims [[buffer(5)]],
    uint2 block [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint col=block.x*128+tid,n=dims.x,d=dims.y;
    if(col>=d)return;
    float2 sum=0,mean=off[col];
    for(uint i=block.y*32;i<min(n,block.y*32+32);++i) {
        float2 x=two_add(two_read(a[i*d+col]),-mean);
        float v=z[i]*meta[0].z;
        sum=two_fma(sum,x,float2(v,0.));
    }
    partial[block.y*d+col]=sum;
}
kernel void ridge_dual_sum(device const float2* partial [[buffer(0)]],device float2* dest [[buffer(1)]],
    constant uint2& shape [[buffer(2)]],uint j [[thread_position_in_grid]]) {
    if(j>=shape.x)return;float2 s=0;
    for(uint i=0;i<shape.y;++i)s=two_add(s,partial[i*shape.x+j]);dest[j]=s;
}
kernel void ridge_dual_fwd(device const uint2* a [[buffer(0)]],device const float2* coef [[buffer(1)]],
    device const float2* off [[buffer(2)]],device const float2* y [[buffer(3)]],device const float* z [[buffer(4)]],
    device const float4* meta [[buffer(5)]],device float* residual [[buffer(6)]],constant uint2& dims [[buffer(7)]],
    constant float& alpha [[buffer(8)]],uint group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 tmp[4];uint d=dims.y;float2 acc=0;
    for(uint j=tid;j<d;j+=128){
        float2 x=two_add(two_read(a[group*d+j]),-off[j]);acc=two_fma(acc,x,coef[j]);
    }
    for(uint i=16;i>0;i/=2)acc=two_add(acc,simd_shuffle_down(acc,i));
    if(tid%32==0)tmp[tid/32]=acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){
        float2 s=two_add(two_add(tmp[0],tmp[1]),two_add(tmp[2],tmp[3]));
        float v=z[group]*meta[0].z;
        float2 defect=two_fma(two_add(y[group],-s),float2(-alpha,0.),float2(v,0.));
        residual[group]=defect.x+defect.y;
    }
}
kernel void ridge_dual_project(device float* z [[buffer(0)]],constant uint& n [[buffer(1)]],uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    float a=0;for(uint i=tid;i<n;i+=256)a+=z[i];a=tg_sum(a,tid,tmp)/n;
    for(uint i=tid;i<n;i+=256)z[i]-=a;
}

inline float2 ridge_sum_pair(float2 a, uint tid, uint width, threadgroup float2 *cache) {
    for (uint hop=16; hop>0; hop/=2) a=two_add(a,simd_shuffle_down(a,hop));
    if (tid%32==0) cache[tid/32]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    a=two_add(two_add(cache[0],cache[1]),two_add(cache[2],cache[3]));
    if (width==256) a=two_add(a,two_add(two_add(cache[4],cache[5]),two_add(cache[6],cache[7])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return a;
}

// Each threadgroup keeps the original binary64 row's two-word coordinates
// in registers across the prediction and its adjoint gradient contribution.
template <uint Width, uint Threads, uint Rows>
inline void primal_gradient(device const uint2* x, device const float2* mean, device const float2* y,
        device const float* coef, device const float4* meta, device float2* part, uint2 dim, uint tid,
        uint block, threadgroup float2* shared) {
    constexpr uint slots=Width/Threads;
    float2 sum[slots], offsets[slots]; float weights[slots];
    uint n=dim.x,d=dim.y;
    for(uint k=0;k<slots;k++) {
        uint j=tid+k*Threads;
        sum[k]=float2(0.f);offsets[k]=j<d?mean[j]:float2(0.f);
        weights[k]=j<d?coef[j]*meta[0].z:0.f;
    }
    for(uint row=block*Rows;row<min(n,(block+1)*Rows);++row) {
        float2 z=0,rowdata[slots];
        for(uint k=0;k<slots;k++) {
            uint j=tid+k*Threads;
            rowdata[k]=j<d?two_add(two_read(x[row*d+j]),-offsets[k]):float2(0.f);
            z=two_fma(z,rowdata[k],float2(weights[k],0.f));
        }
        float2 residual=two_add(y[row],-ridge_sum_pair(z,tid,Threads,shared));
        for(uint k=0;k<slots;k++) sum[k]=two_fma(sum[k],rowdata[k],residual);
    }
    for(uint k=0;k<slots;k++) {
        uint j=tid+k*Threads;
        if(j<d) part[block*d+j]=sum[k];
    }
}
#define PRIMAL_ENTRY(WIDTH,TS,ROWS) \
kernel void ridge_primal_##WIDTH##_##TS##_##ROWS(device const uint2* x [[buffer(0)]], \
    device const float2* mean [[buffer(1)]], device const float2* y [[buffer(2)]], \
    device const float* coef [[buffer(3)]], device const float4* meta [[buffer(4)]], \
    device float2* part [[buffer(5)]], constant uint2& dim [[buffer(6)]], \
    uint tid [[thread_index_in_threadgroup]], uint block [[threadgroup_position_in_grid]]) { \
    threadgroup float2 shared[TS/32]; \
    primal_gradient<WIDTH,TS,ROWS>(x,mean,y,coef,meta,part,dim,tid,block,shared); }
PRIMAL_ENTRY(1024,128,32)
PRIMAL_ENTRY(2048,256,16)

// Leave the stored binary32 design and response intact. A two-word
// residual retains the intercept's low bits before the adjoint reduction.
kernel void ridge_coordinate_statistics(device const float *x [[buffer(0)]],
        device const float *y [[buffer(1)]], device const float *coef [[buffer(2)]],
        device float2 *partial [[buffer(3)]], constant uint &d [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float2 shared[4];
    constexpr uint slots=6, rows=8;
    float2 adjoint[slots]={}, energy=0, sum=0;
    float b[slots];
    for (uint k=0;k<slots;++k) {
        const uint j=tid+128*k;
        b[k]=j<d ? coef[j] : 0.f;
    }
    const float2 shift=float2(coef[d],coef[d+1]);
    for (uint i=group*rows;i<(group+1)*rows;++i) {
        float2 dot=0;
        float values[slots];
        for (uint k=0;k<slots;++k) {
            const uint j=tid+128*k;
            values[k]=j<d ? x[i*d+j] : 0.f;
            dot=two_fma(dot,float2(values[k],0.f),float2(b[k],0.f));
        }
        const float2 residual=two_add(two_add(float2(y[i],0.f),shift),-ridge_sum_pair(dot,tid,128,shared));
        for (uint k=0;k<slots;++k) adjoint[k]=two_fma(adjoint[k],float2(values[k],0.f),residual);
        if (tid==0) {
            energy=two_fma(energy,residual,residual);
            sum=two_add(sum,residual);
        }
    }
    device float2 *out=partial+group*(d+2);
    for (uint k=0;k<slots;++k) {
        const uint j=tid+128*k;
        if (j<d) out[j]=adjoint[k];
    }
    if (tid==0) {
        out[d]=energy;
        out[d+1]=sum;
    }
}

kernel void ridge_primal_collect(device const float2* partial [[buffer(0)]],device const float* coef [[buffer(1)]],
    device const float4* meta [[buffer(2)]],device float* rhs [[buffer(3)]],constant uint2& shape [[buffer(4)]],
    constant float2& alpha [[buffer(5)]],uint tid [[thread_index_in_threadgroup]],uint g [[threadgroup_position_in_grid]]) {
    uint j=g*32+tid%32,sg=tid/32;
    threadgroup float2 shared[256];
    float2 z=0;
    if(j<shape.x)for(uint b=sg;b<shape.y;b+=8)z=two_add(z,partial[b*shape.x+j]);
    shared[tid]=z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0 && j<shape.x){
        z=two_add(two_add(shared[tid],shared[tid+32]),two_add(shared[tid+64],shared[tid+96]));
        z=two_add(z,two_add(two_add(shared[tid+128],shared[tid+160]),two_add(shared[tid+192],shared[tid+224])));
        z=two_fma(z,-alpha,float2(coef[j]*meta[0].z,0.f));
        rhs[j]=z.x+z.y;
    }
}

// Diagonal preconditioning and the weighted soft threshold share one pass
// over the feature vector. On the first step the extrapolated iterate is zero.
kernel void ridge_proximal_step(device const float *partial [[buffer(0)]],
        device const float *rhs [[buffer(1)]], device const float *inverse [[buffer(2)]],
        device float *coef [[buffer(3)]], device float *extrapolated [[buffer(4)]],
        constant uint4 &shape [[buffer(5)]], constant float4 &param [[buffer(6)]],
        uint j [[thread_position_in_grid]]) {
    if (j >= shape.x) return;
    float product = 0;
    for (uint b = 0; b < shape.y; ++b) product += partial[b * shape.x + j];
    const float previous = shape.z ? 0.f : coef[j];
    const float point = shape.z ? 0.f : extrapolated[j];
    const float step = param.z * inverse[j];
    const float center = fma(step, rhs[j] - fma(param.y, point, product), point);
    const float threshold = step * param.x;
    const float next = shape.w ? max(center-threshold, 0.f)
        : copysign(max(abs(center)-threshold, 0.f), center);
    coef[j] = next;
    extrapolated[j] = fma(param.w, next - previous, next);
}
