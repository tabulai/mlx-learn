#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct GramOffset {
    float4 high, low;
};

inline GramOffset gram_offset(device const float2 *off, uint j, bool valid) {
    GramOffset result={float4(0),float4(0)};
    if(valid) for(uint t=0;t<4;++t) {
        float2 value=off[j+t];
        result.high[t]=value.x;
        result.low[t]=value.y;
    }
    return result;
}

// Each split accumulates at most span binary32 products. Every lower triangle
// tile writes its mirror, including the unaligned edge of the feature axis.
template<bool Raw>
inline void gram_tiles(device const float4 *x, device float *partial, constant uint4 &shape,
        device const float2 *off, uint3 group, uint tid, uint sg, uint lane,
        threadgroup float4 *ta, threadgroup float4 *tb) {
    if (group.x>group.y) return;
    const uint n=shape.x, d=shape.y, span=shape.z;
    const uint r0=group.y*64, c0=group.x*64, sm=(sg/2)*32, sn=(sg%2)*32;
    const uint lo=group.z*span, hi=min(n,lo+span);
    uint column=(tid%16)*4;
    GramOffset aoff,boff;
    if(Raw) {
        aoff=gram_offset(off,r0+column,shape.w && r0+column<d);
        boff=gram_offset(off,c0+column,shape.w && c0+column<d);
    }
    simdgroup_float8x8 acc[4][4];
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;++i) {
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;++j) acc[i][j]=simdgroup_float8x8(0);
    }
    for(uint k=lo;k<hi;k+=16) {
        const uint col=tid%16;
        for(uint row=tid/16;row<16;row+=8) {
            size_t base=size_t(k+row)*(d/4)+col;
            float4 va=0, vb=0;
            if(k+row<hi && r0+4*col<d) {
                va=x[base+r0/4];
                if(Raw) va=(va-aoff.high)-aoff.low;
            }
            if(k+row<hi && c0+4*col<d) {
                vb=x[base+c0/4];
                if(Raw) vb=(vb-boff.high)-boff.low;
            }
            ta[row*17+col]=va; tb[row*17+col]=vb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint kk=0;kk<16;kk+=8) {
            simdgroup_float8x8 a[4],b[4];
            #pragma clang loop unroll(full)
            for(uint t=0;t<4;++t) {
                simdgroup_load(a[t],reinterpret_cast<threadgroup float*>(ta)+68*kk+sm+8*t,68,ulong2(0),true);
                simdgroup_load(b[t],reinterpret_cast<threadgroup float*>(tb)+68*kk+sn+8*t,68);
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;++i) {
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;++j) simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint quad=lane/4, fm=(quad&4)+(lane/2)%4, fn=(quad&2)*2+(lane%2)*2;
    device float *out=partial+size_t(group.z)*d*d;
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;++i) {
        const uint r=r0+sm+8*i+fm;
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;++j) {
            const uint c=c0+sn+8*j+fn;
            auto v=acc[i][j].thread_elements();
            #pragma clang loop unroll(full)
            for(uint t=0;t<2;++t) if(r<d && c+t<=r) {
                out[r*d+c+t]=v[t];
                if(c+t!=r) out[(c+t)*d+r]=v[t];
            }
        }
    }
}

#define GRAM_TILE(NAME,RAW) \
kernel void NAME(device const float4 *x [[buffer(0)]], device float *partial [[buffer(1)]], \
        constant uint4 &shape [[buffer(2)]], device const float2 *off [[buffer(3)]], \
        uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup float4 ta[16*17],tb[16*17]; \
    gram_tiles<RAW>(x,partial,shape,off,group,tid,sg,lane,ta,tb); \
}
GRAM_TILE(ridge_gram_tiles,false)
GRAM_TILE(ridge_gram_raw,true)

kernel void ridge_gram_cross(device const float *x [[buffer(0)]], device const float *target [[buffer(1)]],
        device const float2 *off [[buffer(2)]], device float2 *rhs [[buffer(3)]],
        constant uint4 &shape [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
        uint2 gid [[threadgroup_position_in_grid]]) {
    uint j=gid.x*128+tid;
    if(j>=shape.y) return;
    float2 center=shape.w?off[j]:float2(0);
    float acc=0;
    for(uint i=gid.y*64;i<min(shape.x,(gid.y+1)*64);++i) {
        float val=(x[i*shape.y+j]-center.x)-center.y;
        acc=fma(val,target[i],acc);
    }
    rhs[gid.y*shape.y+j]=float2(0,acc);
}

// Both preparation paths produce X.T y in 64-row pieces. Collect both
// statistics into shared buffers, making a single host synchronization enough.
kernel void ridge_gram_collect(device const float *partial [[buffer(0)]],
        device const float2 *moments [[buffer(1)]], device float *gram [[buffer(2)]],
        device float *rhs [[buffer(3)]], constant uint4 &shape [[buffer(4)]],
        uint i [[thread_position_in_grid]]) {
    uint d=shape.x, cells=d*d;
    if(i>=cells) return;
    float sum=0;
    for(uint p=0;p<shape.y;++p) sum+=partial[size_t(p)*cells+i];
    gram[i]=sum;
    if(i<d) {
        float value=0;
        for(uint p=0;p<shape.z;++p) value+=moments[size_t(p)*d+i].y;
        rhs[i]=value;
    }
}

// Each group owns one compact 32-by-32 tile in the lower triangle of a
// row slice. Direct SIMD loads avoid packing steps and group barriers.
kernel void ridge_coordinate_gram(device const float *x [[buffer(0)]],
        device float *partial [[buffer(1)]], constant uint4 &shape [[buffer(2)]],
        uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint d=shape.x, span=shape.y, count=shape.z;
    uint row=uint((sqrt(float(1+8*group.x))-1.f)*.5f);
    if ((row+1)*(row+2)/2<=group.x) ++row;
    else if (row*(row+1)/2>group.x) --row;
    const uint col=group.x-row*(row+1)/2;
    const uint first_row=32*row+16*(sg/2), first_col=32*col+16*(sg%2);
    simdgroup_float8x8 ab00(0), ab01(0), ab10(0), ab11(0);
    for (uint k=group.y*span; k<(group.y+1)*span; k+=8) {
        device const float *data=x+size_t(k)*d;
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0,data+first_row,d,ulong2(0),true);
        simdgroup_load(a1,data+first_row+8,d,ulong2(0),true);
        simdgroup_load(b0,data+first_col,d);
        simdgroup_load(b1,data+first_col+8,d);
        simdgroup_multiply_accumulate(ab00,a0,b0,ab00);
        simdgroup_multiply_accumulate(ab01,a0,b1,ab01);
        simdgroup_multiply_accumulate(ab10,a1,b0,ab10);
        simdgroup_multiply_accumulate(ab11,a1,b1,ab11);
    }
    device float *out=partial+(size_t(group.y)*count+group.x)*1024+(sg/2)*16*32+(sg%2)*16;
    simdgroup_store(ab00,out,32);
    simdgroup_store(ab01,out+8,32);
    simdgroup_store(ab10,out+8*32,32);
    simdgroup_store(ab11,out+8*32+8,32);
}
