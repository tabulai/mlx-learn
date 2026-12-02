#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// One 256-lane group participates in each dot product.
inline float sketch_sum(float value, uint tid, threadgroup float* partial) {
    value = simd_sum(value);
    if (tid % 32 == 0) partial[tid / 32] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (uint i = 0; i < 8; ++i) sum += partial[i];
    return sum;
}

// The preconditioner is I - B.T @ B. B is stored in rank-major order.
kernel void ridge_sketch_project(device const float* basis [[buffer(0)]],
        device const float* residual [[buffer(1)]], device float* projected [[buffer(2)]],
        constant uint& width [[buffer(3)]], uint tid [[thread_index_in_threadgroup]],
        uint row [[threadgroup_position_in_grid]]) {
    threadgroup float partial[8];
    float value = 0;
    for (uint j = tid; j < width; j += 256)
        value = fma(basis[row * width + j], residual[j], value);
    float result = sketch_sum(value, tid, partial);
    if (tid == 0) projected[row] = result;
}

kernel void ridge_sketch_apply(device const float* basis [[buffer(0)]],
        device const float* projection [[buffer(1)]], device const float* residual [[buffer(2)]],
        device float* result [[buffer(3)]], constant uint2& shape [[buffer(4)]],
        uint j [[thread_position_in_grid]]) {
    if (j >= shape.y) return;
    float sum = residual[j];
    for (uint i = 0; i < shape.x; ++i)
        sum = fma(-basis[i * shape.y + j], projection[i], sum);
    result[j] = sum;
}

kernel void ridge_sketch_direction(device const float* residual [[buffer(0)]],
        device const float* z [[buffer(1)]], device float* direction [[buffer(2)]],
        device float4* meta [[buffer(3)]], constant uint2& cfg [[buffer(4)]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float4 m = meta[0];
    if (!cfg.y && m.x < 0) return;
    float dot = 0;
    for (uint j = tid; j < cfg.x; j += 256) dot = fma(z[j], residual[j], dot);
    float energy = sketch_sum(dot, tid, partial);
    float beta = cfg.y || m.x <= 0 ? 0 : energy / m.x;
    for (uint j = tid; j < cfg.x; j += 256)
        direction[j] = cfg.y ? z[j] : fma(beta, direction[j], z[j]);
    if (tid == 0) meta[0] = float4(energy, cfg.y ? energy * 1e-15f : m.y, m.z, m.w);
}

kernel void ridge_sketch_step(device float* x [[buffer(0)]], device float* residual [[buffer(1)]],
        device const float* direction [[buffer(2)]], device const float* hp [[buffer(3)]],
        device float4* meta [[buffer(4)]], constant uint& width [[buffer(5)]],
        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float4 m = meta[0];
    float dot = 0;
    for (uint j = tid; j < width; j += 256) dot = fma(direction[j], hp[j], dot);
    float denominator = sketch_sum(dot, tid, partial);
    if (!(m.x > m.y && denominator > 0)) {
        if (tid == 0) meta[0].x = -1;
        return;
    }
    float step = m.x / denominator;
    for (uint j = tid; j < width; j += 256) {
        residual[j] = fma(-step, hp[j], residual[j]);
        x[j] = fma(step, direction[j], x[j]);
    }
}

// The preconditioned solve is approximate. A stored half4 uses half of the
// design bandwidth; every product and partial sum still uses binary32.
template<uint Tiles, uint Rows>
inline void sketch_hvp(device const half4* a, device const float4* dir, device float4* out,
                       uint2 shape, uint tid, uint block, threadgroup float* partial) {
    uint width = shape.y / 4;
    float4 acc[Tiles];
    for (uint k = 0; k < Tiles; ++k) acc[k] = 0;
    for (uint i = block * Rows; i < min(shape.x, (block+1) * Rows); ++i) {
        half4 row[Tiles];
        float dp = 0;
        for (uint k = 0; k < Tiles; ++k) {
            uint j = tid + 128 * k;
            row[k] = j < width ? a[i * width + j] : half4(0);
            if (j < width) dp += dot(float4(row[k]), dir[j]);
        }
        dp = simd_sum(dp);
        if (tid % 32 == 0) partial[tid / 32] = dp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dp = (partial[0]+partial[1])+(partial[2]+partial[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < Tiles; ++k) acc[k] = fma(float4(row[k]), dp, acc[k]);
    }
    for (uint k = 0; k < Tiles; ++k) {
        uint j = tid + 128 * k;
        if (j < width) out[block * width + j] = acc[k];
    }
}

#define SKETCH_HVP(NAME,TILES,ROWS) \
kernel void ridge_sketch_hvp_##NAME(device const half4* a [[buffer(0)]], \
        device const float4* dir [[buffer(1)]], device float4* out [[buffer(2)]], \
        constant uint2& s [[buffer(3)]], uint tid [[thread_index_in_threadgroup]], \
        uint block [[threadgroup_position_in_grid]]) { \
    threadgroup float partial[4]; sketch_hvp<TILES,ROWS>(a,dir,out,s,tid,block,partial); \
}
SKETCH_HVP(512,1,16)
SKETCH_HVP(1024,2,16)
SKETCH_HVP(2048,4,32)
SKETCH_HVP(4096,8,32)

kernel void ridge_sketch_gather(device const half* design [[buffer(0)]],
        device const uint* columns [[buffer(1)]], device half* landmarks [[buffer(2)]],
        constant uint4& shape [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint row=i/shape.z, col=i%shape.z;
    if (row < shape.x) {
        uint source = (row / 8) * (8 * shape.w) + row % 8;
        landmarks[i] = design[source * shape.y + columns[col]];
    }
}

// Rectangular Gram columns A.T @ A[:, J]. Each SIMD group covers 16x16
// outputs. Split the long contraction into 512-row panels for occupancy.
kernel void ridge_sketch_cross(device const half* a [[buffer(0)]], device const half* landmarks [[buffer(1)]],
        device float* out [[buffer(2)]], constant uint4& shape [[buffer(3)]],
        uint sg [[simdgroup_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    uint row=group.x*32+(sg/2)*16, col=group.y*32+(sg%2)*16;
    simdgroup_float8x8 c00(0), c01(0), c10(0), c11(0);
    for (uint t=group.z*512; t<min(shape.x,(group.z+1)*512); t+=8) {
        uint row0=t*shape.w;
        simdgroup_half8x8 a0,a1,b0,b1;
        simdgroup_load(a0,a+row0*shape.y+row,shape.y,ulong2(0,0),true);
        simdgroup_load(a1,a+row0*shape.y+row+8,shape.y,ulong2(0,0),true);
        simdgroup_load(b0,landmarks+t*shape.z+col,shape.z);
        simdgroup_load(b1,landmarks+t*shape.z+col+8,shape.z);
        simdgroup_multiply_accumulate(c00,a0,b0,c00);
        simdgroup_multiply_accumulate(c01,a0,b1,c01);
        simdgroup_multiply_accumulate(c10,a1,b0,c10);
        simdgroup_multiply_accumulate(c11,a1,b1,c11);
    }
    device float* y=out+(group.z*shape.y+row)*shape.z+col;
    simdgroup_store(c00,y,shape.z); simdgroup_store(c01,y+8,shape.z);
    simdgroup_store(c10,y+8*shape.z,shape.z); simdgroup_store(c11,y+8*shape.z+8,shape.z);
}

kernel void ridge_sketch_cross_sum(device const float* part [[buffer(0)]], device float* cross [[buffer(1)]],
        constant uint2& shape [[buffer(2)]], uint j [[thread_position_in_grid]]) {
    if (j>=shape.x) return;
    float acc=0;
    for (uint i=0;i<shape.y;++i) acc+=part[i*shape.x+j];
    cross[j]=acc;
}
