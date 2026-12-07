// Simdgroup prefixes keep class counts integral. A bounded float32 score
// screens tiles; the host certifies every competitive cut in float64.
static const char* tree_fit_msl = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct Entry { float value; uint row; };
struct Job { uint rows, columns, classes, size, base, tiles, histbase, minleaf; };
constant uint LANES = 128;
constant uint PER = 4;
constant uint TILE = LANES * PER;
constant uint MAXK = 16;

uint order_key(float v) {
    uint b = as_type<uint>(v);
    if (!(b & 0x7fffffff)) b = 0;
    return (b & 0x80000000) ? ~b : b ^ 0x80000000;
}

kernel void class_histogram(device const Entry* bank [[buffer(0)]], device const int* y [[buffer(1)]],
                            device const uint* features [[buffer(2)]], device uint* hist [[buffer(3)]],
                            constant Job& j [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[4*MAXK];
    uint f=features[g.y], start=g.x*TILE, begin=j.base+f*j.size, k=j.classes;
    uint counts[MAXK]={};
    for(uint i=0;i<PER;i++) {
        uint p=start+tid+i*LANES;
        if(p<j.size) ++counts[y[bank[begin+p].row]];
    }
    for(uint c=0;c<k;c++) {
        uint n=simd_sum(counts[c]);
        if(!lane) sums[simd*MAXK+c]=n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid<k) {
        uint total=0;
        for(uint s=0;s<LANES/32;s++) total+=sums[s*MAXK+tid];
        hist[(j.histbase+g.y*j.tiles+g.x)*k+tid]=total;
    }
}

kernel void prefix_counts(device uint* hist [[buffer(3)]], constant Job& j [[buffer(4)]],
                          uint2 pos [[thread_position_in_grid]]) {
    uint c=pos.x,f=pos.y, sum=0;
    if(c>=j.classes) return;
    for(uint b=0;b<j.tiles;b++) {
        uint addr=(j.histbase+f*j.tiles+b)*j.classes+c;
        uint n=hist[addr]; hist[addr]=sum; sum+=n;
    }
}

kernel void score_tiles(device const Entry* bank [[buffer(0)]], device const int* y [[buffer(1)]],
                    device const uint* features [[buffer(2)]], device const uint* hist [[buffer(3)]],
                    constant Job& j [[buffer(4)]], device const uint* total [[buffer(8)]],
                    device float* maxima [[buffer(9)]], uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint sums[4*MAXK];
    threadgroup float max_buf[4];
    uint f=features[g.y], slot=j.histbase+g.y*j.tiles+g.x;
    uint start=g.x*TILE+tid*PER, begin=j.base+f*j.size, k=j.classes;
    uint lab[PER]={}, counts[MAXK]={}, left[MAXK]={};
    for(uint i=0;i<PER;i++) if(start+i<j.size) {
        lab[i]=y[bank[begin+start+i].row]; ++counts[lab[i]];
    }
    // Compute one fewer prefix: the last class count is the row prefix
    // length minus the sum of all preceding classes.
    for(uint c=0;c+1<k;c++) {
        left[c]=simd_prefix_exclusive_sum(counts[c]);
        uint n=simd_sum(counts[c]);
        if(!lane) sums[simd*MAXK+c]=n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint c=0;c+1<k;c++) {
        left[c]+=hist[slot*k+c];
        for(uint s=0;s<simd;s++) left[c]+=sums[s*MAXK+c];
    }
    float best=-INFINITY;
    for(uint i=0;i<PER;i++) {
        uint p=start+i+1;
        if(p>=j.size) break;
        ++left[lab[i]];
        if(p<j.minleaf || j.size-p<j.minleaf) continue;
        if(order_key(bank[begin+p].value)<=order_key(bank[begin+p-1].value+1.e-7f)) continue;
        float ls=0,rs=0;
        uint remain=p;
        for(uint c=0;c<k;c++) {
            uint n = c+1==k ? remain : left[c];
            remain-=n;
            float a=n, b=total[c]-n;
            ls=fma(a,a,ls); rs=fma(b,b,rs);
        }
        best=max(best,ls/float(p)+rs/float(j.size-p));
    }
    float reduced=simd_max(best);
    if (!lane) max_buf[simd]=reduced;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) maxima[slot]=max(max_buf[0],max(max_buf[1],max(max_buf[2],max_buf[3])));
}

struct Partition { uint columns, size, base, tiles, left; };
kernel void partition_count(device const Entry* src [[buffer(0)]], device const uchar* route [[buffer(1)]],
                            device const uint* features [[buffer(2)]], device uint* counts [[buffer(3)]],
                            constant Partition& j [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint totals[4];
    uint f=features[g.y], base=j.base+f*j.size, count=0;
    for(uint i=0;i<PER;i++) {
        uint p=g.x*TILE+tid+i*LANES;
        if(p<j.size) count+=route[src[base+p].row];
    }
    uint sum=simd_sum(count);
    if(!lane) totals[simd]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!tid) counts[g.y*j.tiles+g.x]=totals[0]+totals[1]+totals[2]+totals[3];
}
kernel void partition_prefix(device uint* counts [[buffer(3)]], constant Partition& j [[buffer(4)]],
                             uint f [[thread_position_in_grid]]) {
    uint sum=0;
    for(uint b=0;b<j.tiles;b++) {
        uint pos=f*j.tiles+b, val=counts[pos]; counts[pos]=sum; sum+=val;
    }
}
kernel void partition_scatter(device const Entry* src [[buffer(0)]],device const uchar* route [[buffer(1)]],
                              device const uint* features [[buffer(2)]], device const uint* counts [[buffer(3)]],
                              constant Partition& j [[buffer(4)]], device Entry* dst [[buffer(5)]],
                              uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
                              uint simd [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint totals[4];
    uint f=features[g.y], p=g.x*TILE+tid*PER, base=j.base+f*j.size, c=0;
    Entry e[PER]; bool left[PER];
    for(uint i=0;i<PER && p+i<j.size;i++) { e[i]=src[base+p+i]; left[i]=route[e[i].row]; c+=left[i]; }
    uint offset=simd_prefix_exclusive_sum(c), sum=simd_sum(c);
    if(!lane) totals[simd]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    offset+=counts[g.y*j.tiles+g.x];
    for(uint i=0;i<simd;i++) offset+=totals[i];
    uint l=j.base+f*j.left+offset;
    uint r=j.base+j.columns*j.left+f*(j.size-j.left)+(p-offset);
    for(uint i=0;i<PER && p+i<j.size;i++) if(left[i]) dst[l++]=e[i]; else dst[r++]=e[i];
}
// One SIMD group stably partitions a sorted feature and scores both child
// columns while they are in cache. All class and prefix counts are integers.
struct Family {
    uint base, left, right, totalL[16], totalR[16], activeL, activeR;
};

template <uint K>
inline float frontier_score(device const Entry* data, device const int* y, uint n,
                           device const uint* total, uint k, uint minleaf, uint lane) {
    if (order_key(data[n-1].value) <= order_key(data[0].value+1.e-7f))
        return as_type<float>(0x7fc00000u);
    uint carry[K] = {};
    const uint through_lane = 0xffffffffu >> (31u-lane);
    float best=-INFINITY;
    for (uint start=0;start<n-1;start+=32) {
        uint i=start+lane, cut=i+1;
        uint label=i<n ? uint(y[data[i].row]) : k;
        uint remain=cut;
        float ls=0.f,rs=0.f;
        for (uint c=0;c<K;++c) {
            if (c>=k) break;
            uint l=remain;
            if (c+1<k) {
                const uint votes = uint(ulong(simd_ballot(label == c)));
                l = carry[c] + popcount(votes & through_lane);
                carry[c] += popcount(votes);
            }
            remain-=l;
            float a=float(l), b=float(total[c]-l);
            ls=fma(a,a,ls);rs=fma(b,b,rs);
        }
        if (cut>=minleaf && cut<n && n-cut>=minleaf &&
            order_key(data[cut].value)>order_key(data[i].value+1.e-7f))
            best=max(best,ls/float(cut)+rs/float(n-cut));
    }
    return simd_max(best);
}

template <uint K>
inline void frontier_columns(device const Entry* src, device Entry* dst, device const uchar* side,
    device const int* labels, device const Family* families, device float2* scores,
    constant uint3& cfg, uint column, uint lane) {
    uint d=cfg.x, k=cfg.y, leaf=cfg.z;
    uint f=column%d, j=column/d;
    device const Family& p=families[j];
    uint size=p.left+p.right;
    src+=p.base+f*size;
    device Entry* left=dst+p.base+f*p.left;
    device Entry* right=dst+p.base+d*p.left+f*p.right;
    uint prefix=0;
    for (uint at=0;at<size;at+=32) {
        uint i=at+lane;
        Entry e={}; uint l=0;
        if(i<size){e=src[i];l=uint(side[e.row]);}
        uint offset=prefix+simd_prefix_exclusive_sum(l);
        if(i<size){if(l) left[offset]=e;else right[i-offset]=e;}
        prefix+=simd_sum(l);
    }
    simdgroup_barrier(mem_flags::mem_device);
    float2 best=float2(-INFINITY);
    if(p.activeL) best.x=frontier_score<K>(left,labels,p.left,p.totalL,k,leaf,lane);
    if(p.activeR) best.y=frontier_score<K>(right,labels,p.right,p.totalR,k,leaf,lane);
    if(!lane) scores[column]=best;
}
#define FRONTIER(NAME,K) kernel void NAME(device const Entry* src [[buffer(0)]], device Entry* dst [[buffer(1)]], \
    device const uchar* side [[buffer(2)]], device const int* labels [[buffer(3)]], \
    device const Family* families [[buffer(4)]], device float2* scores [[buffer(5)]], \
    constant uint3& cfg [[buffer(6)]],uint pos [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) \
    {frontier_columns<K>(src,dst,side,labels,families,scores,cfg,pos/32,lane);}
FRONTIER(frontier_binary,2)
FRONTIER(frontier_four,4)
FRONTIER(frontier_other,16)
)METAL";
