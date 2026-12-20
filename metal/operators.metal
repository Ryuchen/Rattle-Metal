// Extracted from Gabbro 54bd9567. Joined shader fragments and normalized indentation.
// SPDX-License-Identifier: Apache-2.0
#include <metal_stdlib>
using namespace metal;

kernel void causal_mask(device const uint* indices,device const int& start,
    device const uint& stride,device bool* mask,uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]){
    uint row=threadgroup_position_in_grid.y,lane=thread_index_in_threadgroup;
    uint end=uint(start)+row+1;
    auto out=mask+row*uint(stride);
    if(end<2048){
        for(uint i=lane;i<uint(stride);i+=512) out[i]=i<end;
        return;
    }
    for(uint i=lane;i<uint(stride);i+=512) out[i]=false;
    threadgroup_barrier(mem_flags::mem_device);
    uint base=indices[row*512+lane]*4;
    for(uint i=0;i<4;i++) out[base+i]=true;
    if(lane<end%4) out[end-1-lane]=true;
}

kernel void top_token(device const half* logits,device uint* ids,
#ifdef DRAFT_ROWS
                      device const int* selection,
#endif
                      uint3 group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]){
    threadgroup float values[32];
    threadgroup uint indices[32];
    float best=-INFINITY;
    uint id=0;
#ifdef DRAFT_ROWS
    uint width=selection[1];
#else
    constexpr uint width=248320;
#endif
    for(uint i=t;i<width;i+=1024){
        float value=logits[group.x*width+i];
        if(value>best){ best=value; id=i; }
    }
    float high=simd_max(best);
    uint first=simd_min(best==high?id:UINT_MAX);
    if(!lane){ values[simd]=high; indices[simd]=first; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!simd){
        high=simd_max(values[lane]);
        first=simd_min(values[lane]==high?indices[lane]:UINT_MAX);
        if(!lane) ids[group.x]=first;
    }
}

// Adapted from oMLX qwen35_moe_router.py via Gabbro.
kernel void select_eight(device const half* logits,device uint* indices,device half* scores,
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){
    uint row=threadgroup_position_in_grid.y,lane=thread_index_in_simdgroup;
    float values[8],peak=-INFINITY;
    for(uint i=0;i<8;i++){
        values[i]=float(logits[256*row+128*(i/4)+4*lane+i%4]);
        peak=max(peak,values[i]);
    }
    peak=simd_max(peak);
    float total=0;
    for(uint group=0;group<2;group++){
        float partial=0;
        for(uint j=4*group;j<4*group+4;j++){
            values[j]=metal::fast::exp(values[j]-peak);
            partial+=values[j];
        }
        total+=simd_sum(partial);
    }
    uint keys[8];
    for(uint i=0;i<8;i++){
        half p=half(values[i]*(1.f/total));
        uint expert=128*(i/4)+4*lane+i%4;
        keys[i]=((uint(as_type<ushort>(p))+1)<<8)|expert;
    }
    uint chosen[8];
    half sum=0;
    for(uint j=0;j<8;j++){
        uint best=0;
        for(uint i=0;i<8;i++) best=max(best,keys[i]);
        uint winner=simd_max(best);
        for(uint i=0;i<8;i++) if(keys[i]==winner) keys[i]=0;
        chosen[j]=winner;
    }
    if(lane==0){
        for(int j=7;j>=0;j--) sum+=as_type<half>(ushort((chosen[j]>>8)-1));
        for(uint j=0;j<8;j++){
            uint key=chosen[7-j];
            indices[row*8+j]=key&255;
            scores[row*8+j]=as_type<half>(ushort((key>>8)-1))/sum;
        }
    }
}

kernel void cache_rows(device const half* old,device const half* rows,device half* dst,
    constant uint& start,constant uint& count,constant uint& capacity,
    constant uint& head_stride,constant uint& row_stride,constant uint& first,
    constant uint& new_head_stride,constant uint& new_row_stride,
    uint3 gid [[thread_position_in_grid]],uint3 grid [[threads_per_grid]]){
    uint row=first+gid.y;
    uint index=(gid.z*capacity+row)*grid.x+gid.x;
    if(row>=start && row<start+count)
        dst[index]=rows[gid.z*new_head_stride+(row-start)*new_row_stride+gid.x];
    else if(row<start)
        dst[index]=old[gid.z*head_stride+row*row_stride+gid.x];
    else dst[index]=0;
}

kernel void kv_pack(device const half* x,device half* out,
    uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    float v=float(x[row*256+i]);
    float peak=simd_max(abs(v));
    half scale=half(max(peak/127.f,0x1p-14f));
    device half* dst=out+row*136;
    if(i%32==0) dst[128+i/32]=scale;
    reinterpret_cast<device char*>(dst)[i]=char(clamp(rint(v/float(scale)),-127.f,127.f));
}

kernel void accepted_history(device const half4* previous,device const half4* qkv,
    device const uint& keep,device half4* history,uint i [[thread_position_in_grid]]){
    uint src=i+keep*2048;
    history[i]=src<6144?previous[src]:qkv[src-6144];
}
