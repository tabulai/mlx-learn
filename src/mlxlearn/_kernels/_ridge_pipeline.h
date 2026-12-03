// Load GPU-specific pipeline binaries from the same universal file as the
// portable Metal library. Older drivers or an IR-only build can use the IR.
#pragma once
#import <Metal/Metal.h>

static inline id<MTLBinaryArchive> ridgeArchive(id<MTLDevice> device, NSURL* url) {
    MTLBinaryArchiveDescriptor* description = [MTLBinaryArchiveDescriptor new];
    description.url = url;
    return [device newBinaryArchiveWithDescriptor:description error:nil];
}

static inline id<MTLComputePipelineState> ridgePipeline(id<MTLDevice> device,
        id<MTLFunction> function, id<MTLBinaryArchive> archive, NSError** error) {
    if (archive && function) {
        MTLComputePipelineDescriptor* description = [MTLComputePipelineDescriptor new];
        description.computeFunction = function;
        description.binaryArchives = @[archive];
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithDescriptor:description
            options:MTLPipelineOptionNone reflection:nil error:nil];
        if (pipeline) return pipeline;
    }
    return function ? [device newComputePipelineStateWithFunction:function error:error] : nil;
}
