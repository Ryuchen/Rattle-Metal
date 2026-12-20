#pragma once
#import <Metal/Metal.h>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Buffer = id<MTLBuffer>;

struct Binding {
    Buffer buffer;
    size_t offset;
    Binding(Buffer buffer, size_t offset = 0) : buffer(buffer), offset(offset) {}
};

struct GPU {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;

    explicit GPU(NSString *path) {
        if (!queue) throw runtime_error("No Metal command queue");
        NSError *error = nil;
        if ([path.pathExtension isEqualToString:@"metallib"]) {
            library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
        } else {
            NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
            if (!source) throw runtime_error(error.localizedDescription.UTF8String);
            auto options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe;
            library = [device newLibraryWithSource:source options:options error:&error];
        }
        if (!library) throw runtime_error(error.localizedDescription.UTF8String);
    }

    Buffer output(size_t bytes) {
        auto buf = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) throw runtime_error("Metal allocation failed");
        memset(buf.contents, 0x55, bytes);
        return buf;
    }

    template<class T> Buffer input(const vector<T>& values) {
        auto buf = [device newBufferWithBytes:values.data() length:values.size() * sizeof(T)
                                     options:MTLResourceStorageModeShared];
        if (!buf) throw runtime_error("Metal upload failed");
        return buf;
    }

    Buffer scalar(unsigned value) {
        auto buf = output(sizeof(value));
        memcpy(buf.contents, &value, sizeof(value));
        return buf;
    }

    void run(NSString *name, MTLSize groups, unsigned threads, const vector<Binding>& buffers,
             initializer_list<unsigned> constants = {}, unsigned height = 1) {
        NSError *error = nil;
        auto fn = [library newFunctionWithName:name];
        if (!fn) throw runtime_error(string("Missing shader: ") + name.UTF8String);
        auto pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) throw runtime_error(error.localizedDescription.UTF8String);
        if (pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < threads * height)
            throw runtime_error(string("Unsupported thread layout: ") + name.UTF8String);
        auto command = [queue commandBuffer];
        auto encoder = [command computeCommandEncoder];
        if (!encoder) throw runtime_error("Metal encoder unavailable");
        [encoder setComputePipelineState:pipeline];
        unsigned slot = 0;
        for (auto buf : buffers) [encoder setBuffer:buf.buffer offset:buf.offset atIndex:slot++];
        for (auto value : constants) [encoder setBytes:&value length:sizeof(value) atIndex:slot++];
        [encoder dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, height, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            throw runtime_error(command.error.localizedDescription.UTF8String);
    }
};

template<class T>
void compare(const string& name, Buffer output, const vector<T>& expected) {
    if (output.length != expected.size() * sizeof(T)) throw runtime_error(name + " size mismatch");
    auto got = static_cast<const T*>(output.contents);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (memcmp(got + i, &expected[i], sizeof(T)))
            throw runtime_error(name + " element " + to_string(i) + " expected " +
                                to_string(double(expected[i])) + ", got " + to_string(double(got[i])));
    }
}
