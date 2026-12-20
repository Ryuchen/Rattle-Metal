#pragma once
#include "graph.h"
#include "mask.metal"

namespace rattle_metal {
struct MaskReplay {
    NS::SharedPtr<MTL::ComputePipelineState> pipeline;
    optional<replay::Graph> graph;
    int pitch = 0;
    unsigned captures = 0, replays = 0;

    explicit MaskReplay(NS::SharedPtr<MTL::ComputePipelineState> kernel) : pipeline(kernel) {
        if (pipeline->maxTotalThreadsPerThreadgroup() < MaskLayout::threads)
            throw runtime_error("QSA threadgroup exceeds the pipeline limit");
    }

    static void check_view(const A& top) {
        const A* base = &top;
        size_t offset = 0;
        while (auto view = dynamic_cast<const gbr::View*>(base->primitive_ptr().get())) {
            if (view->start > SIZE_MAX - offset) throw invalid_argument("QSA view offset overflow");
            offset += view->start;
            base = &base->inputs().front();
        }
        size_t available = base->size();
        if (!base->has_primitive()) {
            size_t bytes = base->buffer().metal()->length();
            if (base->offset() > bytes || base->offset() % sizeof(unsigned))
                throw invalid_argument("invalid QSA buffer offset");
            size_t capacity = (bytes - base->offset()) / sizeof(unsigned);
            available = base->flags().row_contiguous ? min(available, capacity) : capacity;
        }
        if (offset >= available) throw invalid_argument("QSA view outside storage");
        // Gabbro's materialization kernel computes byte offsets with uint.
        size_t remaining = min(available - offset - 1, size_t(UINT32_MAX / sizeof(unsigned)));
        for (int axis = 0; axis < top.ndim(); ++axis) {
            auto step = top.strides(axis);
            size_t count = top.shape(axis) - 1;
            if (step < 0 || (count && size_t(step) > remaining / count))
                throw invalid_argument("QSA view outside storage");
            remaining -= count * step;
        }
    }

    A run(const A& top, int start, int stride) {
        if (top.ndim() != 2 || top.shape(1) != MaskLayout::width || top.dtype() != gbr::uint32 ||
            start < 0 || stride <= 0 || stride > 262144)
            throw invalid_argument("unexpected QSA input");
        int n = top.shape(0);
        MaskLayout::rows(top.size(), start, stride, size_t(n) * stride);
        check_view(top);
        // Graph::run checks shape and dtype only. Normalize each new view before rebinding.
        replay::V args{gbr::contiguous(top), A(start)};
        if (graph && pitch == stride && graph->shapes.front() == top.shape()) {
            auto result = graph->run(args);
            ++replays;
            return result.front();
        }
        using namespace native;
        Dispatch step{pipeline, MaskLayout::grid<MTL::Size>(n), {MaskLayout::threads, 1, 1},
                      MaskLayout::bind(in(0), in(1), in(2), out(0))};
        auto plan = make_shared<Plan>(vector<Dispatch>{step}, initializer_list<size_t>{});
        A mask({1, 1, n, stride}, gbr::bool_, plan, {args[0], args[1], A(stride)});
        graph.emplace(args, replay::V{mask});
        pitch = stride;
        ++captures;
        return mask;
    }
};
}
