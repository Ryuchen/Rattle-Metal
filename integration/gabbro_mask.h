#pragma once
#include "graph.h"
#include "qsa.h"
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

    static A view_steps(const A& input) {
        const A* base = &input;
        size_t offset = 0;
        while (auto view = dynamic_cast<const gbr::View*>(base->primitive_ptr().get())) {
            if (view->start > SIZE_MAX - offset) throw invalid_argument("QSA view offset overflow");
            offset += view->start;
            base = &base->inputs().front();
        }
        size_t available = base->size();
        if (!base->has_primitive()) {
            size_t bytes = base->buffer().metal()->length();
            if (base->offset() > bytes || base->offset() % input.itemsize())
                throw invalid_argument("invalid QSA buffer offset");
            size_t capacity = (bytes - base->offset()) / input.itemsize();
            available = base->flags().row_contiguous ? min(available, capacity) : capacity;
        }
        if (offset >= available) throw invalid_argument("QSA view outside storage");
        size_t remaining = min(available - offset - 1, size_t(UINT32_MAX));
        unsigned steps[2];
        for (int axis = 0; axis < 2; ++axis) {
            auto step = input.strides(axis);
            size_t count = input.shape(axis) - 1;
            if (step < 0 || step > UINT32_MAX || count * step > remaining)
                throw invalid_argument("QSA view outside storage");
            remaining -= count * step;
            steps[axis] = unsigned(step);
        }
        return A(steps, {2}, gbr::uint32);
    }

    A run(const A& input, int start, int stride) {
        if (input.ndim() != 2 || start < 0 || stride <= 0 || stride > 262144)
            throw invalid_argument("unexpected QSA input");
        int n = input.shape(0);
        MaskLayout::rows(size_t(n) * MaskLayout::width, start, stride, size_t(n) * stride);
        bool scores = input.dtype() == gbr::float32;
        if (scores ? input.shape(1) < max(1, (start + n) / 4)
                   : input.dtype() != gbr::uint32 || input.shape(1) != MaskLayout::width)
            throw invalid_argument("unexpected QSA input");
        replay::V args{input, A(start), view_steps(input)};
        if (graph && pitch == stride && graph->shapes.front() == input.shape() &&
            graph->types.front() == input.dtype()) {
            ++replays;
            return graph->run(args).front();
        }
        using namespace native;
        shared_ptr<Plan> plan;
        if (scores) {
            plan = top_mask_plan(n);
        } else {
            Dispatch step{pipeline, MaskLayout::grid<MTL::Size>(n), {MaskLayout::threads, 1, 1},
                          MaskLayout::bind(in(0), in(1), in(2), out(0), in(3))};
            plan = make_shared<Plan>(vector<Dispatch>{step}, initializer_list<size_t>{});
        }
        A mask({1, 1, n, stride}, gbr::bool_, plan, {input, args[1], A(stride), args[2]});
        graph.emplace(args, replay::V{mask});
        pitch = stride;
        ++captures;
        return graph->run(args).front();
    }
};
}
