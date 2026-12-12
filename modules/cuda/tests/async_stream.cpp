#include <MetaObject/cuda/AsyncStream.hpp>
#include <MetaObject/cuda/Event.hpp>
#include <MetaObject/cuda/Stream.hpp>
#include <MetaObject/thread/fiber_include.hpp>
#include <MetaObject/types/TDynArray.hpp>

#include <MetaObject/thread/Mutex.hpp>
#include <boost/fiber/operations.hpp>

#include <thrust/device_ptr.h>
#include <thrust/fill.h>

#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include "device_funcs.hpp"

TEST(cuda_stream, creation)
{
    auto stream = mo::IAsyncStream::create();
    auto typed = std::dynamic_pointer_cast<mo::cuda::AsyncStream>(stream);
    ASSERT_NE(typed, nullptr);
}

TEST(cuda_stream, allocate)
{
    auto stream = mo::IAsyncStream::create();
    auto typed = std::dynamic_pointer_cast<mo::cuda::AsyncStream>(stream);
    ASSERT_NE(typed, nullptr);

    auto alloc = typed->deviceAllocator();
    ASSERT_NE(alloc, nullptr);
    auto ptr = alloc->allocate(100 * sizeof(float), sizeof(float));
    ASSERT_NE(ptr, nullptr);

    alloc->deallocate(ptr, 100 * sizeof(float));
}

TEST(cuda_stream, launch)
{
    auto stream = mo::IAsyncStream::create();
    ASSERT_NE(stream, nullptr);
    auto typed0 = std::dynamic_pointer_cast<mo::cuda::AsyncStream>(stream);
    ASSERT_NE(typed0, nullptr);

    stream = mo::IAsyncStream::create();
    ASSERT_NE(stream, nullptr);
    auto typed1 = std::dynamic_pointer_cast<mo::cuda::AsyncStream>(stream);
    ASSERT_NE(typed1, nullptr);
    ASSERT_NE(typed0, typed1);
    ASSERT_NE(typed0->getStream(), typed1->getStream());

    auto alloc = typed0->deviceAllocator();
    ASSERT_NE(alloc, nullptr);
    auto ptr = alloc->allocate(100 * sizeof(float), sizeof(float));
    ASSERT_NE(ptr, nullptr);

    // Keep typed0's stream busy with a bounded, memory-less kernel, so the
    // callback (enqueued behind it) cannot fire while it runs. The
    // spin-on-a-device-flag kernel this test used to launch never terminates
    // until released from another stream, and on some drivers (e.g. RTX 5090
    // + 580.x) an indefinite resident kernel stalls work on other streams,
    // hanging the test at 100% GPU utilization. A bounded kernel cannot
    // stall the device and needs no release.
    cuda_tests::hold(2000000, typed0->getStream()); // ~2 s

    volatile bool callback_invoked = false;
    typed0->enqueueCallback([&callback_invoked]() { callback_invoked = true; });

    ASSERT_EQ(callback_invoked, false);

    boost::this_fiber::sleep_for(std::chrono::milliseconds(10));

    ASSERT_EQ(callback_invoked, false);

    // typed1 is a separate stream, so its work completes while typed0's hold
    // is still running (and long before it finishes). Use a raw stream
    // synchronize rather than AsyncStream::synchronize(): the latter yields
    // until every other fiber has finished as well, which includes the
    // callback fiber still pending behind the hold, and would wait for the
    // hold to complete — defeating the point of the test.
    cudaMemsetAsync(ptr, 0xCD, 100 * sizeof(float), typed1->getStream());
    cudaStreamSynchronize(typed1->getStream());

    ASSERT_EQ(callback_invoked, false);

    while (!callback_invoked)
    {
        boost::this_fiber::yield();
    }
    ASSERT_EQ(callback_invoked, true);
}

// Regression: cuda::AsyncStream::pushWork had the same fiber-orphaning
// defect as the core stream (fresh fiber properties change nothing -> no
// property_change hook -> the work fiber never reached a scheduler queue).
TEST(cuda_stream, push_work_default_properties)
{
    size_t free_bytes = 0, total_bytes = 0;
    if (0 != cudaMemGetInfo(&free_bytes, &total_bytes) || free_bytes < size_t(1024) * 1024 * 1024)
    {
        GTEST_SKIP() << "insufficient free GPU memory";
    }

    auto stream = mo::IAsyncStream::create();
    auto typed = std::dynamic_pointer_cast<mo::cuda::AsyncStream>(stream);
    ASSERT_NE(typed, nullptr);

    bool work_complete = false;
    stream->pushWork([&work_complete]() { work_complete = true; });
    stream->synchronize();
    ASSERT_EQ(work_complete, true);
}

// Consumes ~1 MiB of stack per level without being inlined away.
__attribute__((noinline)) size_t deep_stack_frame(size_t depth)
{
    volatile char frame[1024 * 1024];
    frame[0] = static_cast<char>(depth);
    if (depth > 0)
    {
        return deep_stack_frame(depth - 1) + 1;
    }
    return 1;
}

// Regression: cuda stream fibers ran on the ~64 KiB default fiber stack;
// they now get 8 MiB pooled fixed-size stacks (see core AsyncStream).
TEST(cuda_stream, push_event_deep_stack)
{
    size_t free_bytes = 0, total_bytes = 0;
    if (0 != cudaMemGetInfo(&free_bytes, &total_bytes) || free_bytes < size_t(1024) * 1024 * 1024)
    {
        GTEST_SKIP() << "insufficient free GPU memory";
    }

    auto stream = mo::IAsyncStream::create();
    auto typed = std::dynamic_pointer_cast<mo::cuda::AsyncStream>(stream);
    ASSERT_NE(typed, nullptr);

    size_t result = 0;
    stream->pushEvent([&result]() { result = deep_stack_frame(6); }, 0x4242);
    stream->synchronize();
    ASSERT_EQ(result, 7u);
}

// Regression: Event::setCallback fibers were created with forceNotify too;
// the callback must actually run once the event completes.
TEST(cuda_stream, event_callback)
{
    size_t free_bytes = 0, total_bytes = 0;
    if (0 != cudaMemGetInfo(&free_bytes, &total_bytes) || free_bytes < size_t(1024) * 1024 * 1024)
    {
        GTEST_SKIP() << "insufficient free GPU memory";
    }

    mo::cuda::Stream stream;
    mo::ObjectPool<CUevent_st> event_pool(2);
    mo::cuda::Event ev(&event_pool);

    volatile bool callback_invoked = false;
    ev.setCallback([&callback_invoked]() { callback_invoked = true; });
    ev.record(stream);

    // Event::synchronize yields the fiber until the event completes, which
    // lets the callback fiber (dispatched by the scheduler) run.
    ASSERT_TRUE(ev.synchronize());
    ASSERT_EQ(callback_invoked, true);
}

TEST(cuda_stream, async_copy)
{
    const size_t num_elems = 10000;

    auto stream = mo::IDeviceStream::create();
    ASSERT_NE(stream, nullptr);

    auto typed = std::dynamic_pointer_cast<mo::cuda::AsyncStream>(stream);
    ASSERT_NE(typed, nullptr);

    auto d_alloc = stream->deviceAllocator();
    ASSERT_NE(d_alloc, nullptr);

    mo::TDynArray<float, mo::DeviceAllocator> d_data(d_alloc, num_elems);
    ASSERT_NE(d_data.view().data(), nullptr);
    cuda_tests::set(d_data.mutableView().data(), 1.0F, num_elems, typed->getStream());
    stream->synchronize();

    auto h_alloc = stream->hostAllocator();
    ASSERT_NE(h_alloc, nullptr);
    mo::TDynArray<float, mo::Allocator> h_data(h_alloc, num_elems);
    ASSERT_NE(h_data.view().data(), nullptr);

    cuda_tests::set(d_data.mutableView().data(), 2.0F, num_elems, typed->getStream());
    stream->deviceToHost(h_data.mutableView(), d_data.view());
    stream->synchronize();
    for (size_t i = 0; i < h_data.size(); ++i)
    {
        ASSERT_EQ(h_data.view()[i], 2.0F);
    }

    auto view = h_data.mutableView();
    for (auto& val : view)
    {
        val = 10.0F;
    }
    stream->hostToDevice(d_data.mutableView(), h_data.view());
    cuda_tests::square(d_data.mutableView().data(), d_data.size(), typed->getStream());
    stream->deviceToHost(h_data.mutableView(), d_data.view());
    stream->synchronize();
    for (size_t i = 0; i < h_data.size(); ++i)
    {
        ASSERT_EQ(h_data.view()[i], 100.0F);
    }
}
