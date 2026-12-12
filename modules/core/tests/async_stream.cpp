#include <MetaObject/thread/FiberScheduler.hpp>

#include <MetaObject/core/IAsyncStream.hpp>

#include <MetaObject/thread/ThreadPool.hpp>

#include <boost/fiber/all.hpp>

#include "gtest/gtest.h"

TEST(async_stream, creation)
{
    ASSERT_EQ(mo::IAsyncStream::current(), nullptr);

    auto stream = mo::IAsyncStream::create();
    ASSERT_NE(stream, nullptr);
    ASSERT_EQ(mo::IAsyncStream::current(), stream);
}

TEST(async_stream, work)
{
    auto scheduler = mo::PriorityScheduler::current();
    ASSERT_EQ(scheduler->size(), 1);

    auto stream = mo::IAsyncStream::create();

    bool work_complete = false;
    stream->pushWork([&work_complete]() { work_complete = true; });
    ASSERT_EQ(scheduler->size(), 2);
    boost::this_fiber::sleep_for(std::chrono::milliseconds(100));
    ASSERT_EQ(work_complete, true);
}

TEST(async_stream, work_sync)
{
    auto scheduler = mo::PriorityScheduler::current();
    ASSERT_EQ(scheduler->size(), 1);

    auto stream = mo::IAsyncStream::create();

    bool work_complete = false;
    stream->pushWork([&work_complete]() { work_complete = true; });
    stream->synchronize();
    ASSERT_EQ(work_complete, true);
}

TEST(async_stream, current_stream)
{
    auto scheduler = mo::PriorityScheduler::current();
    ASSERT_EQ(scheduler->size(), 1);

    auto stream = mo::IAsyncStream::create();

    bool check_passes = false;
    stream->pushWork([&check_passes, stream]() { check_passes = stream == mo::IAsyncStream::current(); });
    stream->synchronize();
    ASSERT_EQ(check_passes, true);
}

// Regression: pushWork fibers whose FiberProperty is never modified used to
// be orphaned. The property setters only notify() on a value CHANGE, and a
// fresh fiber already holds every default (id 0, default priority, enabled,
// work), so no setter fired the scheduler's property_change hook and the
// fiber never reached any scheduler's work queue -- pushWork then "succeeded"
// while the work never ran (and synchronize() never observed it).
// AsyncStream::pushWork now force-notifies the fresh fiber's property.
TEST(async_stream, work_default_properties)
{
    auto stream = mo::IAsyncStream::create();

    bool work_complete = false;
    stream->pushWork([&work_complete]() { work_complete = true; });
    stream->synchronize();
    ASSERT_EQ(work_complete, true);
}

// Same regression for the event path: a pushed event (non-zero event id)
// whose property changes nothing must still run.
TEST(async_stream, event_default_properties)
{
    auto stream = mo::IAsyncStream::create();

    bool event_ran = false;
    stream->pushEvent([&event_ran]() { event_ran = true; }, 0x1234);
    stream->synchronize();
    ASSERT_EQ(event_ran, true);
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

// Regression: stream fibers used to run on the ~64 KiB default fiber stack,
// which overflows inside the deep call chains node processing performs
// (cv::imread -> libjpeg/libpng, dlib/CUDA frames) and SIGSEGV'd under
// make_fcontext. Stream fibers now get pthread-like 8 MiB pooled
// fixed-size stacks; six 1 MiB frames (~6 MiB) fit but never did in 64 KiB.
TEST(async_stream, work_deep_stack)
{
    auto stream = mo::IAsyncStream::create();

    size_t result = 0;
    stream->pushWork([&result]() { result = deep_stack_frame(6); });
    stream->synchronize();
    ASSERT_EQ(result, 7u);
}

TEST(async_stream, event_deep_stack)
{
    auto stream = mo::IAsyncStream::create();

    size_t result = 0;
    stream->pushEvent([&result]() { result = deep_stack_frame(6); }, 0x5678);
    stream->synchronize();
    ASSERT_EQ(result, 7u);
}
