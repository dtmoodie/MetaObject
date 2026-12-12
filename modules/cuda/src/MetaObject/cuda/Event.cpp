#include "Event.hpp"
#include "Stream.hpp"
#include <MetaObject/logging/logging.hpp>

#include <MetaObject/thread/FiberProperties.hpp>
#include <MetaObject/thread/Mutex.hpp>
#include <boost/fiber/operations.hpp>
#include <boost/fiber/pooled_fixedsize_stack.hpp>

#include <cuda_runtime_api.h>

#include <memory>
#include <mutex>

namespace mo
{

    namespace cuda
    {

        struct Event::Impl
        {
            mutable Mutex m_mtx;
            mutable std::shared_ptr<CUevent_st> m_event;
            std::function<void(void)> m_cb;
            ObjectPool<CUevent_st>* m_event_pool;
            volatile mutable bool m_complete;

            bool queryCompletion() const
            {
                Mutex::Lock_t lock(m_mtx);
                if (m_complete)
                {
                    return m_complete;
                }

                MO_ASSERT(m_event != nullptr);
                if (cudaEventQuery(m_event.get()) == cudaSuccess)
                {
                    m_complete = true;
                    m_event.reset();
                }
                return m_complete;
            }

            bool synchronize(const Duration timeout = 0 * ms) const
            {
                if (m_complete)
                {
                    return true;
                }
                MO_ASSERT(m_event != nullptr);
                if (timeout == 0 * ms)
                {
                    while (!queryCompletion())
                    {
                        boost::this_fiber::yield();
                    }
                    return m_complete;
                }
                auto now = Time::now();
                const auto end = now + timeout;

                while (now <= end && !queryCompletion())
                {
                    boost::this_fiber::yield();
                    now = Time::now();
                }
                return m_complete;
            }
        };

        std::shared_ptr<CUevent_st> Event::create()
        {
            cudaEvent_t event = nullptr;
            cudaEventCreate(&event);
            return std::shared_ptr<CUevent_st>(event, [](cudaEvent_t ev) { cudaEventDestroy(ev); });
        }

        Event::Event(ObjectPool<CUevent_st>* event_pool)
            : m_impl(new Impl())
        {
            m_impl->m_complete = false;
            m_impl->m_event_pool = event_pool;
        }

        void Event::record(Stream& stream)
        {
            Mutex::Lock_t lock(m_impl->m_mtx);
            MO_ASSERT(m_impl->m_event == nullptr);
            m_impl->m_event = m_impl->m_event_pool->get();
            cudaStream_t st = stream;
            cudaEventRecord(m_impl->m_event.get(), st);
        }

        bool Event::queryCompletion() const
        {
            return m_impl->queryCompletion();
        }

        bool Event::synchronize(const Duration timeout) const
        {
            return m_impl->synchronize(timeout);
        }

        Event::operator cudaEvent_t()
        {
            Mutex::Lock_t lock(m_impl->m_mtx);
            if (m_impl->m_event)
            {
                return m_impl->m_event.get();
            }
            return nullptr;
        }

        Event::operator constCudaEvent_t() const
        {
            Mutex::Lock_t lock(m_impl->m_mtx);
            if (m_impl->m_event)
            {
                return m_impl->m_event.get();
            }
            return nullptr;
        }

        void Event::setCallback(std::function<void(void)>&& cb)
        {
            Mutex::Lock_t lock(m_impl->m_mtx);
            MO_ASSERT(m_impl->m_event != nullptr);
            MO_ASSERT(!m_impl->m_cb);
            m_impl->m_cb = std::move(cb);
            auto impl = m_impl;
            boost::fibers::pooled_fixedsize_stack stack_alloc(8 * 1024 * 1024);
            boost::fibers::fiber fib(
                std::allocator_arg,
                stack_alloc,
                [impl]() {
                    impl->synchronize();
                    impl->m_cb();
                });
            // A raw fiber carries no property change, so the scheduler's
            // property_change hook (which moves a fresh fiber into the
            // work queue) would never fire and the fiber would never run.
            // Force the hook with default properties.
            fib.properties<mo::FiberProperty>().forceNotify();
            fib.detach();
        }
    } // namespace cuda
} // namespace mo
