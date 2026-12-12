#include "MetaObject/params/SubscriberAny.hpp"
#include "IDataContainer.hpp"
#include <MetaObject/thread/fiber_include.hpp>
#include <boost/thread/locks.hpp>

namespace mo
{

    SubscriberAny::SubscriberAny(const std::string& name)
    {
        this->setName(name);
        this->appendFlags(ParamFlags::kINPUT);
    }

    std::ostream& SubscriberAny::print(std::ostream& os) const
    {
        // no data type to report (type-erased input); IParam::print is pure
        // and TParam<ISubscriber> does not provide one
        os << this->getTreeName() << " (any)";
        return os;
    }

    bool SubscriberAny::acceptsPublisher(const IPublisher&) const
    {
        return true;
    }

    bool SubscriberAny::acceptsType(const TypeInfo&) const
    {
        return true;
    }

    IPublisher* SubscriberAny::getPublisher() const
    {
        Lock_t lock(this->mtx());
        return m_publisher;
    }

    bool SubscriberAny::setInput(std::shared_ptr<IPublisher> param)
    {
        if (setInput(param.get()))
        {
            Lock_t lock(this->mtx());
            m_shared_publisher = std::move(param);
            return true;
        }
        return false;
    }

    bool SubscriberAny::setInput(IPublisher* param)
    {
        Lock_t lock(this->mtx());
        if (m_publisher != nullptr && m_publisher != param)
        {
            emitUpdate(Header(), UpdateFlags::kINPUT_CLEARED, IAsyncStream::currentRef());
        }
        m_publisher = param;
        if (param)
        {
            emitUpdate(Header(), UpdateFlags::kINPUT_SET, IAsyncStream::currentRef());
        }
        return true;
    }

    std::vector<mo::TypeInfo> SubscriberAny::getInputTypes() const
    {
        // accepts any type; the empty list is "unconstrained"
        return {};
    }

    bool SubscriberAny::isInputSet() const
    {
        Lock_t lock(this->mtx());
        return m_publisher != nullptr;
    }

    IDataContainerConstPtr_t SubscriberAny::getCurrentData(IAsyncStream*) const
    {
        // data is consumed through getPublisher(); nothing is cached here
        return nullptr;
    }

    bool SubscriberAny::hasNewData() const
    {
        return false;
    }

    boost::optional<mo::Header> SubscriberAny::getNewestHeader() const
    {
        IPublisher* publisher = this->getPublisher();
        if (publisher)
        {
            return publisher->getNewestHeader();
        }
        return boost::none;
    }

    IDataContainerConstPtr_t SubscriberAny::getData(const mo::Header*, IAsyncStream*)
    {
        return nullptr;
    }

    std::vector<mo::Header> SubscriberAny::getAvailableHeaders() const
    {
        return {};
    }

} // namespace mo
