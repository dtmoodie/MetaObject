#ifndef MO_PARAMS_SUBSCRIBERANY_HPP
#define MO_PARAMS_SUBSCRIBERANY_HPP
#include "ISubscriber.hpp"
#include "TParam.hpp"
namespace mo
{
    // Type-erased input slot: accepts a publisher of any type and exposes
    // it through ISubscriber so nodes can attach dynamic, unnamed inputs
    // (see aqcore's JSONWriter/JSONReader). Data is consumed through
    // getPublisher(), so the typed data accessors below stay empty.
    class MO_EXPORTS SubscriberAny : public TParam<ISubscriber>
    {
      public:
        SubscriberAny(const std::string& name = "");

        // TParam<ISubscriber> does not override IParam::print (the base
        // interface carries no value), so without this SubscriberAny stays
        // abstract and cannot be instantiated (see aqcore JSONWriter)
        std::ostream& print(std::ostream& os) const override;

        bool acceptsPublisher(const IPublisher& param) const override;
        bool acceptsType(const mo::TypeInfo& type) const override;

        IPublisher* getPublisher() const override;
        bool setInput(std::shared_ptr<IPublisher> param) override;
        bool setInput(IPublisher* param = nullptr) override;
        std::vector<mo::TypeInfo> getInputTypes() const override;
        bool isInputSet() const override;
        IDataContainerConstPtr_t getCurrentData(IAsyncStream* = nullptr) const override;
        bool hasNewData() const override;
        boost::optional<mo::Header> getNewestHeader() const override;
        IDataContainerConstPtr_t getData(const mo::Header* = nullptr, IAsyncStream* = nullptr) override;
        std::vector<mo::Header> getAvailableHeaders() const override;

      private:
        std::shared_ptr<IPublisher> m_shared_publisher;
        IPublisher* m_publisher = nullptr;
    };
} // namespace mo

#endif // MO_PARAMS_SUBSCRIBERANY_HPP
