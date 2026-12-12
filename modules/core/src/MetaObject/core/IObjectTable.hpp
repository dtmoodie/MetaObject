#ifndef MO_CORE_IOBJECT_TABLE_HPP
#define MO_CORE_IOBJECT_TABLE_HPP
#include <MetaObject/core/detail/ObjectConstructor.hpp>
#include <MetaObject/detail/Export.hpp>
#include <MetaObject/detail/TypeInfo.hpp>
#include <MetaObject/logging/logging.hpp>
#include <RuntimeObjectSystem/IObject.h>
#include <RuntimeObjectSystem/shared_ptr.hpp>

#include <memory>
#include <type_traits>

namespace mo
{
    template <class T>
    using SharedPtrType =
        typename std::conditional<std::is_base_of<IObject, T>::value, rcc::shared_ptr<T>, std::shared_ptr<T>>::type;
    template <class T>
    struct TypeFromSharedPtr;
    template <class T>
    struct TypeFromSharedPtr<std::shared_ptr<T>>
    {
        using type = T;
    };
    template <class T>
    struct TypeFromSharedPtr<rcc::shared_ptr<T>>
    {
        using type = T;
    };

    namespace detail
    {
        // ObjectConstructor::createShared() and setSingleton() callers
        // produce std::shared_ptr. When SharedPtrType<T> is
        // rcc::shared_ptr<T> (T is an IObject), wrap the live object in an
        // rcc::shared_ptr instead -- the same wrapping TYPE::create() does
        // in MO_REGISTER_OBJECT. rcc::shared_ptr has no conversion from
        // std::shared_ptr, so the wrap must happen here.
        template <class T>
        rcc::shared_ptr<T> toSharedPtrType(rcc::shared_ptr<T> ptr, std::true_type /*T is IObject*/)
        {
            return ptr;
        }
        template <class T>
        rcc::shared_ptr<T> toSharedPtrType(std::shared_ptr<T> ptr, std::true_type /*T is IObject*/)
        {
            return rcc::shared_ptr<T>(*ptr);
        }
        template <class T>
        std::shared_ptr<T> toSharedPtrType(std::shared_ptr<T> ptr, std::false_type /*T is not IObject*/)
        {
            return ptr;
        }
    } // namespace detail

    // interface to object table, not table of IObjects
    struct IObjectTable
    {
        struct MO_EXPORTS IObjectContainer
        {
            using Ptr_t = std::unique_ptr<IObjectContainer>;

            IObjectContainer(const IObjectContainer&) = delete;
            IObjectContainer(IObjectContainer&&) = delete;
            IObjectContainer& operator=(const IObjectContainer&) = delete;
            IObjectContainer& operator=(IObjectContainer&&) = delete;

            IObjectContainer() = default;
            virtual ~IObjectContainer();
        };
        template <class T, class U = T>
        SharedPtrType<T> getObject();
        template <class T>
        SharedPtrType<T> getObjectOptional();

        template <class PTR>
        void setObject(PTR&& obj);

      protected:
        virtual IObjectContainer* getObjectContainer(mo::TypeInfo) const = 0;
        virtual void setObjectContainer(mo::TypeInfo, std::unique_ptr<IObjectContainer>&&) = 0;

      private:
        template <class T>
        struct TObjectContainer : public IObjectContainer
        {
            using Ptr_t = SharedPtrType<T>;
            TObjectContainer(Ptr_t&& ptr)
                : m_ptr(std::move(ptr))
            {
            }
            TObjectContainer(const Ptr_t& ptr)
                : m_ptr(ptr)
            {
            }
            Ptr_t ptr() const
            {
                return m_ptr;
            }

          private:
            Ptr_t m_ptr;
        };
    };

    /////////////////////////////////////////////////////////////
    /// IMPLEMENTATION
    /////////////////////////////////////////////////////////////

    template <class T, class U>
    SharedPtrType<T> IObjectTable::getObject()
    {
        SharedPtrType<T> output;
        mo::TypeInfo tinfo = mo::TypeInfo::create<T>();
        auto container = getObjectContainer(tinfo);
        if (!container)
        {
            ObjectConstructor<U> constructor;
            output = detail::toSharedPtrType<T>(constructor.createShared(), std::is_base_of<IObject, T>());
            std::unique_ptr<IObjectContainer> owning(new TObjectContainer<T>(output));
            container = owning.get();
            setObjectContainer(tinfo, std::move(owning));
        }
        else
        {
            auto tcontainer = dynamic_cast<TObjectContainer<T>*>(container);
            if (tcontainer)
            {
                output = tcontainer->ptr();
            }
            else
            {
                // This should never happen...
                THROW(warn, "Requested datatype does not match container datatype");
            }
        }
        return output;
    }

    template <class T>
    SharedPtrType<T> IObjectTable::getObjectOptional()
    {
        SharedPtrType<T> output;
        mo::TypeInfo tinfo = mo::TypeInfo::create<T>();
        auto container = getObjectContainer(tinfo);
        if (container)
        {
            auto tcontainer = dynamic_cast<TObjectContainer<T>*>(container);
            if (tcontainer)
            {
                output = tcontainer->ptr();
            }
            else
            {
                // This should never happen...
                THROW(warn, "Requested datatype does not match container datatype");
            }
        }

        return output;
    }

    template <class PTR>
    void IObjectTable::setObject(PTR&& obj)
    {
        using T = typename TypeFromSharedPtr<PTR>::type;
        std::unique_ptr<IObjectContainer> container(
            new TObjectContainer<T>(detail::toSharedPtrType<T>(std::move(obj), std::is_base_of<IObject, T>())));
        setObjectContainer(mo::TypeInfo::create<T>(), std::move(container));
    }
} // namespace mo

#endif // MO_CORE_IOBJECT_TABLE_HPP
