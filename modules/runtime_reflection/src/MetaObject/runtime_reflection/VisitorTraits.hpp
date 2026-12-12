#ifndef MO_VISITATION_VISITORTRAITS_HPP
#define MO_VISITATION_VISITORTRAITS_HPP
#include "StructTraits.hpp"
#include "TraitRegistry.hpp"
#include "type_traits.hpp"

#include <MetaObject/logging/logging.hpp>

#include <ct/reflect.hpp>
#include <ct/reflect/print.hpp>
#include <ct/type_traits.hpp>

#include <sstream>
#include <type_traits>
#include <vector>

namespace mo
{
    using index_t = ct::index_t;
    template <index_t N>
    using Indexer = ct::Indexer<N>;

    template <class T, index_t I>
    auto visitValue(ILoadVisitor& visitor, T& obj, const Indexer<I> idx) -> ct::EnableIf<ct::IsWritable<T, I>::value>
    {
        auto accessor = ct::Reflect<T>::getPtr(idx);
        using Ret_t = decltype(accessor.set(obj));
        Ret_t tmp = accessor.set(obj);
        auto ptr = &tmp;
        visitor(ptr, ct::getName<I, T>());
    }

    template <class T, index_t I>
    auto visitValue(ILoadVisitor&, T&, const Indexer<I>) -> ct::EnableIf<!ct::IsWritable<T, I>::value>
    {
    }

    template <class T>
    void visitHelper(ILoadVisitor& visitor, T& obj, const Indexer<0> idx)
    {
        visitValue(visitor, obj, idx);
    }

    template <class T, index_t I>
    void visitHelper(ILoadVisitor& visitor, T& obj, const Indexer<I> idx)
    {
        visitHelper(visitor, obj, --idx);
        visitValue(visitor, obj, idx);
    }

    template <class T, index_t I>
    auto visitValue(ISaveVisitor& visitor, const T& obj, const ct::Indexer<I> idx)
        -> ct::EnableIf<ct::IsWritable<T, I>::value>
    {
        auto accessor = ct::Reflect<T>::getPtr(idx);
        using RefType = typename ct::ReferenceType<typename ct::GetType<decltype(accessor)>::type>::ConstType;
        RefType ref = static_cast<RefType>(accessor.get(obj));
        visitor(&ref, ct::getName<I, T>());
    }

    template <class T, index_t I>
    auto visitValue(ISaveVisitor&, const T&, const ct::Indexer<I>) -> ct::EnableIf<!ct::IsWritable<T, I>::value>
    {
    }

    template <class T>
    void visitHelper(ISaveVisitor& visitor, const T& obj, const Indexer<0> idx)
    {
        visitValue(visitor, obj, idx);
    }

    template <class T, index_t I>
    void visitHelper(ISaveVisitor& visitor, const T& obj, const Indexer<I> idx)
    {
        visitHelper(visitor, obj, --idx);
        visitValue(visitor, obj, idx);
    }

    template <class T, index_t I, class U = void>
    using EnableVisitation =
        ct::EnableIf<!ct::IsMemberFunction<T, I>::value &&
                         !ct::IsEnumField<decltype(ct::Reflect<T>::getPtr(ct::Indexer<I>{}))>::value,
                     U>;

    template <class T, index_t I, class U = void>
    using DisableVisitation =
        ct::EnableIf<ct::IsMemberFunction<T, I>::value ||
                         ct::IsEnumField<decltype(ct::Reflect<T>::getPtr(ct::Indexer<I>{}))>::value,
                     U>;

    template <class T, index_t I>
    auto visitValue(StaticVisitor& visitor, const Indexer<I> idx) -> EnableVisitation<T, I>
    {
        using Type = typename ct::GetType<decltype(ct::Reflect<T>::getPtr(idx))>::type;
        visitor.visit<typename std::decay<Type>::type>(ct::getName<I, T>());
    }

    template <class T, index_t I>
    auto visitValue(StaticVisitor&, const Indexer<I>) -> DisableVisitation<T, I>
    {
    }

    template <class T>
    void visitHelper(StaticVisitor& visitor, const Indexer<0> idx)
    {
        visitValue<T>(visitor, idx);
    }

    template <class T, index_t I>
    void visitHelper(StaticVisitor& visitor, const Indexer<I> idx)
    {
        visitHelper<T>(visitor, --idx);
        visitValue<T>(visitor, idx);
    }

    // ct now reflects std::vector (ct/types/vector.hpp); without the exclusion
    // below this stage would compete with the container stage in
    // visitor_traits/vector.hpp, and partial ordering cannot decide between
    // candidates whose enable_if positions differ (ambiguous instantiation).
    // Vectors are serialized through the container stage.
    template <class T>
    struct IsStdVector : std::false_type
    {
    };
    template <class T, class A>
    struct IsStdVector<std::vector<T, A>> : std::true_type
    {
    };

    template <class T>
    struct TTraits<T, 4, ct::EnableIf<ct::IsReflected<T>::value && !IsStdVector<T>::value>> : public StructBase<T>
    {
        TTraits()
        {
        }

        void load(ILoadVisitor& visitor, void* instance, const std::string&, size_t) const override
        {
            auto ptr = static_cast<T*>(instance);
            visitHelper(visitor, *ptr, ct::Reflect<T>::end());
        }

        void save(ISaveVisitor& visitor, const void* instance, const std::string&, size_t) const override
        {
            auto ptr = static_cast<const T*>(instance);
            visitHelper(visitor, *ptr, ct::Reflect<T>::end());
        }

        void visit(StaticVisitor& visitor, const std::string&) const override
        {
            visitHelper<T>(visitor, ct::Reflect<T>::end());
        }

        std::string name() const override
        {
            return ct::GetName<T>::getName();
        }
    };

    template <class T>
    struct TTraits<T, 5, ct::EnableIfIsEnum<T>> : public StructBase<T>
    {
        void load(ILoadVisitor& visitor, void* instance, const std::string&, size_t) const override
        {
            auto ptr = static_cast<T*>(instance);
            std::stringstream ss;
            ss << *ptr;
            auto str = ss.str();
            visitor(&str, "value");
            *ptr = ct::fromString<T>(str);
        }

        void save(ISaveVisitor& visitor, const void* instance, const std::string&, size_t) const override
        {
            auto ptr = static_cast<const T*>(instance);
            std::stringstream ss;
            ss << *ptr;
            auto str = ss.str();
            visitor(&str, "value");
        }

        void visit(StaticVisitor& visitor, const std::string&) const override
        {
            visitHelper<T>(visitor, ct::Reflect<T>::end());
        }

        std::string name() const override
        {
            return ct::GetName<T>::getName();
        }
    };

} // namespace mo

#endif // MO_VISITATION_VISITORTRAITS_HPP
