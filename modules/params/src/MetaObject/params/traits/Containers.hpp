#ifndef MO_PARAMS_TRAITS_CONTAINERS_HPP
#define MO_PARAMS_TRAITS_CONTAINERS_HPP
#include <MetaObject/params/TStlAllocator.hpp>
#include <MetaObject/runtime_reflection/type_traits.hpp>
namespace mo
{
    template <class T, class E>
    struct ContainerTraits;

    // Is ARG an instantiation of std::vector<T, A> (any allocator)?
    template <class ARG, class T>
    struct IsVectorOfT : std::false_type
    {
    };
    template <class T, class A>
    struct IsVectorOfT<std::vector<T, A>, T> : std::true_type
    {
    };

    // True if any of ARGS is a std::vector<T, A>. Used to keep the variadic
    // create/staticCreate catch-all out of overload resolution when a
    // vector is being forwarded: for lvalue/rvalue arguments the variadic
    // template deduces a non-const reference, which is a *better* conversion
    // sequence than the const& vector overloads, so it would be selected
    // and instantiated with (vector, allocator) -- a std::vector constructor
    // that does not exist (no cross-allocator copy constructor in C++11-17).
    template <class T, class... ARGS>
    struct AnyVectorOfT : std::false_type
    {
    };
    template <class T, class FIRST, class... REST>
    struct AnyVectorOfT<T, FIRST, REST...>
        : std::integral_constant<bool,
                                  IsVectorOfT<typename std::remove_cv<
                                      typename std::remove_reference<FIRST>::type>::type,
                                              T>::value
                                      || AnyVectorOfT<T, REST...>::value>
    {
    };

    template <class T, class A>
    struct ContainerTraits<std::vector<T, A>, ct::EnableIf<std::is_trivially_copyable<T>::value>>
    {
        using type = std::vector<T, TStlAllocator<T>>;
        static constexpr const bool CONST = false;

        ContainerTraits(ParamAllocator::Ptr_t alloc)
            : m_allocator(std::move(alloc))
        {
        }

        ContainerTraits()
        {
        }

        // std::vector has no cross-allocator copy constructor; when the
        // value being created is itself a vector (e.g. publishing a
        // std::vector<T> through a TPublisher), copy the elements through
        // an iterator range instead of forwarding the vector as a
        // constructor argument
        template <class A2>
        type create(const std::vector<T, A2>& v)
        {
            return type(v.begin(), v.end(), TStlAllocator<T>(m_allocator));
        }

        template <class... ARGS>
        ct::EnableIf<!AnyVectorOfT<T, ARGS...>::value, type> create(ARGS&&... args)
        {
            return type(std::forward<ARGS>(args)..., TStlAllocator<T>(m_allocator));
        }

        template <class... ARGS>
        static ct::EnableIf<!AnyVectorOfT<T, ARGS...>::value, type> staticCreate(const ParamAllocator::Ptr_t& alloc,
                                                                                 ARGS&&... args)
        {
            return type(std::forward<ARGS>(args)..., TStlAllocator<T>(alloc));
        }

        template <class A2>
        static type staticCreate(const ParamAllocator::Ptr_t& alloc, const std::vector<T, A2>& v)
        {
            return type(v.begin(), v.end(), TStlAllocator<T>(alloc));
        }

        // Non-template overload for the default-allocator source (the case
        // where publish() forwards the caller's data); it takes precedence
        // over the A2 template above when both match
        static type staticCreate(const ParamAllocator::Ptr_t& alloc, const std::vector<T, std::allocator<T>>& v)
        {
            return type(v.begin(), v.end(), TStlAllocator<T>(alloc));
        }

        ParamAllocator::Ptr_t getAllocator() const
        {
            return m_allocator;
        }

        void record(IAsyncStream& src) const
        {
        }

        void sync(IAsyncStream& dst) const
        {
        }

      private:
        ParamAllocator::Ptr_t m_allocator;
    };

    template <class T>
    struct ContainerTraits<ct::TArrayView<const T>>
    {
        using type = ct::TArrayView<const T>;
        static constexpr const bool CONST = true;

        ContainerTraits(ParamAllocator::Ptr_t)
        {
        }

        ContainerTraits()
        {
        }

        template <class... ARGS>
        type create(ARGS&&... args)
        {
            return type(std::forward<ARGS>(args)...);
        }

        template <class... ARGS>
        static type staticCreate(const ParamAllocator::Ptr_t&, ARGS&&... args)
        {
            return type(std::forward<ARGS>(args)...);
        }

        ParamAllocator::Ptr_t getAllocator() const
        {
            return {};
        }

        void record(IAsyncStream& src) const
        {
        }

        void sync(IAsyncStream& dst) const
        {
        }
    };
} // namespace mo

#endif // MO_PARAMS_TRAITS_CONTAINERS_HPP