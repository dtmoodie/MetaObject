#pragma once
#include "MetaObject/params/ParamInfo.hpp"
#include <MetaObject/core/detail/HelperMacros.hpp>

#include "RuntimeObjectSystem/ISimpleSerializer.h"
#include "cereal/cereal.hpp"

namespace mo
{
    template <typename T>
    struct argument_type;
    template <typename T, typename U>
    struct argument_type<T(U)>
    {
        typedef U type;
    };
}


// NB: the helper names are unique per param (##NAME) and no __COUNTER__ is
// consumed -- the getPtr/NUM_FIELDS field-index scheme requires that every
// __COUNTER__ expansion between MO_DERIVE and MO_END emits exactly one getPtr.
// The visitor-based reflection path (reflect/reflectStatic) is not used at
// this revision, so the recursive counting into a REFLECT_START terminator
// (which MO_DERIVE classes do not emit) has been dropped.
#define ENUM_PARAM_(NAME, ...)                                                                                         \
    template <class V, class... Args, mo::VisitationType FILTER>                                                       \
    inline void reflectHelper_##NAME(V& visitor,                                                                       \
                                     mo::VisitationFilter<FILTER> filter,                                              \
                                     mo::MemberFilter<mo::CONTROL> param,                                              \
                                     Args&&... args)                                                                   \
    {                                                                                                                  \
        visitor(mo::tagData(&NAME), mo::Name(#NAME), mo::tagParam(NAME##_param), std::forward<Args>(args)...);         \
        if (FILTER == mo::INIT)                                                                                        \
        {                                                                                                              \
            NAME.setValue(ENUM_EXPAND(__VA_ARGS__));                                                                   \
        }                                                                                                              \
    }                                                                                                                  \
    template <class V, class... Args, mo::VisitationType FILTER>                                                       \
    static inline void reflectHelperStatic_##NAME(V& visitor,                                                          \
                                                  mo::VisitationFilter<FILTER> filter,                                 \
                                                  mo::MemberFilter<mo::CONTROL> param,                                 \
                                                  Args&&... args)                                                      \
    {                                                                                                                  \
        visitor(mo::Name(#NAME),                                                                                        \
                mo::tagType<typename std::decay<decltype(THIS_CLASS::NAME)>::type>(),                                  \
                std::forward<Args>(args)...);                                                                          \
    }

#define TOOLTIP_(NAME, TOOLTIP_, N)                                                                                    \
    template <class C, class V, class... Args>                                                                         \
    static inline void reflectHelper(                                                                                  \
        C* , V& visitor, mo::VisitationFilter<mo::TOOLTIP> filter, const ct::Indexer<__COUNTER__> cnt, Args&&... args)  \
    {                                                                                                                  \
        visitor(mo::Name(#NAME), mo::Tooltip(TOOLTIP_), cnt, std::forward<Args>(args)...);                             \
        reflectHelper(visitor, filter, --cnt, std::forward<Args>(args)...);                                            \
    }

#define STATUS_(type_, name, init, N) VISIT(name, mo::STATUS, init)
