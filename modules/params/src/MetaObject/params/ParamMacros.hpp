#pragma once

// ENUM_PARAM expands to mo::EnumParam members; the macro must be
// self-contained (consumers may include this header before any types
// header, as the params/object test TUs do).
#include <MetaObject/types/file_types.hpp>

#include <MetaObject/core/detail/Enums.hpp>
#include <MetaObject/core/detail/HelperMacros.hpp>
#include <MetaObject/params/IParam.hpp>
#include <MetaObject/params/TParamPtr.hpp>
#include <MetaObject/params/TPublisher.hpp>
#include <MetaObject/params/TSubscriberPtr.hpp>
#include <MetaObject/params/detail/ParamMacrosImpl.hpp>

// NB: the last parameter is variadic (not a fixed `INIT`), because PARAM /
// STATE / STATUS forward their own `__VA_ARGS__` into it. A fixed-arity
// `INIT` would re-split a brace-initialized default containing commas
// (e.g. `PARAM(cv::Size, sz, {200, 200})`) at this call site and fail with
// "macro passed 5 arguments, but takes just 4".
#define REFLECT_INTERNAL_WITH_FLAG(FLAGS, TYPE, NAME, ...)                                                            \
    TYPE NAME = __VA_ARGS__;                                                                                           \
    static inline TYPE initializer_##NAME()                                                                            \
    {                                                                                                                  \
        return __VA_ARGS__;                                                                                            \
    }                                                                                                                  \
    constexpr static auto getPtr(const ct::Indexer<__COUNTER__ - REFLECT_COUNT_BEGIN>)                                 \
    {                                                                                                                  \
        return ct::makeMemberObjectPointer<FLAGS>(                                                                     \
            #NAME, &DataType::NAME, ct::makeInitializer(&DataType::initializer_##NAME, #__VA_ARGS__));                \
    }

#define PARAM(TYPE, NAME, ...)                                                                                         \
    REFLECT_INTERNAL_MEMBER(mo::TControlParam<TYPE*>, NAME##_param)                                                    \
    REFLECT_INTERNAL_WITH_FLAG(mo::ParamReflectionFlags::kCONTROL, TYPE, NAME, __VA_ARGS__)

// Emits the same two reflected fields PARAM emits: the `name_param`
// TControlParam wrapper (registered via T::addParam by
// MetaObjectInfo::initParam) and the raw `name` member, which carries an
// initializer that populates the enum values. The raw member's getPtr entry
// is what the TControlParam initParam overload finds through indexOfField to
// apply the initializer and set the user-data pointer; without it the param
// is never registered and EnumParam::getValue() throws on the empty value
// list. (The old visitor-based ENUM_PARAM_ helpers are kept below for
// compatibility but are not used by the ct::Reflect-driven path.)
#define ENUM_PARAM(name, ...)                                                                                          \
    /* NB: every __COUNTER__ expansion between MO_DERIVE and MO_END must        \
       correspond to exactly one getPtr, or NUM_FIELDS/getPtr indices          \
       disagree and ct::Reflect routing breaks */                              \
    REFLECT_INTERNAL_MEMBER(mo::TParamPtr<mo::EnumParam>, name##_param)                                                \
    mo::EnumParam name;                                                                                                \
    static inline mo::EnumParam initializer_##name()                                                                   \
    {                                                                                                                  \
        mo::EnumParam e;                                                                                               \
        e.setValue(ENUM_EXPAND(__VA_ARGS__));                                                                          \
        return e;                                                                                                      \
    }                                                                                                                  \
    constexpr static auto getPtr(const ct::Indexer<__COUNTER__ - REFLECT_COUNT_BEGIN>)                                 \
    {                                                                                                                  \
        return ct::makeMemberObjectPointer<mo::ParamReflectionFlags::kCONTROL>(                                        \
            #name, &DataType::name, ct::makeInitializer(&DataType::initializer_##name, #__VA_ARGS__));                \
    }

#define RANGED_PARAM(type, name, init, min, max)

#define INPUT(TYPE, NAME)                                                                                              \
    REFLECT_INTERNAL_WITH_FLAG(mo::ParamReflectionFlags::kOUTPUT, mo::TSubscriberPtr<TYPE>::Input_t, NAME, nullptr)    \
    REFLECT_INTERNAL_MEMBER(mo::TSubscriberPtr<TYPE>, NAME##_param)

// NB: the runtime kOPTIONAL flag is what Algorithm::checkInputs /
// ParameterSynchronizer consult, and at this revision runtime flags are only
// set in param constructors, so the _param member is a TFSubscriberPtr that
// appends the flag at construction (the old TFSubscriberPtr was dropped in
// the params refactor).
#define OPTIONAL_INPUT_1(type, name)                                                                                   \
    REFLECT_INTERNAL_WITH_FLAG(mo::ParamReflectionFlags::kOUTPUT | mo::ParamReflectionFlags::kOPTIONAL,                \
                               mo::TSubscriberPtr<type>::Input_t,                                                      \
                               name,                                                                                   \
                               nullptr)                                                                                \
    using name##_Subscriber_t = mo::TFSubscriberPtr<type, mo::ParamFlags::kOPTIONAL>;                                  \
    REFLECT_INTERNAL_MEMBER(name##_Subscriber_t, name##_param)

#define OPTIONAL_INPUT_2(type, name, init)                                                                             \
    REFLECT_INTERNAL_WITH_FLAG(mo::ParamReflectionFlags::kOUTPUT | mo::ParamReflectionFlags::kOPTIONAL,                \
                               mo::TSubscriberPtr<type>::Input_t,                                                      \
                               name,                                                                                   \
                               init)                                                                                   \
    using name##_Subscriber_t = mo::TFSubscriberPtr<type, mo::ParamFlags::kOPTIONAL>;                                  \
    REFLECT_INTERNAL_MEMBER(name##_Subscriber_t, name##_param)

#define OPTIONAL_INPUT(type, ...) CT_PP_OVERLOAD(OPTIONAL_INPUT_, __VA_ARGS__)(type, __VA_ARGS__)

// Same as FLAGGED_INPUT semantics from before the params refactor: a subscriber
// with an extra runtime param flag (e.g. kOPTIONAL, kREQUIRE_BUFFERED)
#define FLAGGED_INPUT(FLAG, TYPE, NAME)                                                                                \
    REFLECT_INTERNAL_WITH_FLAG(mo::ParamReflectionFlags::kOUTPUT, mo::TSubscriberPtr<TYPE>::Input_t, NAME, nullptr)    \
    using NAME##_Subscriber_t = mo::TFSubscriberPtr<TYPE, FLAG>;                                                       \
    REFLECT_INTERNAL_MEMBER(NAME##_Subscriber_t, NAME##_param)

#define STATE(TYPE, NAME, ...)                                                                                         \
    REFLECT_INTERNAL_MEMBER(mo::TParamPtr<TYPE>, NAME##_param)                                                         \
    REFLECT_INTERNAL_WITH_FLAG(mo::ParamReflectionFlags::kSTATE, TYPE, NAME, __VA_ARGS__)

#define STATUS(TYPE, NAME, ...)                                                                                        \
    REFLECT_INTERNAL_MEMBER(mo::TParamPtr<TYPE>, NAME##_param)                                                         \
    REFLECT_INTERNAL_WITH_FLAG(mo::ParamReflectionFlags::kSTATUS, TYPE, NAME, __VA_ARGS__)

// These don't use CT's REFLECT_INTERNAL... macros because we want init##NAME to return TYPE whereas
#define OUTPUT_1(TYPE, NAME)                                                                                           \
    mo::TPublisher<TYPE> NAME;                                                                                         \
    constexpr static auto getPtr(const ct::Indexer<__COUNTER__ - REFLECT_COUNT_BEGIN>)                                 \
    {                                                                                                                  \
        return ct::makeMemberObjectPointer(#NAME, &DataType::NAME);                                                    \
    }

#define OUTPUT_2(TYPE, NAME, INIT)                                                                                     \
    mo::TPublisher<TYPE> NAME;                                                                                         \
    inline static TYPE init##NAME()                                                                                    \
    {                                                                                                                  \
        return INIT;                                                                                                   \
    }                                                                                                                  \
    constexpr static auto getPtr(const ct::Indexer<__COUNTER__ - REFLECT_COUNT_BEGIN>)                                 \
    {                                                                                                                  \
        return ct::makeMemberObjectPointer(                                                                            \
            #NAME, &DataType::NAME, ct::Initializer<TYPE>(&DataType::init##NAME, #INIT));                              \
    }

#ifdef _MSC_VER
#define OUTPUT(TYPE, ...) CT_PP_CAT(CT_PP_OVERLOAD(OUTPUT_, __VA_ARGS__)(TYPE, __VA_ARGS__), CT_PP_EMPTY())
#else
#define OUTPUT(TYPE, ...) CT_PP_OVERLOAD(OUTPUT_, __VA_ARGS__)(TYPE, __VA_ARGS__)
#endif

#define SOURCE_1(TYPE, NAME)                                                                                           \
    mo::TFPublisher<TYPE, mo::ParamFlags::kOUTPUT | mo::ParamFlags::kSOURCE> NAME;                                     \
    constexpr static auto getPtr(const ct::Indexer<__COUNTER__ - REFLECT_COUNT_BEGIN>)                                 \
    {                                                                                                                  \
        return ct::makeMemberObjectPointer<mo::ParamReflectionFlags::kSOURCE>(#NAME, &DataType::NAME);                 \
    }

#define SOURCE_2(TYPE, NAME, INIT)                                                                                     \
    mo::TFPublisher<TYPE, mo::ParamFlags::kOUTPUT | mo::ParamFlags::kSOURCE> NAME;                                     \
    inline static TYPE init##NAME()                                                                                    \
    {                                                                                                                  \
        return INIT;                                                                                                   \
    }                                                                                                                  \
    constexpr static auto getPtr(const ct::Indexer<__COUNTER__ - REFLECT_COUNT_BEGIN>)                                 \
    {                                                                                                                  \
        return ct::makeMemberObjectPointer<mo::ParamReflectionFlags::kSOURCE>(                                         \
            #NAME, &DataType::NAME, ct::Initializer<TYPE>(&DataType::init##NAME, #INIT));                              \
    }

#ifdef _MSC_VER
#define SOURCE(TYPE, ...) CT_PP_CAT(CT_PP_OVERLOAD(SOURCE_, __VA_ARGS__)(TYPE, __VA_ARGS__), CT_PP_EMPTY())
#else
#define SOURCE(TYPE, ...) CT_PP_OVERLOAD(SOURCE_, __VA_ARGS__)(TYPE, __VA_ARGS__)
#endif

// OUTPUT with an extra runtime param flag (e.g. kUNSTAMPED) on the publisher;
// ported from pre-refactor. The TFPublisher ctor sets the runtime flags from
// the template argument; the reflection flag stays kSOURCE as before.
#define OUTPUT_WITH_FLAG_1(TYPE, FLAG, NAME)                                                                           \
    mo::TFPublisher<TYPE, mo::ParamFlags::kOUTPUT | FLAG> NAME;                                                        \
    constexpr static auto getPtr(const ct::Indexer<__COUNTER__ - REFLECT_COUNT_BEGIN>)                                 \
    {                                                                                                                  \
        return ct::makeMemberObjectPointer<mo::ParamReflectionFlags::kSOURCE>(#NAME, &DataType::NAME);                 \
    }

#define OUTPUT_WITH_FLAG_2(TYPE, FLAG, NAME, INIT)                                                                     \
    mo::TFPublisher<TYPE, mo::ParamFlags::kOUTPUT | FLAG> NAME;                                                        \
    inline static TYPE init##NAME()                                                                                    \
    {                                                                                                                  \
        return INIT;                                                                                                   \
    }                                                                                                                  \
    constexpr static auto getPtr(const ct::Indexer<__COUNTER__ - REFLECT_COUNT_BEGIN>)                                 \
    {                                                                                                                  \
        return ct::makeMemberObjectPointer<mo::ParamReflectionFlags::kSOURCE>(                                         \
            #NAME, &DataType::NAME, ct::Initializer<TYPE>(&DataType::init##NAME, #INIT));                              \
    }

#ifdef _MSC_VER
#define OUTPUT_WITH_FLAG(TYPE, FLAG, ...)                                                                              \
    CT_PP_CAT(CT_PP_OVERLOAD(OUTPUT_WITH_FLAG_, __VA_ARGS__)(TYPE, FLAG, __VA_ARGS__), CT_PP_EMPTY())
#else
#define OUTPUT_WITH_FLAG(TYPE, FLAG, ...) CT_PP_OVERLOAD(OUTPUT_WITH_FLAG_, __VA_ARGS__)(TYPE, FLAG, __VA_ARGS__)
#endif