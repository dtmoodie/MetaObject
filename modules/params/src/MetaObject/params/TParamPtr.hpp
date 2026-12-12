#pragma once
#include <MetaObject/params/TControlParam.hpp>

namespace mo
{
    // The params-module refactor removed the TParamPtr class; the
    // TControlParam<T*> specialization is its replacement (a param wrapping a
    // user-data pointer, wired up in MetaObjectInfo::initParam by exact member
    // type). This alias keeps the STATE / STATUS / ENUM_PARAM macros -- which
    // still name TParamPtr -- compiling and behaving identically to PARAM
    // (whose member is TControlParam<TYPE*>).
    //
    // NB: must stay an alias (not a derived class) -- initParam dispatches on
    // the exact member type mo::TControlParam<DTYPE*>.
    template <class T>
    using TParamPtr = TControlParam<T*>;
} // namespace mo
