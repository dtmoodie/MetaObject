#ifndef MO_CUDA_COMMON_HPP
#define MO_CUDA_COMMON_HPP
#include <MetaObject/logging/logging.hpp>

#include <cuda_runtime_api.h>
#include <ostream>

#define CUDA_ERROR_CHECK(EXPR)                                                                                         \
    do                                                                                                                 \
    {                                                                                                                  \
        auto ret = (EXPR);                                                                                             \
        if (ret != cudaSuccess)                                                                                        \
            THROW(error, #EXPR " failed! Due to: {}", ret);                                                            \
    } while (0)

namespace fmt
{
    std::string to_string(cudaError err);

    // fmt 9+ (spdlog 1.x) no longer formats types with an ostream
    // operator<< implicitly; opt in for cudaError, streamed via the
    // std::operator<< below (the cudaGetErrorString text, as before).
    template <>
    struct formatter<cudaError> : ostream_formatter
    {
    };
}

namespace std
{
    ostream& operator<<(ostream& os, cudaError);
}

#endif // MO_CUDA_COMMON_HPP
