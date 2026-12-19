#pragma once
#define HWY_COMPILE_ONLY_STATIC
#define HWY_DISABLE_PCLMUL_AES
#if defined(__AVX2__)
#define HWY_BASELINE_TARGETS HWY_AVX2
#else
#define HWY_BASELINE_TARGETS HWY_SSE2
#endif
#include <hwy/highway.h>

#include "kernels.hpp"
namespace batch_lab
{
	namespace
	{
		namespace hn = hwy::HWY_NAMESPACE;
		template <class T>
		struct HighwayOps
		{
			using D = hn::ScalableTag<T>;
			using V = hn::Vec<D>;
			static constexpr std::size_t width = hn::MaxLanes(D{});
			static auto load(const T* p)
			{
				return hn::LoadU(D{}, p);
			}
			static void store(T* p, V x)
			{
				hn::StoreU(x, D{}, p);
			}
			static auto splat(T x)
			{
				return hn::Set(D{}, x);
			}
			static auto sqrt(V x)
			{
				return hn::Sqrt(x);
			}
			static auto abs(V x)
			{
				return hn::Abs(x);
			}
			static auto max(V a, V b)
			{
				return hn::Max(a, b);
			}
			static auto pick(auto m, V x, V y)
			{
				return hn::IfThenElse(m, x, y);
			}
			static auto inverse(V x)
			{
				return hn::ApproximateReciprocalSqrt(x);
			}
		};
		auto highway_path(const char* name) -> Path
		{
			using F = HighwayOps<float>;
			using D = HighwayOps<double>;
			static_assert(F::width == HWY_LANES(float));
			return {name, hn::Lanes(F::D{}), dispatch<F, D, float>, dispatch<D, D, double>, true};
		}
	} // namespace
} // namespace batch_lab
