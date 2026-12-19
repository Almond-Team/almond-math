#pragma once
#include <xsimd/xsimd.hpp>

#include "kernels.hpp"
namespace batch_lab
{
	namespace
	{
		template <class T, class Arch>
		struct XsimdOps
		{
			using V = xsimd::batch<T, Arch>;
			static constexpr std::size_t width = V::size;
			static auto load(const T* p)
			{
				return V::load_unaligned(p);
			}
			static void store(T* p, V x)
			{
				x.store_unaligned(p);
			}
			static auto splat(T x)
			{
				return V(x);
			}
			static auto sqrt(V x)
			{
				return xsimd::sqrt(x);
			}
			static auto abs(V x)
			{
				return xsimd::abs(x);
			}
			static auto max(V a, V b)
			{
				return xsimd::max(a, b);
			}
			static auto pick(auto m, V x, V y)
			{
				return xsimd::select(m, x, y);
			}
			static auto inverse(V x)
			{
				if constexpr (sizeof(T) == 4)
					return xsimd::rsqrt(x);
				else
					return V(1.) / sqrt(x);
			}
		};
		template <class Arch>
		auto xsimd_path(const char* name) -> Path
		{
			using F = XsimdOps<float, Arch>;
			using D = XsimdOps<double, Arch>;
			return {name, F::width, dispatch<F, D, float>, dispatch<D, D, double>, true};
		}
	} // namespace
} // namespace batch_lab
