#include "../../src/batch_cpu.hpp"
#include "highway_ops.hpp"

namespace batch_lab
{
	auto highway() -> Path
	{
		static_assert(HighwayOps<float>::width == 4);
		return highway_path("hwy128");
	}
	auto highway_wide() -> bool
	{
		static const bool supported =
			almond::math::batch::detail::cpu().wide_profile() && (hwy::SupportedTargets() & HWY_AVX2) != 0;
		return supported;
	}
	namespace
	{
		template <class T>
		void choose(Job job, const Work<T>& w)
		{
			const auto path = highway_wide() ? highway_avx() : highway();
			if constexpr (sizeof(T) == 4)
				path.f32(job, w);
			else
				path.f64(job, w);
		}
	} // namespace
	auto highway_dynamic() -> Path
	{
		return {"highway", highway_wide() ? 8U : 4U, choose<float>, choose<double>, true};
	}
} // namespace batch_lab
