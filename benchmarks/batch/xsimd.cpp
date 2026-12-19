#include "../../src/batch_cpu.hpp"
#include "xsimd_ops.hpp"
namespace batch_lab
{
	auto xsimd_sse() -> Path
	{
		return xsimd_path<xsimd::sse2>("xsimd128");
	}
	namespace
	{
		auto selected() -> Path
		{
			if (!almond::math::batch::detail::cpu().wide_profile())
				return xsimd_sse();
			static auto select = xsimd::dispatch<xsimd::arch_list<xsimd::avx2, xsimd::sse2>>(
				[](auto arch)
				{
					if constexpr (std::is_same_v<decltype(arch), xsimd::avx2>)
						return xsimd_avx();
					else
						return xsimd_sse();
				});
			return select();
		}
		template <class T>
		void choose(Job job, const Work<T>& w)
		{
			const auto path = selected();
			if constexpr (sizeof(T) == 4)
				path.f32(job, w);
			else
				path.f64(job, w);
		}
	} // namespace
	auto xsimd_dynamic() -> Path
	{
		return {"xsimd", selected().width, choose<float>, choose<double>, true};
	}
} // namespace batch_lab
