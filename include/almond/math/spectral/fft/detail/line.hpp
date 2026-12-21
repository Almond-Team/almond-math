#pragma once
#include <memory_resource>
#include <vector>

#include "almond/math/spectral/fft/layout.hpp"
namespace almond::math::spectral::fft_detail
{
	/// Plan-owned tables. apply() only touches two disjoint rows and 2*M optional Bluestein elements.
	template <Precision T>
	class Line
	{
		using C = numbers::Complex<T>;

	public:
		Line(std::size_t n, std::size_t m, Direction direction, std::pmr::memory_resource& resource);
		Line(Line&&) noexcept = default;
		Line(const Line&) = delete;
		[[nodiscard]] auto convolution_size() const noexcept
		{
			return kernel_.size();
		}
		void apply(const C* input, C* output, C* scratch) const noexcept;

	private:
		bool inverse_;
		std::pmr::vector<C> roots_, chirp_, kernel_;
	};
	extern template class Line<float>;
	extern template class Line<double>;
} // namespace almond::math::spectral::fft_detail
