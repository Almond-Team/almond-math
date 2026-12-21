#pragma once
#include <memory_resource>
#include <vector>

#include "almond/math/lie/group.hpp"
#include "almond/math/spectral/sh/basis.hpp"
#include "almond/math/storage/matrix_view.hpp"

namespace almond::math::sh
{
	/// Active rotation. Each real band is stored as a consecutive square row-major matrix.
	class Rotation
	{
	public:
		template <class From, class To>
		[[nodiscard]] static auto make(std::size_t degree, const lie::SO<3, double, From, To>& rotation,
		                               std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
			-> std::expected<Rotation, NumericError>
		{
			std::array<double, 9> first;
			constexpr std::array<unsigned, 3> axes{1, 2, 0};
			constexpr std::array<double, 3> signs{-1, 1, -1};
			for (unsigned i = 0; i < 3; ++i)
				for (unsigned j = 0; j < 3; ++j)
					first[3 * i + j] = signs[i] * signs[j] * rotation.matrix()(axes[i], axes[j]);
			return prepare(degree, first, memory);
		}
		[[nodiscard]] auto degree() const noexcept
		{
			return degree_;
		}
		[[nodiscard]] auto blocks() const& noexcept -> std::span<const double>
		{
			return blocks_;
		}
		auto blocks() const&& -> std::span<const double> = delete;
		[[nodiscard]] auto apply(MatrixView<const double> input, MatrixView<double> output) const noexcept
			-> std::expected<void, NumericError>;

	private:
		static auto prepare(std::size_t, const std::array<double, 9>&, std::pmr::memory_resource&)
			-> std::expected<Rotation, NumericError>;
		Rotation(std::size_t degree, std::pmr::memory_resource& memory) : degree_(degree), blocks_(&memory) {}
		std::size_t degree_;
		std::pmr::vector<double> blocks_;
	};
} // namespace almond::math::sh
