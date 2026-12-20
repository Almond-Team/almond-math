#include <array>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "almond/math/storage/matrix_view.hpp"
#include "almond/math/storage/strided_span.hpp"
#include "almond/math/tensor.hpp"
#include "almond/math/tensor/view.hpp"

namespace
{
	using almond::math::MatrixView;
	using almond::math::StridedSpan;
	using almond::math::ViewError;

	template <typename Buffer>
	concept CanBorrow =
		requires(Buffer&& buffer) { MatrixView<const float>::make(std::forward<Buffer>(buffer), 2, 2, 1, 2); };

	static_assert(!CanBorrow<std::vector<float>>);
	static_assert(std::same_as<decltype(std::declval<MatrixView<const float>>()(0, 0)), const float&>);
	static_assert(std::same_as<decltype(std::declval<StridedSpan<const float>>()[0]), const float&>);

	constexpr auto views_preserve_coordinates() -> bool
	{
		std::array coefficients{1, 2, 0, 3, 4, 0, 5, 6};
		const auto column_major = MatrixView<int>::make(std::span{coefficients}, 2, 3, 1, 3);
		const auto row_major = MatrixView<int>::make(std::span{coefficients}, 3, 2, 3, 1);
		if (!column_major || !row_major || (*column_major)(0, 2) != 5)
		{
			return false;
		}
		(*row_major)(2, 1) = 9;
		return coefficients.back() == 9 && (*column_major)(1, 2) == 9 && coefficients.at(5) == 0;
	}

	constexpr auto ranges_are_checked() -> bool
	{
		constexpr auto large = std::numeric_limits<std::size_t>::max();
		std::array coefficients{1, 2, 3, 4};
		const auto buffer = std::span{coefficients};
		const auto empty_matrix = MatrixView<int>::make(std::span<int>{}, 0, 2, 1, 2);
		const auto overflow = MatrixView<int>::make(buffer, 2, 2, 1, large);
		const auto overlaps = MatrixView<int>::make(buffer, 2, 2, 1, 1);
		const auto read_only = MatrixView<const int>::make(std::span<const int, 4>{coefficients}, 2, 2, 1, 1);
		const auto empty = StridedSpan<int>::make(std::span<int>{}, 0);
		const auto invalid_stride = StridedSpan<int>::make(buffer, 1, 0);
		const auto outside = StridedSpan<int>::make(buffer, large, large);
		const auto sample = StridedSpan<int>::make(buffer, 2, 2);
		// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
		return empty_matrix && empty_matrix->empty() && empty && empty->empty() && sample && (*sample)[1] == 3 &&
		       !overflow && overflow.error() == ViewError::outside_buffer && !overlaps &&
		       overlaps.error() == ViewError::overlapping_elements && read_only && !invalid_stride &&
		       invalid_stride.error() == ViewError::invalid_stride && !outside &&
		       outside.error() == ViewError::outside_buffer;
	}

	static_assert(views_preserve_coordinates());
	static_assert(ranges_are_checked());

	using namespace almond::math;
	struct World;
	using X = VectorSpace<2>;
	using Y = dual_t<VectorSpace<3, World>>;
	using Z = VectorSpace<4>;
	using Cube = Tensor<float, Shape<2, 3, 4>>;
	template <typename V>
	concept RepeatedAxes = requires(V v) { v.template permute<0, 1, 1>(); };
	template <typename V>
	concept BorrowTemporary = requires { tensor::borrow<X, Y, Z>(V{}); };
	static_assert(!RepeatedAxes<tensor::View<float, X, Y, Z>> && !BorrowTemporary<Cube>);
	static_assert(std::same_as<decltype(tensor::borrow<X, Y, Z>(std::declval<const Cube&>()).at({})), const float&>);
	constexpr auto typed_views() -> bool
	{
		Cube cube;
		const auto view = tensor::borrow<X, Y, Z>(cube);
		auto rotated = view.permute<2, 0, 1>();
		static_assert(std::same_as<decltype(rotated), tensor::View<float, Z, X, Y>>);
		auto slice = *rotated.fix<1>(1);
		static_assert(std::same_as<decltype(slice), tensor::View<float, Z, Y>>);
		auto scalar = slice.transpose().fix<0>(2)->fix<0>(3);
		scalar->at({}) = 17;
		std::array<float, 24> data{};
		return cube.at({1, 2, 3}) == 17 && rotated.at({3, 1, 2}) == 17 && !view.fix<1>(3) &&
		       !tensor::View<float, X, Y, Z>::make(std::span{data}, {1, 1, 6});
	}
	static_assert(typed_views());
	template <typename V>
	concept RetagVector = requires(V& value) { tensor::borrow<X>(value); };
	static_assert(!RetagVector<Element<VectorSpace<2, World>, float>>);
} // namespace
