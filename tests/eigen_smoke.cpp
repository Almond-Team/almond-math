#include <Eigen/Core>
#include <array>
#include <concepts>
#include <limits>
#include <span>
#include <type_traits>

#include "almond/math/interop/eigen.hpp"
#include "almond/math/linalg/linear_map.hpp"
#include "almond/math/linalg/vector.hpp"
#include "runtime_cases.hpp"

namespace
{
	template <typename Matrix, typename Source>
	concept Mappable = requires(Source source) { almond::math::interop::map_eigen<Matrix>(source); };

	template <typename Type>
	concept CanWrite = requires(Type& value) { value(0, 0) = typename Type::Scalar{}; };

	static_assert(!Mappable<Eigen::Matrix<float, 2, 3>, almond::math::MatrixView<double>>);
	static_assert(!Mappable<Eigen::Matrix<float, 2, 3>, Eigen::Matrix<float, 2, 3>>);

	template <typename T, int Order>
	auto borrowed_eigen_mapping() -> bool
	{
		using almond::math::MatrixView;
		using almond::math::interop::EigenMapError;
		using almond::math::interop::map_eigen;
		using Matrix = Eigen::Matrix<T, 2, 3, Order>;
		constexpr auto row_stride = Order == Eigen::RowMajor ? 4 : 1;
		constexpr auto column_stride = Order == Eigen::RowMajor ? 1 : 4;
		constexpr auto final_offset = row_stride + (2 * column_stride);
		alignas(64) std::array<T, 16> data{};
		const auto view = MatrixView<T>::make(std::span{data}, 2, 3, row_stride, column_stride);
		const auto read_only = MatrixView<const T>::make(std::span<const T, 16>{data}, 2, 3, row_stride, column_stride);
		const auto offset_view =
			MatrixView<T>::make(std::span{data}.template subspan<1>(), 2, 3, row_stride, column_stride);
		const auto oversized_stride =
			MatrixView<T>::make(std::span{data}, 1, 1, std::numeric_limits<std::size_t>::max(), 1);
		if (!view || !read_only || !offset_view || !oversized_stride)
		{
			return false;
		}
		auto writable = map_eigen<Matrix>(*view);
		const auto unreadable = map_eigen<Matrix, Eigen::Aligned64>(*offset_view);
		const auto wrong_shape = map_eigen<Matrix>(*oversized_stride);
		const auto out_of_range = map_eigen<Eigen::Matrix<T, 1, 1>>(*oversized_stride);
		const auto readable = map_eigen<Matrix>(*read_only);
		static_assert(!CanWrite<typename decltype(readable)::value_type>);
		if (!writable || !readable || unreadable || wrong_shape || out_of_range)
		{
			return false;
		}
		(*writable)(1, 2) = T{3};
		const auto written = data.at(final_offset);
		data.at(final_offset) = T{2};
		return written == T{3} && (*writable)(1, 2) == T{2} && (*readable)(1, 2) == T{2} &&
		       unreadable.error() == EigenMapError::misaligned_buffer &&
		       wrong_shape.error() == EigenMapError::shape_mismatch &&
		       out_of_range.error() == EigenMapError::index_out_of_range;
	}

	using almond::math::interop::from_eigen;
	using almond::math::interop::to_eigen;
	using almond::math::linalg::apply;
	using almond::math::linalg::LinearMap;
	using almond::math::linalg::Vec;

	struct SourceTag;
	struct TargetTag;

	template <typename Target, typename Source>
	concept EigenImportable = requires(const Source& source) { from_eigen<Target>(source); };

	template <typename T>
	using Input = Vec<T, 3, SourceTag>;

	template <typename T>
	using Output = Vec<T, 2, TargetTag>;

	template <typename T>
	using Map = LinearMap<typename Input<T>::space_type, typename Output<T>::space_type, T>;

	template <typename T>
	auto vector_round_trip() -> bool
	{
		using Column = Eigen::Matrix<T, 3, 1>;
		using OtherScalar = std::conditional_t<std::same_as<T, float>, double, float>;
		static_assert(EigenImportable<Input<T>, Column>);
		static_assert(!EigenImportable<Output<T>, Column>);
		static_assert(!EigenImportable<Input<T>, Eigen::Matrix<OtherScalar, 3, 1>>);
		static_assert(!EigenImportable<Input<T>, Eigen::Matrix<T, 1, 3>>);
		static_assert(!EigenImportable<Input<T>, Eigen::Matrix<T, Eigen::Dynamic, 1>>);

		const Column expected{T{1}, T{2}, T{3}};
		auto source = expected;
		const auto vector = from_eigen<Input<T>>(source);
		static_assert(std::same_as<decltype(vector), const Input<T>>);
		source.setZero();
		auto exported = to_eigen(vector);
		static_assert(std::same_as<decltype(exported), Column>);
		if (exported != expected)
		{
			return false;
		}
		exported.setZero();
		return to_eigen(vector) == expected;
	}

	template <typename T, int Order>
	auto map_round_trip() -> bool
	{
		using Matrix = Eigen::Matrix<T, 2, 3, Order>;
		using Row = Eigen::Matrix<T, 1, 3>;
		using OtherScalar = std::conditional_t<std::same_as<T, float>, double, float>;
		static_assert(EigenImportable<Map<T>, Matrix>);
		static_assert(!EigenImportable<Map<T>, Eigen::Matrix<T, 3, 2>>);
		static_assert(!EigenImportable<Map<T>, Eigen::Matrix<OtherScalar, 2, 3>>);
		static_assert(!EigenImportable<Map<T>, Eigen::Matrix<T, Eigen::Dynamic, 3>>);
		static_assert(!EigenImportable<Map<T>, decltype(Matrix::Zero())>);

		constexpr std::array first_row{T{1}, T{2}, T{3}};
		constexpr std::array second_row{T{4}, T{5}, T{6}};
		Matrix source;
		source.row(0) = Eigen::Map<const Row>{first_row.data()};
		source.row(1) = Eigen::Map<const Row>{second_row.data()};
		const auto expected = source;
		const auto map = from_eigen<Map<T>>(source);
		static_assert(std::same_as<decltype(map), const Map<T>>);
		source.setZero();

		for (Eigen::Index column = 0; column < expected.cols(); ++column)
		{
			using Column = Eigen::Matrix<T, 3, 1>;
			const Column basis = Column::Unit(column);
			const auto image = apply(map, from_eigen<Input<T>>(basis));
			if (to_eigen(image) != expected.col(column))
			{
				return false;
			}
		}

		auto exported = to_eigen(map);
		static_assert(std::same_as<decltype(exported), Eigen::Matrix<T, 2, 3>>);
		if (exported != expected)
		{
			return false;
		}
		exported.setZero();
		return to_eigen(map) == expected;
	}
} // namespace

auto almond::math::tests::eigen_smoke() -> bool
{
	const auto passed =
		vector_round_trip<float>() && vector_round_trip<double>() && map_round_trip<float, Eigen::RowMajor>() &&
		map_round_trip<float, Eigen::ColMajor>() && map_round_trip<double, Eigen::RowMajor>() &&
		map_round_trip<double, Eigen::ColMajor>() && borrowed_eigen_mapping<float, Eigen::RowMajor>() &&
		borrowed_eigen_mapping<float, Eigen::ColMajor>() && borrowed_eigen_mapping<double, Eigen::RowMajor>() &&
		borrowed_eigen_mapping<double, Eigen::ColMajor>();
	return passed;
}
