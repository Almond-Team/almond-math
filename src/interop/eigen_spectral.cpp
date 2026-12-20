#include <Eigen/SVD>
#include <algorithm>
#include <utility>

#include "almond/math/interop/eigen_spectral.hpp"

namespace almond::math::interop
{
	namespace
	{
		template <typename T>
		auto compute(std::size_t rows, std::size_t columns, std::span<const T> input, std::span<T> u,
		             std::span<T> sigma, std::span<T> v) -> std::expected<void, NumericError>
		{
			using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
			const auto n = std::min(rows, columns);
			if (n == 0 || rows > input.size() / columns || rows * columns != input.size() ||
			    !std::in_range<Eigen::Index>(input.size()) || u.size() != rows * n || v.size() != columns * n ||
			    sigma.size() != n)
				return std::unexpected(NumericError::invalid_argument);
			const Eigen::Map<const Matrix> a(input.data(), static_cast<Eigen::Index>(rows),
			                                 static_cast<Eigen::Index>(columns));
			const Eigen::JacobiSVD<Matrix, Eigen::ComputeThinU | Eigen::ComputeThinV> solver(a);
			if (solver.info() != Eigen::Success)
				return std::unexpected(NumericError::no_convergence);
			std::copy_n(solver.singularValues().data(), sigma.size(), sigma.begin());
			std::copy_n(solver.matrixU().data(), u.size(), u.begin());
			std::copy_n(solver.matrixV().data(), v.size(), v.begin());
			return {};
		}
	} // namespace
	template <almond::math::detail::SupportedCoefficient T>
	auto eigen_spectral() noexcept -> linalg::SpectralProvider<T>
	{
		return {compute<T>};
	}
	template auto eigen_spectral<float>() noexcept -> linalg::SpectralProvider<float>;
	template auto eigen_spectral<double>() noexcept -> linalg::SpectralProvider<double>;
} // namespace almond::math::interop
