#pragma once
#include "almond/math/geometry/roles.hpp"
#include "almond/math/linalg/inverse.hpp"
#include "almond/math/linalg/matrix_ops.hpp"
namespace almond::math::lie
{
	namespace group_detail
	{
		template <typename T>
		inline constexpr T tolerance = 128 * std::numeric_limits<T>::epsilon();
		template <typename A, typename B, typename T>
		[[nodiscard]] auto proper(const linalg::LinearMap<A, B, T>& m) noexcept -> bool
		{
			const auto gram = linalg::compose(linalg::transpose(m), m);
			return linalg::frobenius_norm(gram - linalg::identity<A, T>()) <= tolerance<T> &&
			       linalg::determinant(m) > 0;
		}
		template <std::size_t N, bool Affine>
		struct Dimensions
		{
			static constexpr auto n = N;
			static constexpr bool affine = Affine;
			static constexpr auto size = N + (Affine ? 1 : 0);
			static constexpr bool spin = false;
		};
	} // namespace group_detail
	template <std::size_t N>
	requires(N >= 2 && N <= 4)
	struct Rotation : group_detail::Dimensions<N, false>
	{
		static auto valid(const auto& m) noexcept
		{
			return group_detail::proper(m);
		}
	};
	/// Frame-typed map. Only identity and local operations require identical endpoints.
	template <typename Family, detail::SupportedCoefficient T = float, typename From = void, typename To = From>
	class Group
	{
	public:
		static constexpr auto n = Family::n;
		using Source = VectorSpace<Family::size, From>;
		using Target = VectorSpace<Family::size, To>;
		using Matrix = linalg::LinearMap<Source, Target, T>;
		[[nodiscard]] static auto identity() noexcept -> Group
		requires std::same_as<From, To>
		{
			return Group{linalg::identity<Source, T>()};
		}
		[[nodiscard]] static auto from_matrix(const Matrix& m) noexcept -> std::expected<Group, NumericError>
		{
			if (!detail::finite(m))
				return std::unexpected(NumericError::non_finite);
			if constexpr (Family::affine)
			{
				for (std::size_t j = 0; j <= n; ++j)
					if (m(n, j) != (j == n ? 1 : 0))
						return std::unexpected(NumericError::invalid_argument);
			}
			if (!Family::valid(linear_block(m)))
				return std::unexpected(NumericError::invalid_argument);
			return Group{m};
		}
		[[nodiscard]] auto matrix() const noexcept -> const Matrix&
		{
			return m_;
		}
		[[nodiscard]] auto linear() const noexcept
		{
			return linear_block(m_);
		}
		[[nodiscard]] auto translation() const noexcept -> linalg::Vec<T, n, To>
		requires Family::affine
		{
			linalg::Vec<T, n, To> t;
			for (std::size_t i = 0; i < n; ++i)
				t.at({i}) = m_(i, n);
			return t;
		}
		[[nodiscard]] auto apply(const linalg::Vec<T, n, From>& x) const noexcept
		{
			return linalg::apply(linear(), x);
		}
		template <geometry::SpatialRole Role>
		requires(Role != geometry::SpatialRole::normal)
		[[nodiscard]] auto apply(const geometry::SpatialValue<T, From, Role, n>& x) const noexcept
		{
			auto result = apply(x.coordinates());
			if constexpr (Family::affine && Role == geometry::SpatialRole::point)
				result += translation();
			return geometry::SpatialValue<T, To, Role, n>{result};
		}

	private:
		static auto linear_block(const Matrix& m) noexcept
		{
			if constexpr (!Family::affine)
				return m;
			else
			{
				linalg::LinearMap<VectorSpace<n, From>, VectorSpace<n, To>, T> result;
				for (std::size_t i = 0; i < n; ++i)
					for (std::size_t j = 0; j < n; ++j)
						result(i, j) = m(i, j);
				return result;
			}
		}
		explicit Group(Matrix m) noexcept : m_(m) {}
		Matrix m_;
	};
	template <typename Family, typename T, typename A, typename B, typename C>
	[[nodiscard]] auto compose(const Group<Family, T, B, C>& g, const Group<Family, T, A, B>& h) noexcept
	{
		return Group<Family, T, A, C>::from_matrix(linalg::compose(g.matrix(), h.matrix()));
	}
	template <typename Family, typename T, typename A, typename B>
	[[nodiscard]] auto inverse(const Group<Family, T, A, B>& g) noexcept
		-> std::expected<Group<Family, T, B, A>, NumericError>
	{
		auto inv = linalg::try_inverse(g.matrix());
		if (!inv)
			return std::unexpected(inv.error());
		return Group<Family, T, B, A>::from_matrix(*inv);
	}
	template <std::size_t N, typename T = float, typename From = void, typename To = From>
	using SO = Group<Rotation<N>, T, From, To>;
	/// Explicit polar iteration on the positive determinant component.
	template <std::size_t N, typename A, typename B, typename T>
	requires(N >= 2 && N <= 4)
	[[nodiscard]] auto project_rotation(linalg::LinearMap<VectorSpace<N, A>, VectorSpace<N, B>, T> m) noexcept
		-> std::expected<SO<N, T, A, B>, NumericError>
	{
		if (!detail::finite(m))
			return std::unexpected(NumericError::non_finite);
		if (!(linalg::determinant(m) > 0))
			return std::unexpected(NumericError::invalid_argument);
		for (unsigned i = 0; i < 32; ++i)
		{
			auto inv = linalg::try_inverse(m);
			if (!inv)
				return std::unexpected(inv.error());
			m = (m + linalg::transpose(*inv)) * T{0.5};
			if (group_detail::proper(m))
				return SO<N, T, A, B>::from_matrix(m);
		}
		return std::unexpected(NumericError::no_convergence);
	}
} // namespace almond::math::lie
