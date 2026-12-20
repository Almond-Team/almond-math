#pragma once

#include "almond/math/calculus/difference.hpp"
#include "almond/math/calculus/higher.hpp"
#include "almond/math/linalg/matrix_ops.hpp"

namespace almond::math::calculus
{
	enum class Method
	{
		forward_ad,
		central_difference
	};
	enum class Orientation
	{
		positive,
		negative
	};

	template <typename Space, detail::SupportedCoefficient T, Method M = Method::forward_ad>
	requires detail::is_vector_space<Space>
	class Nabla
	{
		static constexpr std::size_t n = space_traits<Space>::dimension;
		template <typename B>
		using Vector = Element<Space, B>;
		template <typename B>
		static auto axis(std::size_t k) -> Vector<B>
		{
			Vector<B> v;
			v[k] = coefficient_traits<B>::one();
			return v;
		}

	public:
		using Matrix = std::array<std::array<T, n>, n>;
		explicit Nabla(T spacing = T{1} / T{128}, Orientation orientation = Orientation::positive)
			: h_(spacing), orientation_(orientation)
		{
			if (!(h_ > 0) || !std::isfinite(h_))
				throw std::invalid_argument("Invalid spacing");
			for (std::size_t i = 0; i < n; ++i)
				metric_[i][i] = inverse_[i][i] = directions_[i][i] = T{1};
		}
		template <typename F, typename B>
		auto column(F&& f, const Vector<B>& p, std::size_t i) const
		{
			if (i >= n)
				throw std::out_of_range("Nabla axis");
			auto e = axis<B>(i);
			if constexpr (M == Method::forward_ad)
				return jvp(f, at(p), along(e)).derivative;
			else
				return directional_difference(f, p, e, h_).value();
		}
		template <typename F, typename B>
		auto df(F&& f, const Vector<B>& p) const -> Element<linalg::DualSpace<Space>, B>
		{
			Element<linalg::DualSpace<Space>, B> result;
			for (std::size_t i = 0; i < n; ++i)
				result[i] = column(f, p, i);
			return result;
		}
		template <typename F, typename B>
		auto gradient(F&& f, const Vector<B>& p) const -> Vector<B>
		{
			auto form = df(f, p);
			Vector<B> result;
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t j = 0; j < n; ++j)
					result[i] = result[i] + form[j] * inverse_[i][j];
			return result;
		}
		template <typename F>
		auto gradient(F f) const
		{
			return [op = *this, f](const auto& p)
			{
				return op.gradient(f, p);
			};
		}
		template <typename F>
		auto laplacian(F&& f, const Vector<T>& p) const
		{
			using Y = std::invoke_result_t<F, const Vector<T>&>;
			Y result{};
			for (const auto& direction : directions_)
			{
				if constexpr (M == Method::forward_ad)
					result = result + bilinear(f, at(p), along(direction), along(direction));
				else
					result = result + directional_difference(f, p, direction, h_, Stencil::second).value();
			}
			return result;
		}

		/// G = L L^T. Columns of L^{-T} provide orthonormal directions for contractions.
		static auto with_metric(const Matrix& g, T spacing = T{1} / T{128},
		                        Orientation orientation = Orientation::positive) -> std::expected<Nabla, NumericError>
		{
			if (!(spacing > 0) || !std::isfinite(spacing))
				return std::unexpected(NumericError::invalid_argument);
			Nabla op{spacing, orientation};
			op.metric_ = g;
			Matrix l{};
			for (std::size_t i = 0; i < n; ++i)
			{
				for (std::size_t j = 0; j <= i; ++j)
				{
					T a = g[i][j];
					if (!std::isfinite(a) || a != g[j][i])
						return std::unexpected(NumericError::invalid_argument);
					for (std::size_t k = 0; k < j; ++k)
						a -= l[i][k] * l[j][k];
					if (i == j)
					{
						if (!(a > 0))
							return std::unexpected(NumericError::degenerate);
						l[i][j] = std::sqrt(a);
						op.volume_ *= l[i][j];
					}
					else
						l[i][j] = a / l[j][j];
				}
			}
			if (!std::isfinite(op.volume_) || op.volume_ == 0)
				return std::unexpected(NumericError::ill_conditioned);
			op.inverse_ = {};
			for (std::size_t k = 0; k < n; ++k)
			{
				auto& d = op.directions_[k];
				for (std::size_t r = n; r > 0; --r)
				{
					auto i = r - 1;
					for (std::size_t j = i + 1; j < n; ++j)
						d[i] -= l[j][i] * d[j];
					d[i] /= l[i][i];
				}
				for (std::size_t i = 0; i < n; ++i)
					for (std::size_t j = 0; j < n; ++j)
					{
						op.inverse_[i][j] += d[i] * d[j];
						if (!std::isfinite(op.inverse_[i][j]))
							return std::unexpected(NumericError::ill_conditioned);
					}
			}
			return op;
		}
		template <typename F, typename B>
		requires std::same_as<std::invoke_result_t<F, const Vector<B>&>, Vector<B>>
		auto divergence(F&& f, const Vector<B>& p) const -> B
		{
			B result{};
			for (std::size_t i = 0; i < n; ++i)
				result = result + column(f, p, i)[i];
			return result;
		}
		template <typename F>
		auto divergence(F f) const
		{
			return [op = *this, f](const auto& p)
			{
				return op.divergence(f, p);
			};
		}

		template <typename F, typename B>
		requires std::same_as<std::invoke_result_t<F, const Vector<B>&>, Vector<B>>
		auto exterior(F&& f, const Vector<B>& p) const
		{
			std::array<std::array<B, n>, n> result{};
			for (std::size_t i = 0; i < n; ++i)
			{
				auto d = column(f, p, i);
				for (std::size_t j = 0; j < n; ++j)
					for (std::size_t k = 0; k < n; ++k)
					{
						auto term = d[k] * metric_[j][k];
						result[i][j] = result[i][j] + term;
						result[j][i] = result[j][i] - term;
					}
			}
			return result;
		}
		template <typename F, typename B>
		requires(n == 2 || n == 3)
		auto curl(F&& f, const Vector<B>& p) const
		{
			auto w = exterior(f, p);
			auto scale = (orientation_ == Orientation::positive ? T{1} : T{-1}) / volume_;
			if constexpr (n == 2)
				return w[0][1] * scale;
			else
			{
				Vector<B> result;
				result[0] = w[1][2] * scale;
				result[1] = -w[0][2] * scale;
				result[2] = w[0][1] * scale;
				return result;
			}
		}
		template <typename F>
		requires(n == 2 || n == 3)
		auto curl(F f) const
		{
			return [op = *this, f](const auto& p)
			{
				return op.curl(f, p);
			};
		}

	private:
		T h_, volume_ = 1;
		Orientation orientation_;
		Matrix metric_{}, inverse_{};
		std::array<Vector<T>, n> directions_{};
	};
	template <typename Operator>
	auto nabla_squared(Operator op)
	{
		return [op](auto f)
		{
			return [op, f](const auto& point)
			{
				return op.laplacian(f, point);
			};
		};
	}
} // namespace almond::math::calculus
