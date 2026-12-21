#include "almond/math/numbers/extension.hpp"
#include "almond/math/spectral/sh/rotation.hpp"
#include "almond/math/storage/operation_buffers.hpp"

namespace almond::math::sh
{
	namespace
	{
		using C = numbers::Complex<double>;
		using Band = std::pmr::vector<C>;
		struct Term
		{
			std::size_t index;
			C value;
		};
		/// A real cosine or sine coefficient has support on the two complex orders +/-m.
		auto column(std::size_t l, std::size_t i) -> std::array<Term, 2>
		{
			if (i == l)
				return {Term{l, C{1.}}, Term{l, C{}}};
			const auto m = i > l ? i - l : l - i;
			constexpr double s = std::numbers::sqrt2 / 2;
			const auto phase = m % 2 ? -s : s;
			if (i > l)
				return {Term{l + m, C{s}}, Term{l - m, C{phase}}};
			return {Term{l + m, C{0, -s}}, Term{l - m, C{0, phase}}};
		}
		auto complex_first(const std::array<double, 9>& first) -> std::array<C, 9>
		{
			std::array<C, 9> d{};
			for (unsigned i = 0; i < 3; ++i)
				for (unsigned j = 0; j < 3; ++j)
				{
					for (auto [a, x] : column(1, i))
						for (auto [b, y] : column(1, j))
							d[3 * a + b] = d[3 * a + b] + x * numbers::conjugate(y) * first[3 * i + j];
				}
			return d;
		}
		// Coupling (l-1) x 1 to maximal angular momentum l. Indices start at order -l.
		auto coupling(std::size_t l, std::size_t i) -> std::array<double, 3>
		{
			const double a = double(i), b = double(2 * l - i), den = double(2 * l) * double(2 * l - 1);
			return {std::sqrt(b * (b - 1) / den), std::sqrt(2 * a * b / den), std::sqrt(a * (a - 1) / den)};
		}
	} // namespace
	auto Rotation::prepare(std::size_t degree, const std::array<double, 9>& first, std::pmr::memory_resource& memory)
		-> std::expected<Rotation, NumericError>
	{
		const auto n = sh::size(degree);
		if (!n || *n > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double) / (2 * degree + 1))
			return std::unexpected(NumericError::out_of_range);
		Rotation plan{degree, memory};
		const auto count = (degree + 1) * (2 * degree + 1) * (2 * degree + 3) / 3;
		plan.blocks_.reserve(count);
		plan.blocks_.push_back(1);
		if (!degree)
			return plan;
		plan.blocks_.insert(plan.blocks_.end(), first.begin(), first.end());
		if (degree == 1)
			return plan;
		const auto d1 = complex_first(first);
		Band previous{&memory}, current{&memory};
		const auto max_band = (2 * degree + 1) * (2 * degree + 1);
		previous.reserve(max_band);
		current.reserve(max_band);
		previous.assign(d1.begin(), d1.end());
		for (std::size_t l = 2; l <= degree; ++l)
		{
			const auto width = 2 * l + 1;
			current.resize(width * width);
			for (std::size_t i = 0; i < width; ++i)
			{
				const auto a = coupling(l, i);
				for (std::size_t j = 0; j < width; ++j)
				{
					const auto b = coupling(l, j);
					C sum{};
					for (std::size_t r = 0; r < 3; ++r)
						if (a[r] > 0)
							for (std::size_t s = 0; s < 3; ++s)
								if (b[s] > 0)
									sum =
										sum + previous[(i - r) * (width - 2) + (j - s)] * d1[3 * r + s] * (a[r] * b[s]);
					current[i * width + j] = sum;
				}
			}
			// Change basis back without constructing two dense change-of-basis matrices.
			for (std::size_t i = 0; i < width; ++i)
				for (std::size_t j = 0; j < width; ++j)
				{
					C sum{};
					for (auto [a, x] : column(l, i))
						for (auto [b, y] : column(l, j))
							sum = sum + numbers::conjugate(x) * current[a * width + b] * y;
					plan.blocks_.push_back(sum.real);
				}
			previous.swap(current);
		}
		return plan;
	}
	auto Rotation::apply(MatrixView<const double> input, MatrixView<double> output) const noexcept
		-> std::expected<void, NumericError>
	{
		if (input.rows() != *sh::size(degree_) || !input.columns() || blocks_.empty() ||
		    !storage::validate_buffers(input, output, storage::Placement::separate))
			return std::unexpected(NumericError::invalid_argument);
		for (std::size_t i = 0; i < input.rows(); ++i)
			for (std::size_t c = 0; c < input.columns(); ++c)
			{
				if (!std::isfinite(input(i, c)))
					return std::unexpected(NumericError::non_finite);
				if (std::abs(input(i, c)) > std::numeric_limits<double>::max() / double(2 * degree_ + 2))
					return std::unexpected(NumericError::out_of_range);
			}
		std::size_t block = 0;
		for (std::size_t l = 0; l <= degree_; ++l)
		{
			const auto width = 2 * l + 1;
			for (std::size_t i = 0; i < width; ++i)
				for (std::size_t c = 0; c < input.columns(); ++c)
				{
					double y = 0;
					for (std::size_t j = 0; j < width; ++j)
						y += blocks_[block + i * width + j] * input(l * l + j, c);
					output(l * l + i, c) = y;
				}
			block += width * width;
		}
		return {};
	}
} // namespace almond::math::sh
