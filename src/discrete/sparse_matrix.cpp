#include <map>
#include <numeric>
#include <stdexcept>

#include "almond/math/linalg/sparse/matrix.hpp"
namespace almond::math::linalg::sparse
{
	namespace
	{
		constexpr auto limit = std::numeric_limits<Index>::max();
		bool finite(Input x)
		{
			return std::ranges::all_of(x,
			                           [](double a)
			                           {
										   return std::isfinite(a);
									   });
		}
		bool overlap(auto a, auto b)
		{
			if (a.empty() || b.empty())
				return false;
			std::less<const void*> before;
			return before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
		}
	} // namespace
	double norm(Input v)
	{
		double n = 0;
		for (double a : v)
			n = std::hypot(n, a);
		return n;
	}
	double dot(Input a, Input b)
	{
		if (a.size() != b.size())
			throw std::invalid_argument("Dot product size mismatch");
		return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
	}
	Result<void> View::check() const
	{
		auto outer = storage == Storage::csr ? rows : cols, inner = storage == Storage::csr ? cols : rows;
		if (outer == limit || inner == limit)
			return std::unexpected(Error::overflow);
		if (offsets.size() != outer + 1 || indices.size() != values.size())
			return std::unexpected(Error::size);
		if (offsets.front() != 0 || offsets.back() != values.size() || !std::ranges::is_sorted(offsets))
			return std::unexpected(Error::offset);
		for (auto i : indices)
			if (i >= inner)
				return std::unexpected(Error::index);
		if (!finite(values))
			return std::unexpected(Error::non_finite);
		return {};
	}
	Result<void> View::apply(Input x, std::span<double> out, Index width, bool transpose) const
	{
		auto valid = check();
		if (!valid)
			return valid;
		if (!width || rows > limit / width || cols > limit / width)
			return std::unexpected(Error::overflow);
		if (x.size() != (transpose ? rows : cols) * width || out.size() != (transpose ? cols : rows) * width)
			return std::unexpected(Error::size);
		if (overlap(out, x) || overlap(out, values) || overlap(out, indices) || overlap(out, offsets))
			return std::unexpected(Error::overlap);
		if (!finite(x))
			return std::unexpected(Error::non_finite);
		Vector tmp(out.size());
		each(
			[&](Index i, Index j, double a)
			{
				if (transpose)
					std::swap(i, j);
				for (Index k = 0; k < width; ++k)
					tmp[i * width + k] += a * x[j * width + k];
			});
		if (!finite(tmp))
			return std::unexpected(Error::non_finite);
		std::ranges::copy(tmp, out.begin());
		return {};
	}
	Result<Matrix> Matrix::assemble(Index rows, Index cols, std::span<const Entry> entries, Storage order, Zeros zeros)
	{
		Matrix a;
		bool csc = order == Storage::csc;
		if (std::max(rows, cols) >= a.offsets_.max_size())
			return std::unexpected(Error::overflow);
		Triplets sorted(entries.begin(), entries.end());
		for (auto& t : sorted)
		{
			if (t.row >= rows || t.col >= cols)
				return std::unexpected(Error::index);
			if (!std::isfinite(t.value))
				return std::unexpected(Error::non_finite);
			if (csc)
				std::swap(t.row, t.col);
		}
		std::stable_sort(sorted.begin(), sorted.end(),
		                 [](auto& x, auto& y)
		                 {
							 return std::pair{x.row, x.col} < std::pair{y.row, y.col};
						 });
		a.rows_ = rows;
		a.cols_ = cols;
		a.storage_ = order;
		a.offsets_.resize((csc ? cols : rows) + 1);
		for (Index k = 0; k < sorted.size();)
		{
			auto [i, j, v] = sorted[k++];
			while (k < sorted.size() && sorted[k].row == i && sorted[k].col == j)
				v += sorted[k++].value;
			if (!std::isfinite(v))
				return std::unexpected(Error::non_finite);
			if (v == 0 && zeros == Zeros::drop)
				continue;
			++a.offsets_[i + 1];
			a.indices_.push_back(j);
			a.values_.push_back(v);
		}
		std::partial_sum(a.offsets_.begin(), a.offsets_.end(), a.offsets_.begin());
		return a;
	}
	Result<Matrix> Matrix::copy(View v)
	{
		auto check = v.check();
		if (!check)
			return std::unexpected(check.error());
		Triplets entries;
		v.each(
			[&](Index i, Index j, double a)
			{
				entries.push_back({i, j, a});
			});
		return assemble(v.rows, v.cols, entries, v.storage, Zeros::keep);
	}
	Result<Matrix> Matrix::diagonal(Input d)
	{
		Triplets t;
		for (Index i = 0; i < d.size(); ++i)
			t.push_back({i, i, d[i]});
		return assemble(d.size(), d.size(), t, Storage::csr, Zeros::keep);
	}
	double Matrix::at(Index i, Index j) const
	{
		if (i >= rows_ || j >= cols_)
			throw std::out_of_range("Sparse matrix index");
		if (storage_ == Storage::csc)
			std::swap(i, j);
		auto b = indices_.begin() + static_cast<std::ptrdiff_t>(offsets_[i]),
			 e = indices_.begin() + static_cast<std::ptrdiff_t>(offsets_[i + 1]);
		auto p = std::lower_bound(b, e, j);
		return p != e && *p == j ? values_[static_cast<Index>(p - indices_.begin())] : 0.;
	}
	bool Matrix::same_pattern(const Matrix& b) const
	{
		return rows_ == b.rows_ && cols_ == b.cols_ && storage_ == b.storage_ && offsets_ == b.offsets_ &&
		       indices_ == b.indices_;
	}
	Matrix Matrix::transposed() const
	{
		Matrix b = *this;
		std::swap(b.rows_, b.cols_);
		b.storage_ = storage_ == Storage::csr ? Storage::csc : Storage::csr;
		return b;
	}
	Result<Vector> Matrix::apply(Input x, Index width, bool transpose) const
	{
		if (!width || std::max(rows_, cols_) > Vector{}.max_size() / width)
			return std::unexpected(Error::overflow);
		if (x.size() != (transpose ? rows_ : cols_) * width)
			return std::unexpected(Error::size);
		Vector result((transpose ? cols_ : rows_) * width);
		if (!finite(x))
			return std::unexpected(Error::non_finite);
		each(
			[&](Index i, Index j, double a)
			{
				if (transpose)
					std::swap(i, j);
				for (Index k = 0; k < width; ++k)
					result[i * width + k] += a * x[j * width + k];
			});
		if (!finite(result))
			return std::unexpected(Error::non_finite);
		return result;
	}
	Result<Matrix> multiply(const Matrix& a, const Matrix& b)
	{
		if (a.cols() != b.rows())
			return std::unexpected(Error::size);
		std::vector<std::vector<std::pair<Index, double>>> rows(b.rows());
		b.each(
			[&](Index i, Index j, double v)
			{
				rows[i].emplace_back(j, v);
			});
		Triplets t;
		a.each(
			[&](Index i, Index k, double v)
			{
				for (auto [j, w] : rows[k])
					t.push_back({i, j, v * w});
			});
		return Matrix::assemble(a.rows(), b.cols(), t);
	}
	Result<Matrix> combine(const Matrix& a, double alpha, const Matrix& b, double beta)
	{
		if (a.rows() != b.rows() || a.cols() != b.cols())
			return std::unexpected(Error::size);
		Triplets t;
		a.each(
			[&](Index i, Index j, double v)
			{
				t.push_back({i, j, alpha * v});
			});
		b.each(
			[&](Index i, Index j, double v)
			{
				t.push_back({i, j, beta * v});
			});
		return Matrix::assemble(a.rows(), a.cols(), t);
	}
	Result<void> quaternion_block(Triplets& t, Index i, Index j, Quat<double> l, Quat<double> r)
	{
		if (i > limit / 4 || j > limit / 4)
			return std::unexpected(Error::overflow);
		std::array<Entry, 16> block;
		for (Index k = 0; k < 4; ++k)
		{
			Vec4<double> e;
			e[k] = 1;
			auto q = l * Quat<double>{e} * r;
			for (Index a = 0; a < 4; ++a)
			{
				double v = q.coefficients()[a];
				if (!std::isfinite(v))
					return std::unexpected(Error::non_finite);
				block[k * 4 + a] = {4 * i + a, 4 * j + k, v};
			}
		}
		t.insert(t.end(), block.begin(), block.end());
		return {};
	}
} // namespace almond::math::linalg::sparse
