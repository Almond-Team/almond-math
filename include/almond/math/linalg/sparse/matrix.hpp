#pragma once
#include <expected>
#include <span>
#include <vector>

#include "almond/math/linalg/quaternion.hpp"
namespace almond::math::linalg::sparse
{
	using Index = std::size_t;
	using Vector = std::vector<double>;
	using Input = std::span<const double>;
	enum class Storage
	{
		csr,
		csc
	};
	enum class Zeros
	{
		drop,
		keep
	};
	enum class Error
	{
		size,
		index,
		offset,
		overflow,
		overlap,
		non_finite,
		invalid,
		not_spd,
		not_symmetric,
		rank,
		conflict,
		unavailable,
		stale,
		iteration_limit
	};
	template <class T>
	using Result = std::expected<T, Error>;
	struct Entry
	{
		Index row, col;
		double value;
	};
	using Triplets = std::vector<Entry>;
	struct View
	{
		Index rows{}, cols{};
		Storage storage{};
		std::span<const Index> offsets, indices;
		Input values;
		Result<void> check() const;
		/// Row-major blocks, one row per unknown and one column per right hand side.
		Result<void> apply(Input x, std::span<double> out, Index width = 1, bool transpose = false) const;
		template <class F>
		void each(const F& f) const
		{
			for (Index i = 0; i + 1 < offsets.size(); ++i)
				for (Index j = offsets[i]; j < offsets[i + 1]; ++j)
				{
					if (storage == Storage::csr)
						f(i, indices[j], values[j]);
					else
						f(indices[j], i, values[j]);
				}
		}
	};
	class Matrix
	{
		Index rows_{}, cols_{};
		Storage storage_{};
		std::vector<Index> offsets_{0}, indices_;
		Vector values_;

	public:
		static Result<Matrix> assemble(Index rows, Index cols, std::span<const Entry> entries,
		                               Storage order = Storage::csr, Zeros zeros = Zeros::drop);
		static Result<Matrix> copy(View v);
		static Result<Matrix> diagonal(Input d);
		Index rows() const
		{
			return rows_;
		}
		Index cols() const
		{
			return cols_;
		}
		Index nnz() const
		{
			return values_.size();
		}
		Index bytes() const
		{
			return (offsets_.capacity() + indices_.capacity()) * sizeof(Index) + values_.capacity() * sizeof(double);
		}
		auto view() const& -> View
		{
			return {rows_, cols_, storage_, offsets_, indices_, values_};
		}
		View view() const&& = delete;
		double at(Index row, Index col) const;
		template <class F>
		void each(const F& f) const
		{
			view().each(f);
		}
		Result<Vector> apply(Input x, Index width = 1, bool transpose = false) const;
		bool same_pattern(const Matrix& b) const;
		bool operator==(const Matrix&) const = default;
		Matrix transposed() const;
	};
	Result<Matrix> multiply(const Matrix& a, const Matrix& b);
	Result<Matrix> combine(const Matrix& a, double alpha, const Matrix& b, double beta);
	Result<void> quaternion_block(Triplets& entries, Index row, Index col, Quat<double> left,
	                              Quat<double> right = {1, 0, 0, 0});
	double norm(Input v);
	double dot(Input a, Input b);
} // namespace almond::math::linalg::sparse
