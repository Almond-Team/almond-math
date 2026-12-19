#include "../../src/batch_dense.hpp"
#include "kernels.hpp"
namespace batch_lab
{
	template <class T>
	void ordinary(Job job, const Work<T>& w)
	{
		if (job == Job::xyz)
		{
			namespace detail = almond::math::batch::detail;
			detail::ReadBuffer<T> in{};
			detail::WriteBuffer<T> out{};
			detail::AffineCoefficients<T> map{};
			in.size = w.count;
			for (std::size_t k = 0; k < 3; ++k)
			{
				in.channels[k] = w.input[k];
				out.channels[k] = w.output[k];
				for (std::size_t j = 0; j < 3; ++j)
					map.linear[j * 3 + k] = w.rows[k][j];
				map.translation[k] = w.rows[k][3];
			}
			detail::dense(in, out, map);
			return;
		}
		dispatch<Scalar<T>, Scalar<double>>(job, w);
	}
	auto cpp() -> Path
	{
		return {"cpp", 1, ordinary<float>, ordinary<double>, false};
	}
} // namespace batch_lab
