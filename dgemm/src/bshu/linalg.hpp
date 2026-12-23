#pragma once
#include "base.hpp"
#include <cblas.h>
#include <span>
#define lapack_complex_float  std::complex<float>
#define lapack_complex_double std::complex<double>
#include <lapacke.h>

inline constexpr int blas_size(size_t n)
{
	require(n <= size_t(INT32_MAX), "dense matrix exceeds LP64 BLAS capacity");
	return int(n);
}

template <class T>
Matrix<T> multiply(const Matrix<T>& a, const Matrix<T>& b, char ta = 'N', char tb = 'N')
{
	size_t m = ta == 'N' ? a.rows : a.cols;
	size_t k = ta == 'N' ? a.cols : a.rows;
	size_t n = tb == 'N' ? b.cols : b.rows;
	require(k == (tb == 'N' ? b.rows : b.cols), "matrix product shape mismatch");
	Matrix<T> c(m, n);
	if (!m || !n || !k)
		return c;
	auto op = [](char t) { return t == 'N' ? CblasNoTrans : t == 'T' ? CblasTrans : CblasConjTrans; };
	if constexpr (std::is_same_v<T, double>)
		cblas_dgemm(CblasColMajor,
					op(ta),
					op(tb),
					blas_size(m),
					blas_size(n),
					blas_size(k),
					1.,
					a.data.data(),
					blas_size(a.rows),
					b.data.data(),
					blas_size(b.rows),
					0.,
					c.data.data(),
					blas_size(m));
	else
	{
		T one  = 1.;
		T zero = 0.;
		cblas_zgemm(CblasColMajor,
					op(ta),
					op(tb),
					blas_size(m),
					blas_size(n),
					blas_size(k),
					&one,
					a.data.data(),
					blas_size(a.rows),
					b.data.data(),
					blas_size(b.rows),
					&zero,
					c.data.data(),
					blas_size(m));
	}
	return c;
}

template <class T>
struct SVD
{
	Matrix<T> u;
	Matrix<T> vt;
	std::vector<double> s;
};

template <class T>
SVD<T> svd(Matrix<T> a)
{
	size_t r = std::min(a.rows, a.cols);
	SVD<T> f{ Matrix<T>(a.rows, r), Matrix<T>(r, a.cols), std::vector<double>(r) };
	if (!r)
		return f;
	int info;
	if constexpr (std::is_same_v<T, double>)
		info = LAPACKE_dgesdd(LAPACK_COL_MAJOR,
							  'S',
							  blas_size(a.rows),
							  blas_size(a.cols),
							  a.data.data(),
							  blas_size(a.rows),
							  f.s.data(),
							  f.u.data.data(),
							  blas_size(a.rows),
							  f.vt.data.data(),
							  blas_size(r));
	else
		info = LAPACKE_zgesdd(LAPACK_COL_MAJOR,
							  'S',
							  blas_size(a.rows),
							  blas_size(a.cols),
							  a.data.data(),
							  blas_size(a.rows),
							  f.s.data(),
							  f.u.data.data(),
							  blas_size(a.rows),
							  f.vt.data.data(),
							  blas_size(r));
	require(info == 0, "LAPACK SVD failed: " + std::to_string(info));
	return f;
}

template <class T>
void eigen(Matrix<T>& a, std::span<double> w)
{
	require(a.rows == a.cols && a.rows > 0, "eigen requires a nonempty square matrix");
	require(w.size() == a.rows, "eigenvalue buffer size mismatch");
	int info;
	if constexpr (std::is_same_v<T, double>)
		info =
			LAPACKE_dsyevd(LAPACK_COL_MAJOR, 'V', 'U', blas_size(a.rows), a.data.data(), blas_size(a.rows), w.data());
	else
		info =
			LAPACKE_zheevd(LAPACK_COL_MAJOR, 'V', 'U', blas_size(a.rows), a.data.data(), blas_size(a.rows), w.data());
	if (info)
		throw std::runtime_error("LAPACK eigensolver failed: " + std::to_string(info));
}

template <class T>
std::vector<double> eigen(Matrix<T>& a)
{
	std::vector<double> w(a.rows);
	eigen(a, w);
	return w;
}
