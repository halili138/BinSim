#include "vector_io.hpp"
#include "bshu/space.hpp"

#include <array>
#include <cerrno>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace bshu
{
	namespace
	{
		// No collective is allowed inside local work. All ranks finish the same phase
		// before any can publish a file or propagate a rank-local I/O error.
		void phase(const binsim::Collective& workers, const auto& work)
		{
			collective_call(workers, "FCI vector I/O failed on another rank", work);
		}

		class File
		{
			int fd = -1;

		  public:
			File()						 = default;
			File(const File&)			 = delete;
			File& operator=(const File&) = delete;

			~File()
			{
				if (fd >= 0)
					::close(fd);
			}

			void close()
			{
				if (fd >= 0)
				{
					const int status = ::close(fd);
					fd				 = -1;
					require(status == 0, "Cannot close FCI vector file");
				}
			}

			void open(const std::string& path, int flags)
			{
				close();
				fd = ::open(path.c_str(), flags, 0600);
				require(fd >= 0, "Cannot open FCI vector file: " + path);
			}

			void resize(size_t elements)
			{
				require(::ftruncate(fd, off_t(product(elements, sizeof(double)))) == 0, "Cannot size FCI vector file");
			}

			void transfer(bool write, size_t first, std::span<double> data)
			{
				const auto offset = off_t(product(first, sizeof(double)));
				auto* bytes		  = reinterpret_cast<char*>(data.data());
				for (size_t done = 0; done < data.size_bytes();)
				{
					const auto count = data.size_bytes() - done;
					const auto n	 = write ? ::pwrite(fd, bytes + done, count, offset + off_t(done))
											 : ::pread(fd, bytes + done, count, offset + off_t(done));
					if (n < 0 && errno == EINTR)
						continue;
					if (n <= 0)
						throw std::runtime_error("FCI vector I/O failed or truncated");
					done += size_t(n);
				}
				// Bound the number of dirty pages even for a many-GiB rank-local vector.
				if (write)
					require(::fdatasync(fd) == 0, "Cannot flush FCI vector file");
				(void)::posix_fadvise(fd, offset, off_t(data.size_bytes()), POSIX_FADV_DONTNEED);
			}
		};

		constexpr auto format = "BINSIM_LOBPCG_SHARDS_V1";

		void read_layout(const std::string& path, const ::Space& ci, std::span<uint64_t> index)
		{
			std::ifstream in(path + "/layout.txt");
			std::string tag;
			size_t dimension, blocks, files;
			in >> tag >> dimension >> blocks >> files;
			require(in && tag == format && dimension == ci.dim && blocks == ci.blocks.size() && files,
					"Invalid FCI shard header");
			for (size_t id = 0; id < blocks; ++id)
			{
				size_t actual, owner, offset, na, nb;
				in >> actual >> owner >> offset >> na >> nb;
				const auto& b = ci.blocks[id];
				require(in && actual == id && owner < files && na == b.na && nb == b.nb
							&& offset <= dimension - product(na, nb),
						"FCI shard layout differs from space");
				index[3 * id]	  = owner;
				index[3 * id + 1] = offset;
			}
		}

		void write_layout(const std::string& path, const ::Space& ci, int ranks, std::span<const uint64_t> index)
		{
			std::ofstream out(path + "/layout.txt");
			out << format << ' ' << ci.dim << ' ' << ci.blocks.size() << ' ' << ranks << '\n';
			for (size_t id = 0; id < ci.blocks.size(); ++id)
			{
				const auto& b = ci.blocks[id];
				out << id << ' ' << index[3 * id] << ' ' << index[3 * id + 1] << ' ' << b.na << ' ' << b.nb << '\n';
			}
			out.close();
			require(bool(out), "Cannot write FCI shard layout");
		}
	}

	void vector_file(const std::string& path,
					 const ::Space& ci,
					 std::span<const size_t> ids,
					 std::span<double> values,
					 const binsim::Collective& workers,
					 bool write,
					 bool verify,
					 bool sharded)
	{
		workers.agree(std::as_bytes(std::span(path)));
		std::string staged;
		std::vector<uint64_t> index;
		const auto validate = [&]
		{
			require(!path.empty(), "Missing FCI vector path");
			if (write)
				staged = path + ".tmp";
			else
				sharded = std::filesystem::is_directory(path);
			const auto bytes = product(ci.dim, sizeof(double));
			if (!sharded && !write)
				require(std::filesystem::file_size(path) == bytes, "FCI vector file length differs from space");

			// Sum one (rank, local offset, ownership count) triple per block.
			if (sharded || write)
				index.resize(product(ci.blocks.size(), 3));
			size_t length = 0;
			for (size_t id : ids)
			{
				const auto& b = ci.blocks.at(id);
				if (write)
				{
					index[3 * id]	  = workers.rank();
					index[3 * id + 1] = length;
					++index[3 * id + 2];
				}
				const size_t count = product(b.na, b.nb);
				require(count <= values.size() - length, "FCI vector is too short");
				length += count;
			}
			require(length == values.size(), "FCI vector length differs from local blocks");
			if (sharded && !write)
				read_layout(path, ci, index);
		};
		phase(workers, validate);

		const std::array<uint64_t, 5> settings{ ci.dim, ci.blocks.size(), write, verify, sharded };
		workers.agree(std::as_bytes(std::span(settings)));
		if (write)
		{
			workers.sum(index);
			for (size_t i = 2; i < index.size(); i += 3)
				require(index[i] == 1, "FCI vector ownership is incomplete or duplicated");
		}

		bool created = false;
		try
		{
			const auto create = [&]
			{
				if (workers.rank())
					return;
				if (sharded)
				{
					require(std::filesystem::create_directory(staged), "Cannot create FCI shard directory: " + staged);
					created = true;
					write_layout(staged, ci, workers.size(), index);
				}
				else
				{
					File file;
					file.open(staged, O_CREAT | O_EXCL | O_WRONLY);
					created = true;
					file.resize(ci.dim);
					file.close();
				}
			};
			if (write)
				phase(workers, create);

			const auto transfer = [&]
			{
				const auto shard = [](const std::string& directory, uint64_t rank)
				{ return directory + "/rank-" + std::to_string(rank) + ".bin"; };
				File file;
				if (!sharded)
					file.open(write ? staged : path, write ? O_WRONLY : O_RDONLY);
				else if (write)
				{
					file.open(shard(staged, workers.rank()), O_CREAT | O_EXCL | O_WRONLY);
					file.resize(values.size());
				}
				constexpr size_t chunk = (size_t(128) << 20) / sizeof(double);
				const bool compare	   = verify && !write;
				AlignedVector<double> buffer(compare ? std::min(chunk, values.size()) : 0);
				size_t local	 = 0;
				uint64_t current = UINT64_MAX;
				for (size_t id : ids)
				{
					if (sharded && !write && current != index[3 * id])
					{
						current = index[3 * id];
						file.open(shard(path, current), O_RDONLY);
					}
					const auto& block  = ci.blocks[id];
					const size_t count = product(block.na, block.nb);
					const size_t base  = sharded ? index[3 * id + 1] : block.offset;
					for (size_t first = 0; first < count; first += chunk)
					{
						const auto part = values.subspan(local + first, std::min(count - first, chunk));
						if (!compare)
							file.transfer(write, base + first, part);
						else
						{
							file.transfer(false, base + first, std::span(buffer).first(part.size()));
							for (size_t i = 0; i < part.size(); ++i)
								if (!std::isfinite(buffer[i]) || buffer[i] != part[i])
									throw std::runtime_error("Saved FCI vector differs from memory");
						}
					}
					local += count;
				}
				file.close();
			};
			phase(workers, transfer);

			if (write && verify)
				vector_file(staged, ci, ids, values, workers, false, true);
			if (write)
				phase(workers,
					  [&]
					  {
						  if (!workers.rank())
							  std::filesystem::rename(staged, path);
					  });
		}
		catch (...)
		{
			if (created)
			{
				std::error_code ec;
				std::filesystem::remove_all(staged, ec);
			}
			throw;
		}
	}
}
