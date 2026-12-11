#pragma once

// D3DCompile with a cache that a background job fills while the game loads, so the first outdoor frame only creates
// the shaders from compiled code. No game dependency (the offline checks use it too and simply never start the
// background job). D3DCompile needs no device and is safe off the render thread.
//
// Disk (2026-11-22): with SetDiskDir, compiled code is also kept in files there, one per shader, named by a hash of
// the source, entry, target and compile flags, so a later start reads them instead of compiling (8 to 12 minutes for
// the 0.4.0 shaders on the user's PC). A file whose header does not match its key is ignored and written again. After
// the background job, files no job of this start asked for and not read for 14 days are deleted (an older build's
// shaders); a file read from the disk has its time set to now.
//
// Shipped (2026-11-22): SetShippedDir names a read-only folder of the same files made at build time
// (tools/offline/ShaderPack.cpp, from ShaderJobs::Shipped), looked in first: a start after an update then compiles
// nothing. DXBC does not depend on the GPU or driver (the driver turns it into GPU code when a shader is created).

#include <d3dcompiler.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace ShaderCache
{
	struct Job
	{
		std::string source;
		std::string entry;
		std::string target;
		std::string name;
	};

	struct DiskStats
	{
		std::size_t shipped{ 0 };   // read from the shipped folder
		std::size_t hits{ 0 };      // read from the cache folder
		std::size_t writes{ 0 };    // written after compiling
		std::size_t failures{ 0 };  // compiled but the file could not be written
		std::size_t pruned{ 0 };    // old files deleted after the background job
	};

	namespace detail
	{
		inline constexpr UINT     kFlags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
		inline constexpr char     kMagic[4]{ 'G', 'F', 'S', 'C' };
		inline constexpr uint32_t kFormat = 2;   // 2: a hash of the code itself (Codex 2026-11-22: a damaged file of the right length was taken)
		inline constexpr uint64_t kNameBasis = 14695981039346656037ull;   // FNV-1a's own offset basis
		inline constexpr uint64_t kCheckBasis = 0x84222325cbf29ce4ull;    // a second one, for the hash kept in the file

		struct State
		{
			std::mutex                       lock;
			std::map<std::string, ID3DBlob*> blobs;   // lives as long as the process (nothing to release at exit)
			std::shared_future<void>         job;
			double                           ms{ 0.0 };
			std::size_t                      jobs{ 0 };
			std::filesystem::path            disk;    // empty: no disk cache
			std::filesystem::path            ship;    // empty: no shipped folder
			DiskStats                        stats;
		};

		// Never destroyed: a static's destructor would wait for the job or release blobs after d3dcompiler unloaded.
		inline State& Get()
		{
			static State* const s = new State;
			return *s;
		}

		inline std::string Key(const std::string& a_source, const char* a_entry, const char* a_target)
		{
			return std::string(a_entry) + '|' + a_target + '|' + a_source;
		}

		inline uint64_t Hash(const std::string& a_text, uint64_t a_basis)
		{
			uint64_t h = a_basis;
			for (const unsigned char c : a_text) {
				h ^= c;
				h *= 1099511628211ull;
			}
			return h;
		}
		// the compiler and its flags are part of the key: another d3dcompiler or other flags give other code
		inline std::string Identity(const std::string& a_key)
		{
			return std::to_string(D3D_COMPILER_VERSION) + '|' + std::to_string(kFlags) + '|' + a_key;
		}
		inline std::string FileName(const std::string& a_key)
		{
			char name[32];
			std::snprintf(name, sizeof(name), "%016llx.cso", static_cast<unsigned long long>(Hash(Identity(a_key), kNameBasis)));
			return name;
		}

		struct Header
		{
			char     magic[4];
			uint32_t format;
			uint64_t keyLength;
			uint64_t keyHash;
			uint64_t codeLength;
			uint64_t codeHash;
		};
		inline uint64_t HashBytes(const void* a_data, std::size_t a_size)
		{
			uint64_t h = kNameBasis;
			for (std::size_t i = 0; i < a_size; ++i) {
				h ^= static_cast<const unsigned char*>(a_data)[i];
				h *= 1099511628211ull;
			}
			return h;
		}

		// The cached code for a_key in a_dir, or nullptr (no file, or one that is not for this key).
		inline ID3DBlob* DiskLoad(const std::filesystem::path& a_dir, const std::string& a_key)
		{
			if (a_dir.empty()) return nullptr;
			std::ifstream in{ a_dir / FileName(a_key), std::ios::binary };
			if (!in) return nullptr;
			Header h{};
			if (!in.read(reinterpret_cast<char*>(&h), sizeof(h))) return nullptr;
			const std::string id = Identity(a_key);
			if (std::memcmp(h.magic, kMagic, 4) != 0 || h.format != kFormat || h.keyLength != id.size() || h.keyHash != Hash(id, kCheckBasis) ||
				h.codeLength == 0 || h.codeLength > (64ull << 20)) {
				return nullptr;
			}
			ID3DBlob* blob = nullptr;
			if (FAILED(D3DCreateBlob(static_cast<SIZE_T>(h.codeLength), &blob)) || !blob) return nullptr;
			if (!in.read(static_cast<char*>(blob->GetBufferPointer()), static_cast<std::streamsize>(h.codeLength)) ||
				in.peek() != std::char_traits<char>::eof() || HashBytes(blob->GetBufferPointer(), blob->GetBufferSize()) != h.codeHash) {
				blob->Release();
				return nullptr;
			}
			return blob;
		}

		// Writes a_code for a_key into a_dir (a temporary file renamed over the name, so a reader never sees half a file).
		inline bool DiskSave(const std::filesystem::path& a_dir, const std::string& a_key, ID3DBlob* a_code)
		{
			if (a_dir.empty() || !a_code) return false;
			const std::string id = Identity(a_key);
			Header            h{};
			std::memcpy(h.magic, kMagic, 4);
			h.format = kFormat;
			h.keyLength = id.size();
			h.keyHash = Hash(id, kCheckBasis);
			h.codeLength = a_code->GetBufferSize();
			h.codeHash = HashBytes(a_code->GetBufferPointer(), a_code->GetBufferSize());
			const auto dest = a_dir / FileName(a_key);
			auto       temp = dest;
			temp += ".tmp" + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
			bool ok = false;
			{
				std::ofstream out{ temp, std::ios::binary | std::ios::trunc };
				ok = out && out.write(reinterpret_cast<const char*>(&h), sizeof(h)) &&
				     out.write(static_cast<const char*>(a_code->GetBufferPointer()), static_cast<std::streamsize>(h.codeLength));
				out.close();   // the last buffer is written here: a failure there must not count as written (Codex 2026-11-22)
				ok = ok && !out.fail();
			}
			std::error_code ec;
			if (ok) std::filesystem::rename(temp, dest, ec);   // replaces an existing file
			if (!ok || ec) {
				std::filesystem::remove(temp, ec);
				return false;
			}
			return true;
		}

		inline HRESULT Run(const std::string& a_source, const char* a_entry, const char* a_target, const char* a_name, ID3DBlob** a_code, ID3DBlob** a_errors)
		{
			return D3DCompile(a_source.data(), a_source.size(), a_name, nullptr, nullptr, a_entry, a_target, kFlags, 0, a_code, a_errors);
		}

		// The disk file if there is one, else compiled (and written to the disk).
		struct Outcome
		{
			bool fromShipped{ false };
			bool fromDisk{ false };
			bool written{ false };
		};
		inline HRESULT LoadOrRun(const std::filesystem::path& a_ship, const std::filesystem::path& a_dir, const std::string& a_source, const char* a_entry,
			const char* a_target, const char* a_name, ID3DBlob** a_code, ID3DBlob** a_errors, Outcome& a_out)
		{
			const std::string key = Key(a_source, a_entry, a_target);
			if (ID3DBlob* blob = DiskLoad(a_ship, key)) {
				*a_code = blob;
				if (a_errors) *a_errors = nullptr;
				a_out.fromShipped = true;
				return S_OK;
			}
			if (ID3DBlob* blob = DiskLoad(a_dir, key)) {
				std::error_code te;   // in use: its age starts again (the pruning keeps it)
				std::filesystem::last_write_time(a_dir / FileName(key), std::filesystem::file_time_type::clock::now(), te);
				*a_code = blob;
				if (a_errors) *a_errors = nullptr;
				a_out.fromDisk = true;
				return S_OK;
			}
			const HRESULT hr = Run(a_source, a_entry, a_target, a_name, a_code, a_errors);
			if (SUCCEEDED(hr) && *a_code && !a_dir.empty()) a_out.written = DiskSave(a_dir, key, *a_code);
			return hr;
		}

		inline void Count(State& a_s, const Outcome& a_out, bool a_compiled)
		{
			a_s.stats.shipped += a_out.fromShipped ? 1 : 0;
			a_s.stats.hits += a_out.fromDisk ? 1 : 0;
			a_s.stats.writes += a_out.written ? 1 : 0;
			a_s.stats.failures += a_compiled && !a_out.fromShipped && !a_out.fromDisk && !a_out.written && !a_s.disk.empty() ? 1 : 0;
		}
	}

	// Where compiled code is kept between starts (created if missing). Call before StartPrecompile; the offline checks
	// never call it (they run without a disk cache).
	inline bool SetDiskDir(const std::filesystem::path& a_dir)
	{
		std::error_code ec;
		std::filesystem::create_directories(a_dir, ec);
		if (!std::filesystem::is_directory(a_dir, ec)) return false;
		auto&                 s = detail::Get();
		const std::lock_guard guard(s.lock);
		s.disk = a_dir;
		return true;
	}

	// The shipped folder (read only; a missing folder is fine: then nothing is shipped). Call before StartPrecompile.
	inline void SetShippedDir(const std::filesystem::path& a_dir)
	{
		auto&                 s = detail::Get();
		const std::lock_guard guard(s.lock);
		s.ship = a_dir;
	}

	// True when no background job runs (none started, or it finished): Compile will not wait.
	inline bool Ready()
	{
		auto&                    s = detail::Get();
		std::shared_future<void> job;
		{
			const std::lock_guard guard(s.lock);
			job = s.job;
		}
		return !job.valid() || job.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
	}

	// Compiled code for this source, entry and target (the caller releases it). Waits for a running background job,
	// then takes its result; anything it did not produce (or that failed there) is read from the disk or compiled here,
	// so errors are reported by the caller as before.
	inline HRESULT Compile(const std::string& a_source, const char* a_entry, const char* a_target, const char* a_name, ID3DBlob** a_code, ID3DBlob** a_errors)
	{
		auto&                    s = detail::Get();
		std::shared_future<void> job;
		std::filesystem::path    dir;
		std::filesystem::path    ship;
		{
			const std::lock_guard guard(s.lock);
			job = s.job;
			dir = s.disk;
			ship = s.ship;
		}
		if (job.valid()) job.wait();
		{
			const std::lock_guard guard(s.lock);
			const auto            it = s.blobs.find(detail::Key(a_source, a_entry, a_target));
			if (it != s.blobs.end()) {
				it->second->AddRef();
				*a_code = it->second;
				if (a_errors) *a_errors = nullptr;
				return S_OK;
			}
		}
		detail::Outcome       out;
		const HRESULT         hr = detail::LoadOrRun(ship, dir, a_source, a_entry, a_target, a_name, a_code, a_errors, out);
		const std::lock_guard guard(s.lock);
		detail::Count(s, out, SUCCEEDED(hr) && *a_code);
		return hr;
	}

	// Starts compiling in the background (once), on up to 4 threads at a time by default (half the hardware threads) so
	// runtime startup stays gentle; offline tools (ShaderPack) may pass a higher a_maxThreads to use all cores.
	inline bool StartPrecompile(std::vector<Job> a_jobs, std::size_t a_maxThreads = 0)
	{
		auto&                 s = detail::Get();
		const std::lock_guard guard(s.lock);
		if (s.job.valid()) return true;
		s.jobs = a_jobs.size();
		const auto dir = s.disk;
		const auto ship = s.ship;
		try {
			s.job = std::async(std::launch::async, [jobs = std::move(a_jobs), dir, ship, a_maxThreads]() {
				auto&                    state = detail::Get();
				const auto               start = std::chrono::steady_clock::now();
				std::atomic<std::size_t> next{ 0 };
				auto                     work = [&]() {
					for (std::size_t i = next++; i < jobs.size(); i = next++) {
						const auto&     j = jobs[i];
						ID3DBlob*       code = nullptr;
						ID3DBlob*       errors = nullptr;
						detail::Outcome out;
						const HRESULT   hr = detail::LoadOrRun(ship, dir, j.source, j.entry.c_str(), j.target.c_str(), j.name.c_str(), &code, &errors, out);
						if (errors) errors->Release();
						const bool            ok = SUCCEEDED(hr) && code;
						const std::lock_guard lockState(state.lock);
						detail::Count(state, out, ok);
						if (!ok) {
							if (code) code->Release();
							continue;   // compiled again at first use, which logs the error
						}
						if (!state.blobs.emplace(detail::Key(j.source, j.entry.c_str(), j.target.c_str()), code).second) code->Release();
					}
				};
				const std::size_t        hw = std::max(1u, std::thread::hardware_concurrency());
				const std::size_t        limit = a_maxThreads > 0 ? a_maxThreads : std::min<std::size_t>(4, std::max<std::size_t>(1, hw / 2));
				const std::size_t        threads = std::min(limit, std::max<std::size_t>(1, jobs.size()));
				std::vector<std::thread> pool;
				try {
					for (std::size_t t = 1; t < threads; ++t) pool.emplace_back(work);
				} catch (const std::system_error&) {
					// fewer helpers: the loop below takes what they would have
				}
				work();
				for (auto& t : pool) t.join();
				// an older build's files: every name this start's jobs did not ask for
				std::size_t pruned = 0;
				if (!dir.empty()) {
					std::set<std::string> keep;
					for (const auto& j : jobs) keep.insert(detail::FileName(detail::Key(j.source, j.entry.c_str(), j.target.c_str())));
					std::error_code ec;
					for (std::filesystem::directory_iterator it{ dir, ec }, end; !ec && it != end; it.increment(ec)) {
						// and untouched for 14 days: a shader compiled only at first use (SunCols) or another FogSampling
						// variant is kept while it is in use (Codex 2026-11-22: deleting them recompiled them at every start)
						std::error_code te;
						const auto      age = std::filesystem::file_time_type::clock::now() - std::filesystem::last_write_time(it->path(), te);
						if (it->path().extension() == ".cso" && !keep.contains(it->path().filename().string()) && !te && age > std::chrono::hours(24 * 14)) {
							std::error_code rm;
							pruned += std::filesystem::remove(it->path(), rm) ? 1 : 0;
						}
					}
				}
				const auto            end = std::chrono::steady_clock::now();
				const std::lock_guard lockState(state.lock);
				state.ms = std::chrono::duration<double, std::milli>(end - start).count();
				state.stats.pruned = pruned;
			}).share();
		} catch (const std::system_error&) {
			return false;
		}
		return true;
	}

	// Background job's time (0 until it finished), and shaders cached / asked for.
	inline double PrecompileMs()
	{
		auto&                 s = detail::Get();
		const std::lock_guard guard(s.lock);
		return s.ms;
	}
	inline std::pair<std::size_t, std::size_t> PrecompileCount()
	{
		auto&                 s = detail::Get();
		const std::lock_guard guard(s.lock);
		return { s.blobs.size(), s.jobs };
	}
	inline DiskStats Disk()
	{
		auto&                 s = detail::Get();
		const std::lock_guard guard(s.lock);
		return s.stats;
	}
}
