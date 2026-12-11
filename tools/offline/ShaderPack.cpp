// ShaderPack <folder>: writes the shipped shader files (2026-11-22). Every shader of ShaderJobs::Shipped() is compiled,
// or kept when its file in <folder> is already right, in ShaderCache's own file format and names, so the plugin reads
// them instead of compiling at start (8 to 12 minutes for the 0.4.0 shaders). Files no job asks for are deleted: the
// folder holds exactly this build's shaders. Exit 0 when every shader has a file that reads back.

#include "ShaderJobs.h"

#include <cstdio>
#include <filesystem>
#include <set>
#include <string>

int main(int argc, char** argv)
{
	if (argc < 2) {
		std::fprintf(stderr, "usage: ShaderPack <output folder>\n");
		return 2;
	}
	const std::filesystem::path out = argv[1];
	if (!ShaderCache::SetDiskDir(out)) {
		std::fprintf(stderr, "ShaderPack: %s could not be made\n", out.string().c_str());
		return 1;
	}
	const auto jobs = ShaderJobs::Shipped();
	const std::size_t workers = std::max<std::size_t>(1, std::thread::hardware_concurrency());
	if (!ShaderCache::StartPrecompile(jobs, workers)) {
		std::fprintf(stderr, "ShaderPack: the compile job could not start\n");
		return 1;
	}
	int failed = 0;
	for (const auto& j : jobs) {   // waits for the job, then takes its result (or compiles and reports what failed)
		ID3DBlob*     code = nullptr;
		ID3DBlob*     errors = nullptr;
		const HRESULT hr = ShaderCache::Compile(j.source, j.entry.c_str(), j.target.c_str(), j.name.c_str(), &code, &errors);
		if (FAILED(hr) || !code) {
			++failed;
			std::fprintf(stderr, "ShaderPack: %s %s %s failed: %s\n", j.name.c_str(), j.entry.c_str(), j.target.c_str(),
				errors ? static_cast<const char*>(errors->GetBufferPointer()) : "no message");
		}
		if (code) code->Release();
		if (errors) errors->Release();
	}
	std::set<std::string> keep;
	int                   missing = 0;
	for (const auto& j : jobs) {
		const std::string key = ShaderCache::detail::Key(j.source, j.entry.c_str(), j.target.c_str());
		keep.insert(ShaderCache::detail::FileName(key));
		if (ID3DBlob* b = ShaderCache::detail::DiskLoad(out, key)) {
			b->Release();
		} else {
			++missing;
			std::fprintf(stderr, "ShaderPack: no readable file for %s %s %s\n", j.name.c_str(), j.entry.c_str(), j.target.c_str());
		}
	}
	int             removed = 0;
	std::error_code ec;
	for (std::filesystem::directory_iterator it{ out, ec }, end; !ec && it != end; it.increment(ec)) {
		if (!keep.contains(it->path().filename().string())) {
			std::error_code rm;
			removed += std::filesystem::remove(it->path(), rm) ? 1 : 0;
		}
	}
	const auto disk = ShaderCache::Disk();
	std::printf("ShaderPack: %zu shaders in %s (%zu kept from the folder, %zu compiled and written, %d failed, %d without a file, %d other files deleted; %.0f ms)\n",
		jobs.size(), out.string().c_str(), disk.hits, disk.writes, failed, missing, removed, ShaderCache::PrecompileMs());
	return failed || missing ? 1 : 0;
}
