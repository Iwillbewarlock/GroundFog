// Offline check of src/FogSightFingerprint.h: fog sight's install gate. The pattern checks need no dump: they run on
// the bytes around 1.6.1170's two call sites, typed in below from the dump (so a changed byte in the header fails
// here too), and on buffers built from them (every compared byte and bit matters, register bits that are masked out
// do not, the two d8 must be equal, the buffer's edges give no shape, the summary FogSight.cpp acts on). The checks
// against the whole function need the 1.6.1170 detection function dump, which is not in the repository (it is the
// game's machine code): read from GROUNDFOG_DETECT_DUMP, else from the author's
// Desktop\Claude outputs\test-logs-2026-11-22-pkg040-i\GroundFog_detect_callee.bin; without it they print SKIP and
// are not counted. Called from FogShaderCheck's main.

#include "CallScan.h"
#include "FogSightFingerprint.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace
{
	int g_fail = 0;

	void Check(bool a_ok, const char* a_name, const std::string& a_detail)
	{
		std::printf("%s %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_detail.c_str());
		if (!a_ok) {
			++g_fail;
		}
	}

	using FogSightFingerprint::Shape;

	constexpr std::size_t kDetectSize = 3145;   // the 1.6.1170 detection function's length
	constexpr std::size_t kSite15 = 0x31D, kSite47 = 0x3D8;

	// 1.6.1170, typed from the dump: the bytes before each call, the call, and the 5 bytes after it (the movss).
	// +311: lea r8,[rbp-64h]  mov rdx,r14  mov ecx,0Fh  call  movss xmm0,[rbp-64h]
	constexpr std::array<std::uint8_t, 22> kBytes15{ 0x4C, 0x8D, 0x45, 0x9C, 0x49, 0x8B, 0xD6, 0xB9, 0x0F, 0x00, 0x00, 0x00,
		0xE8, 0x9E, 0x53, 0xCF, 0xFF, 0xF3, 0x0F, 0x10, 0x45, 0x9C };
	// +3CB: lea r9,[rbp-60h]  mov r8,rsi  mov rdx,r14  lea ecx,[rax+2Fh]  call  movss xmm1,[rbp-60h]
	constexpr std::array<std::uint8_t, 23> kBytes47{ 0x4C, 0x8D, 0x4D, 0xA0, 0x4C, 0x8B, 0xC6, 0x49, 0x8B, 0xD6, 0x8D, 0x48, 0x2F,
		0xE8, 0xE3, 0x52, 0xCF, 0xFF, 0xF3, 0x0F, 0x10, 0x4D, 0xA0 };

	struct Site
	{
		const char*               name;
		Shape                     shape;
		std::vector<std::uint8_t> bytes;
		std::size_t               call;   // offset of the E8 in bytes
		std::span<const FogSightFingerprint::Rule> before;
	};

	std::vector<Site> Sites()
	{
		return { { "entry point 15", Shape::EntryPoint15, { kBytes15.begin(), kBytes15.end() }, 12, FogSightFingerprint::kEntryPoint15 },
			{ "entry point 47", Shape::EntryPoint47, { kBytes47.begin(), kBytes47.end() }, 13, FogSightFingerprint::kEntryPoint47 } };
	}

	// The rule for byte i of a site's bytes (before the call, then from the call on).
	FogSightFingerprint::Rule RuleAt(const Site& a_site, std::size_t a_i)
	{
		return a_i < a_site.call ? a_site.before[a_i] : FogSightFingerprint::kAfter[a_i - a_site.call];
	}

	std::string Env(const char* a_name)
	{
		char*       value = nullptr;
		std::size_t len = 0;
		std::string out;
		if (_dupenv_s(&value, &len, a_name) == 0 && value) {
			out = value;
		}
		std::free(value);
		return out;
	}

	std::filesystem::path DumpPath()
	{
		if (auto path = Env("GROUNDFOG_DETECT_DUMP"); !path.empty()) {
			return path;
		}
		const auto home = Env("USERPROFILE");
		return home.empty() ? std::filesystem::path{} : std::filesystem::path(home) / "Desktop/Claude outputs/test-logs-2026-11-22-pkg040-i/GroundFog_detect_callee.bin";
	}

	void PatternChecks()
	{
		const auto sites = Sites();
		{   // the typed-in 1.6.1170 bytes match the header's shapes, each as its own
			bool        ok = true;
			std::string detail;
			for (const auto& s : sites) {
				const auto got = FogSightFingerprint::ShapeAt(s.bytes, s.call);
				ok = ok && got == s.shape;
				detail += std::string(detail.empty() ? "" : ", ") + s.name + (got == s.shape ? " matches" : " DOES NOT MATCH");
			}
			Check(ok, "fog sight fingerprint: 1.6.1170's site bytes (typed in the test) match the header's shapes", detail);
		}
		{   // every bit of every compared byte fails when flipped; a register bit that is masked out may change
			int mustFail = 0, failed = 0, mayChange = 0, stillMatched = 0, exact = 0, masked = 0;
			for (const auto& s : sites) {
				for (std::size_t i = 0; i < s.bytes.size(); ++i) {
					const auto rule = RuleAt(s, i);
					if (rule.mask == 0) {
						continue;
					}
					++(rule.mask == 0xFF ? exact : masked);
					for (int bit = 0; bit < 8; ++bit) {
						auto b = s.bytes;
						b[i] ^= static_cast<std::uint8_t>(1u << bit);
						const auto got = FogSightFingerprint::ShapeAt(b, s.call);
						if (rule.mask & (1u << bit)) {
							++mustFail;
							failed += got == Shape::None ? 1 : 0;
						} else {
							++mayChange;
							stillMatched += got == s.shape ? 1 : 0;
						}
					}
				}
			}
			// exact bytes 13 + 12, masked bytes 3 + 5; compared bits 25 x 8 + 46, masked-out register bits 18
			Check(exact == 25 && masked == 8 && mustFail == 246 && failed == mustFail && mayChange == 18 && stillMatched == mayChange,
				"fog sight fingerprint: flipping any compared bit fails, a masked-out register bit may change",
				std::to_string(failed) + " of " + std::to_string(mustFail) + " compared-bit flips fail, " + std::to_string(stillMatched) + " of " +
					std::to_string(mayChange) + " register-bit flips still match (" + std::to_string(exact) + " exact bytes, " + std::to_string(masked) + " masked)");
		}
		{   // the two d8 must be equal: changing one fails, changing both passes; the call's rel32 may be anything
			int oneFails = 0, bothPass = 0, relPass = 0, tries = 0;
			for (const auto& s : sites) {
				const std::size_t lea = s.call - s.before.size() + FogSightFingerprint::kLeaDisp, movss = s.call + FogSightFingerprint::kMovssDisp;
				for (int bit = 0; bit < 8; ++bit) {
					const auto x = static_cast<std::uint8_t>(1u << bit);
					auto       a = s.bytes, m = s.bytes, both = s.bytes, rel = s.bytes;
					a[lea] ^= x;
					m[movss] ^= x;
					both[lea] ^= x;
					both[movss] ^= x;
					rel[s.call + 1 + bit % 4] ^= x;
					++tries;
					oneFails += FogSightFingerprint::ShapeAt(a, s.call) == Shape::None && FogSightFingerprint::ShapeAt(m, s.call) == Shape::None ? 1 : 0;
					bothPass += FogSightFingerprint::ShapeAt(both, s.call) == s.shape ? 1 : 0;
					relPass += FogSightFingerprint::ShapeAt(rel, s.call) == s.shape ? 1 : 0;
				}
			}
			Check(oneFails == tries && bothPass == tries && relPass == tries, "fog sight fingerprint: the lea's and the movss's d8 must be equal, the rel32 is free",
				std::to_string(oneFails) + " of " + std::to_string(tries) + " one-sided d8 changes fail, " + std::to_string(bothPass) + " paired changes and " +
					std::to_string(relPass) + " rel32 changes still match");
		}
		{   // return values at the edges: the window exactly fills the buffer; one byte short at either end, offsets at and
			// past the end and an empty buffer give no shape (ShapeAt checks the room before it reads)
			bool ok = true;
			for (const auto& s : sites) {
				const std::vector<std::uint8_t> noFirst(s.bytes.begin() + 1, s.bytes.end()), noLast(s.bytes.begin(), s.bytes.end() - 1);
				ok = ok && FogSightFingerprint::ShapeAt(s.bytes, s.call) == s.shape && FogSightFingerprint::ShapeAt(noFirst, s.call - 1) == Shape::None &&
				     FogSightFingerprint::ShapeAt(noLast, s.call) == Shape::None && FogSightFingerprint::ShapeAt(s.bytes, s.bytes.size()) == Shape::None &&
				     FogSightFingerprint::ShapeAt(s.bytes, s.bytes.size() + 64) == Shape::None &&
				     FogSightFingerprint::ShapeAt(s.bytes, std::numeric_limits<std::size_t>::max()) == Shape::None && FogSightFingerprint::ShapeAt(s.bytes, 0) == Shape::None;
			}
			ok = ok && FogSightFingerprint::ShapeAt({}, 0) == Shape::None;
			Check(ok, "fog sight fingerprint: offsets at the buffer's edges and outside it give no shape", "the 22 / 23-byte window fits exactly; one byte less at either end fails");
		}
		{   // the summary: one buffer with both sites and a bare E8 call
			std::vector<std::uint8_t> b(kBytes15.begin(), kBytes15.end());
			const std::size_t         at15 = 12, at47 = b.size() + 13;
			b.insert(b.end(), kBytes47.begin(), kBytes47.end());
			const std::size_t bare = b.size() + 3;
			b.insert(b.end(), { 0x90, 0x90, 0x90, 0xE8, 0x00, 0x00, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90 });
			const std::size_t both[]{ at15, at47 }, only15[]{ at15 }, mixed[]{ at47, bare, at15 };
			const auto        rBoth = FogSightFingerprint::Check(b, both), r15 = FogSightFingerprint::Check(b, only15), rMixed = FogSightFingerprint::Check(b, mixed),
					   rNone = FogSightFingerprint::Check(b, {});
			const bool ok = !rBoth.firstUnknown && rBoth.hasEntryPoint47 && !r15.firstUnknown && !r15.hasEntryPoint47 && rMixed.firstUnknown == bare &&
			                rMixed.hasEntryPoint47 && !rNone.firstUnknown && !rNone.hasEntryPoint47;
			Check(ok, "fog sight fingerprint: the summary (both shapes hook; 15 alone, an unknown call or no call does not)",
				"15 + 47: " + std::string(!rBoth.firstUnknown && rBoth.hasEntryPoint47 ? "hook" : "WRONG") + "; 15 alone: no 47; 47 + bare call + 15: first unknown at " +
					std::to_string(rMixed.firstUnknown.value_or(0)) + " (bare call at " + std::to_string(bare) + ")");
		}
	}

	void DumpChecks()
	{
		const auto      path = DumpPath();
		std::error_code ec;
		if (path.empty() || !std::filesystem::is_regular_file(path, ec)) {
			std::printf("SKIP fog sight fingerprint against the 1.6.1170 dump : not found at %s (set GROUNDFOG_DETECT_DUMP to its path); not counted\n",
				path.empty() ? "(no path)" : path.string().c_str());
			return;
		}
		std::ifstream                   in(path, std::ios::binary);
		const std::vector<std::uint8_t> dump{ std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>() };
		if (dump.size() < kDetectSize || dump[kSite15] != 0xE8) {
			Check(false, "fog sight fingerprint: the 1.6.1170 dump", path.string() + " has " + std::to_string(dump.size()) + " bytes, or no call at +31D");
			return;
		}
		const std::span<const std::uint8_t> code{ dump.data(), kDetectSize };
		constexpr std::uintptr_t            base = 0x140000000;
		const auto                          handle = CallScan::CallTarget(code, base, kSite15);   // HandleEntryPoint, as the call at +31D reaches it
		{   // the glue Install uses: the calls CallScan finds, then the check; and the typed-in bytes are the dump's
			const auto               hits = CallScan::FindCallsTo(code, base, handle);
			std::vector<std::size_t> calls;
			std::string              where;
			for (const auto& h : hits) {
				calls.push_back(h.offset);
				where += (where.empty() ? "+" : ", +") + std::format("{:X}", h.offset);
			}
			const auto r = FogSightFingerprint::Check(code, calls);
			const bool typed = std::equal(kBytes15.begin(), kBytes15.end(), code.begin() + (kSite15 - 12)) && std::equal(kBytes47.begin(), kBytes47.end(), code.begin() + (kSite47 - 13));
			const bool ok = calls.size() == 2 && calls[0] == kSite15 && calls[1] == kSite47 && FogSightFingerprint::ShapeAt(code, kSite15) == Shape::EntryPoint15 &&
			                FogSightFingerprint::ShapeAt(code, kSite47) == Shape::EntryPoint47 && !r.firstUnknown && r.hasEntryPoint47 && typed;
			Check(ok, "fog sight fingerprint: 1.6.1170's two HandleEntryPoint calls have the known shapes and fog sight would hook",
				"calls " + where + "; +31D entry point 15, +3D8 entry point 47; typed-in bytes " + (typed ? "equal the dump's" : "DIFFER from the dump"));
		}
		{   // no other E8 byte in the function (a call or a byte inside another instruction) has a known shape
			int others = 0, matched = 0;
			for (std::size_t i = 0; i < code.size(); ++i) {
				if (code[i] == 0xE8 && i != kSite15 && i != kSite47) {
					++others;
					matched += FogSightFingerprint::ShapeAt(code, i) != Shape::None ? 1 : 0;
				}
			}
			Check(others == 49 && matched == 0, "fog sight fingerprint: no other E8 byte in the 1.6.1170 function has a known shape",
				std::to_string(others) + " other E8 bytes, " + std::to_string(matched) + " matched");
		}
		{   // the observer from rdi instead of rsi still hooks; loading it into r9 instead of r8 stops the hook and names that call
			auto other = dump, wrong = dump;
			other[kSite47 - 7] = 0xC7;   // 4C 8B C6 -> 4C 8B C7: mov r8, rdi
			wrong[kSite47 - 7] = 0xCE;   // 4C 8B C6 -> 4C 8B CE: mov r9, rsi
			const std::size_t calls[]{ kSite15, kSite47 };
			const auto        rOther = FogSightFingerprint::Check(std::span<const std::uint8_t>{ other.data(), kDetectSize }, calls);
			const auto        rWrong = FogSightFingerprint::Check(std::span<const std::uint8_t>{ wrong.data(), kDetectSize }, calls);
			Check(!rOther.firstUnknown && rOther.hasEntryPoint47 && rWrong.firstUnknown == kSite47 && !rWrong.hasEntryPoint47,
				"fog sight fingerprint: another source register before the light's call still hooks, another argument register does not",
				std::string("mov r8, rdi: ") + (!rOther.firstUnknown ? "hooks" : "REFUSED") + "; mov r9, rsi: first unknown call at +" +
					std::format("{:X}", rWrong.firstUnknown.value_or(0)));
		}
	}
}

int RunFogSightFingerprintChecks()
{
	PatternChecks();
	DumpChecks();
	return g_fail;
}
