#pragma once

// Fog sight's install gate (FogSight.cpp): the machine code around each HandleEntryPoint call found in the detection
// function must have one of the shapes below, and one call must be the light's, or nothing is hooked.
//
// Where the shapes come from: Skyrim SE 1.6.1170, the detection function (3145 bytes, the dump the probe writes as
// GroundFog_detect_callee.bin), disassembled by hand and with capstone on 2026-11-25. Its two HandleEntryPoint calls:
//   +31D  lea r8,[rbp-64h]  mov rdx,r14  mov ecx,0Fh         call  movss xmm0,[rbp-64h]
//   +3D8  lea r9,[rbp-60h]  mov r8,rsi   mov rdx,r14  lea ecx,[rax+2Fh]  call  movss xmm1,[rbp-60h]
// Proven on 1.6.1170 by that disassembly: both calls take at most four values, all in registers (nothing is written to
// the stack argument slots); rax is 0 at `lea ecx,[rax+2Fh]` (every path to it passes `xor eax,eax`), so it is entry
// point 47; rdx holds the target, r8 the observer, and r9 the address of the float local the game reads back.
//
// What a match shows on any build: right before the call, the argument registers are loaded in these instruction
// forms (the last pointer argument is `lea [rbp+d8]`, the others 64-bit register moves, ecx 15 or rax + 47), and right
// after it the game reads a float from the same [rbp+d8], so that pointer is the address of a local float the game
// reads back. Which register the actors come from is not compared (masked out below), nor the call's rel32, nor d8
// itself (only that both d8 are equal).
//
// Not shown by a match (only by the 1.6.1170 disassembly, for 1.6.1170):
// - that no fifth value was written to the stack before the compared bytes;
// - that rax is 0 at the light call's `lea ecx,[rax+2Fh]` (if not, the call is another entry point; the thunk then
//   passes it on untouched, but that entry point's argument count is not known);
// - that the registers moved into rdx and r8 hold the target and the observer;
// - that no other path jumps into the middle of the compared bytes (a merged call tail, say, where r8 / r9 could hold
//   other values), or that the first compared byte starts an instruction. On 1.6.1170 a linear disassembly of the
//   function decodes cleanly to its end and no branch targets 0x2FA-0x31D or 0x3AA-0x3D8.
// The gate looks at the code, not at the version: any runtime whose code matches installs. Only 1.6.1170 was run in
// game; 1.5.97, other 1.6.x and 1.7.x were not examined. A correct call compiled another way (other instruction order,
// [rsp+...] or disp32 addressing, `mov ecx,2Fh`, xmm8-15) fails the check and fog sight stays off, by design.
// No game types here: the offline check (tools/offline/FogSightFingerprintCheck.cpp) includes it.

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>

namespace FogSightFingerprint
{
	enum class Shape : std::uint8_t
	{
		None,
		EntryPoint15,
		EntryPoint47,   // kModDetectionLight, the call fog sight acts on
	};

	// A byte b matches when (b & mask) == value.
	struct Rule
	{
		std::uint8_t value;
		std::uint8_t mask{ 0xFF };
	};
	inline constexpr Rule kAny{ 0x00, 0x00 };

	// REX is 0100WRXB; ModR/M is mod (bits 7-6), reg (5-3), rm (2-0). In a register-to-register `mov r64, r/m64` (8B,
	// mod 11) the source register is rm plus REX.B: those four bits are the only ones masked out.
	inline constexpr Rule kRexW_srcAny{ 0x48, 0xFE };    // REX.W, R 0, X 0, B any: destination rax-rdi, source any
	inline constexpr Rule kRexWR_srcAny{ 0x4C, 0xFE };   // REX.W, R 1, X 0, B any: destination r8-r15, source any
	inline constexpr Rule kToRdx{ 0xD0, 0xF8 };          // mod 11, reg 010 (rdx; r10 with REX.R), rm any
	inline constexpr Rule kToR8{ 0xC0, 0xF8 };           // mod 11, reg 000 (r8 with REX.R), rm any

	// The bytes right before the call. Index 3 is the d8 of the `lea [rbp+d8]` in both.
	inline constexpr std::array<Rule, 12> kEntryPoint15{ {
		{ 0x4C }, { 0x8D }, { 0x45 }, kAny,             // lea r8, [rbp+d8]    third value: a local float
		kRexW_srcAny, { 0x8B }, kToRdx,                 // mov rdx, r64        second: the target
		{ 0xB9 }, { 0x0F }, { 0x00 }, { 0x00 }, { 0x00 },   // mov ecx, 0Fh        first: entry point 15
	} };
	inline constexpr std::array<Rule, 13> kEntryPoint47{ {
		{ 0x4C }, { 0x8D }, { 0x4D }, kAny,   // lea r9, [rbp+d8]     fourth value: the light, a local float
		kRexWR_srcAny, { 0x8B }, kToR8,       // mov r8, r64          third: the observer
		kRexW_srcAny, { 0x8B }, kToRdx,       // mov rdx, r64         second: the target
		{ 0x8D }, { 0x48 }, { 0x2F },         // lea ecx, [rax+2Fh]   first: entry point 47
	} };
	inline constexpr std::size_t kLeaDisp = 3;

	// From the call on: E8 rel32, then movss xmm0-7, [rbp+d8] (F3 0F 10, ModR/M mod 01 rm 101, reg = the xmm, masked
	// out) with the same d8 as the lea before the call.
	inline constexpr std::array<Rule, 10> kAfter{ {
		{ 0xE8 }, kAny, kAny, kAny, kAny,
		{ 0xF3 }, { 0x0F }, { 0x10 }, { 0x45, 0xC7 }, kAny,
	} };
	inline constexpr std::size_t kMovssDisp = 9;

	namespace detail
	{
		// every value fits its mask, so no rule is unmatchable by mistake
		template <std::size_t N>
		constexpr bool ValuesFitMasks(const std::array<Rule, N>& a_rules)
		{
			for (const auto& r : a_rules) {
				if ((r.value & r.mask) != r.value) {
					return false;
				}
			}
			return true;
		}
		static_assert(ValuesFitMasks(kEntryPoint15) && ValuesFitMasks(kEntryPoint47) && ValuesFitMasks(kAfter));

		constexpr bool Matches(std::span<const std::uint8_t> a_bytes, std::span<const Rule> a_rules) noexcept
		{
			for (std::size_t i = 0; i < a_rules.size(); ++i) {
				if ((a_bytes[i] & a_rules[i].mask) != a_rules[i].value) {
					return false;
				}
			}
			return true;
		}
	}

	// The shape of the call at a_call (an offset into a_code), None when the bytes around it match no known shape.
	// Reads only inside a_code.
	[[nodiscard]] constexpr Shape ShapeAt(std::span<const std::uint8_t> a_code, std::size_t a_call) noexcept
	{
		if (a_call > a_code.size() || a_code.size() - a_call < kAfter.size() || !detail::Matches(a_code.subspan(a_call), kAfter)) {
			return Shape::None;
		}
		const auto d8 = a_code[a_call + kMovssDisp];
		for (const auto shape : { Shape::EntryPoint15, Shape::EntryPoint47 }) {
			const std::span<const Rule> before = shape == Shape::EntryPoint15 ? std::span<const Rule>(kEntryPoint15) : std::span<const Rule>(kEntryPoint47);
			if (a_call < before.size()) {
				continue;
			}
			const auto start = a_call - before.size();
			if (detail::Matches(a_code.subspan(start), before) && a_code[start + kLeaDisp] == d8) {
				return shape;
			}
		}
		return Shape::None;
	}

	struct Result
	{
		std::optional<std::size_t> firstUnknown;              // offset of the first call of no known shape
		bool                       hasEntryPoint47{ false };  // at least one call has the entry point 47 shape
	};

	// Fog sight may be hooked when !firstUnknown && hasEntryPoint47.
	[[nodiscard]] constexpr Result Check(std::span<const std::uint8_t> a_code, std::span<const std::size_t> a_calls) noexcept
	{
		Result out{};
		for (const auto call : a_calls) {
			const auto shape = ShapeAt(a_code, call);
			if (shape == Shape::None && !out.firstUnknown) {
				out.firstUnknown = call;
			}
			out.hasEntryPoint47 = out.hasEntryPoint47 || shape == Shape::EntryPoint47;
		}
		return out;
	}
}
