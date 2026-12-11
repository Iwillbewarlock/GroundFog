// Offline check of indoor floor field builder (IndoorFieldMath.h) and indoor 4-bit SideBits wind simulation (WindSim +
// CSIndoorLand on D3D11 WARP; DESIGN-indoor-1a-draw.md section 3 & 6):
//   1. Severio fallback (TriangleNear within 256u), door-portal invalidation, SideBits symmetry, openness, poolFactor
//      (water + local hollow), and rotated MistObb suppression with edge feathering.
//   2. Multi-level FloorSwitchTracker (30-frame hysteresis, 256u immediate jump, 70% overlap partialUpdate vs full reset).
//   3. RecenterGrid integer texel shift + exposed strip rasterisation matching a fresh build.
//   4. 2D SideBits LineVisible (same room open, wall blocked, doorway open, diagonal corner both-blocked vs one-L open).
//   5. GPU WARP WindSim indoor mode:
//      (a) Two rooms sharing a zero-thickness SideBits partition wall: strong blast in room A -> 0.000000 leak into room B.
//      (b) Closed 64x64 room with interior partition + 1 doorway over 300 s (4500 steps @ 1/15 s): finite, 0.000 outside
//          floor, corner density <= 1.5x mean, and CSColumn mistKeep scaling check.

#include "IndoorFieldMath.h"
#include "IndoorPresets.h"
#include "IndoorVariation.h"
#include "NoiseVolume.h"
#include "RaymarchShaders.h"
#include "ShaderCache.h"
#include "WindSim.h"

#include <d3d11.h>
#include <d3dcompiler.h>

#include "StylizedTextures.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

namespace
{
	int g_fail = 0;

	void Check(bool a_ok, const char* a_name, const std::string& a_detail)
	{
		std::printf("%s %s : %s\n", a_ok ? "PASS" : "FAIL", a_name, a_detail.c_str());
		if (!a_ok) ++g_fail;
	}

	namespace M = IndoorFieldMath;
	namespace N = IndoorNav;

	// Helper: creates a rectangular flat navmesh quad split into 2 linked triangles on [x0, x1] x [y0, y1] at height z.
	N::Mesh MakeQuadMesh(std::uint32_t a_formId, float a_x0, float a_y0, float a_x1, float a_y1, float a_z, bool a_door = false)
	{
		N::Mesh m;
		m.formId = a_formId;
		m.verts = { { a_x0, a_y0, a_z }, { a_x1, a_y0, a_z }, { a_x1, a_y1, a_z }, { a_x0, a_y1, a_z } };
		N::Tri t0;
		t0.v[0] = 0; t0.v[1] = 1; t0.v[2] = 2;
		t0.adj[0] = N::kNone16; t0.adj[1] = N::kNone16; t0.adj[2] = 1;
		N::Tri t1;
		t1.v[0] = 0; t1.v[1] = 2; t1.v[2] = 3;
		t1.adj[0] = 0; t1.adj[1] = N::kNone16; t1.adj[2] = N::kNone16;
		m.tris = { t0, t1 };
		if (a_door) {
			m.doorTris = { 0, 1 };
		}
		return m;
	}

	// Builds a grid of N x N linked quads (2 triangles each) with optional custom z(i, j) function.
	template <class ZFn>
	N::Mesh MakePatchMesh(std::uint32_t a_formId, int a_nx, int a_ny, float a_x0, float a_y0, float a_step, ZFn a_zFn)
	{
		N::Mesh m;
		m.formId = a_formId;
		const int vx = a_nx + 1, vy = a_ny + 1;
		m.verts.resize(static_cast<std::size_t>(vx * vy));
		for (int j = 0; j < vy; ++j) {
			for (int i = 0; i < vx; ++i) {
				const float x = a_x0 + i * a_step;
				const float y = a_y0 + j * a_step;
				m.verts[static_cast<std::size_t>(j * vx + i)] = { x, y, a_zFn(x, y) };
			}
		}
		m.tris.resize(static_cast<std::size_t>(a_nx * a_ny * 2));
		auto tid = [&](int i, int j, int k) -> std::uint16_t { return static_cast<std::uint16_t>((j * a_nx + i) * 2 + k); };
		auto vid = [&](int i, int j) -> std::uint16_t { return static_cast<std::uint16_t>(j * vx + i); };
		for (int j = 0; j < a_ny; ++j) {
			for (int i = 0; i < a_nx; ++i) {
				// t0: (i,j)-(i+1,j)-(i+1,j+1); edges: 0=south, 1=east, 2=diag(t1)
				N::Tri& t0 = m.tris[tid(i, j, 0)];
				t0.v[0] = vid(i, j); t0.v[1] = vid(i + 1, j); t0.v[2] = vid(i + 1, j + 1);
				t0.adj[0] = j > 0 ? tid(i, j - 1, 1) : N::kNone16;
				t0.adj[1] = i + 1 < a_nx ? tid(i + 1, j, 1) : N::kNone16;
				t0.adj[2] = tid(i, j, 1);
				// t1: (i,j)-(i+1,j+1)-(i,j+1); edges: 0=diag(t0), 1=north, 2=west
				N::Tri& t1 = m.tris[tid(i, j, 1)];
				t1.v[0] = vid(i, j); t1.v[1] = vid(i + 1, j + 1); t1.v[2] = vid(i, j + 1);
				t1.adj[0] = tid(i, j, 0);
				t1.adj[1] = j + 1 < a_ny ? tid(i, j + 1, 0) : N::kNone16;
				t1.adj[2] = i > 0 ? tid(i - 1, j, 0) : N::kNone16;
			}
		}
		return m;
	}

	void TestSeverioDoorMetaAndSymmetry()
	{
		// Floor patch [-256, 256]^2 with a bowl hollow at (0, 0) and a door triangle at the edge
		M::SnapshotInput in;
		in.entryGen = 7;
		in.cellFormId = 0x00012345u;
		in.worldSize = 1024.0f;
		in.resolution = 64;   // 16-unit texels
		in.hasWater = true;
		in.waterHeight = -10.0f;
		in.mistCfg.mode = 0;   // Way A suppression test
		in.mistCfg.suppression = 0.6f;

		auto mesh = MakePatchMesh(0x100u, 8, 8, -256.0f, -256.0f, 64.0f, [](float a_x, float a_y) {
			const float r = std::hypot(a_x, a_y);
			return r < 96.0f ? -12.0f : 32.0f;   // centre bowl sits below waterHeight (-10), rim at +32
		});
		// Mark one corner triangle as a door portal
		mesh.doorTris.push_back(0);
		in.nav.meshes.push_back(std::move(mesh));

		// Severio fallback: stand 100 units outside the navmesh edge (within 256u fallback radius)
		in.playerPos = { -340.0f, 0.0f, 32.0f };
		// Add a rotated MistObb covering around (160, 0, 56)
		M::MistObb obb;
		obb.pos[0] = 160.0f; obb.pos[1] = 0.0f; obb.pos[2] = 56.0f;
		obb.rot[2] = 0.785398f;   // 45 deg Z
		obb.bmin[0] = -40.0f; obb.bmin[1] = -40.0f; obb.bmin[2] = -40.0f;
		obb.bmax[0] = 40.0f;  obb.bmax[1] = 40.0f;  obb.bmax[2] = 40.0f;
		obb.scale = 1.0f;
		in.mistObbs.push_back(obb);

		const auto built = M::BuildFromSnapshot(in, 1);

		// Stand far outside (> 256u): must fail to find a start triangle
		in.playerPos = { -700.0f, 0.0f, 32.0f };
		const auto farOut = M::BuildFromSnapshot(in, 2);

		// Verify SideBits symmetry across all valid pairs
		bool sym = true;
		const int n = built.resolution;
		for (int j = 0; j < n; ++j) {
			for (int i = 0; i < n; ++i) {
				const auto t = static_cast<std::size_t>(j * n + i);
				if (!(built.floorZ[t] > -1.0e29f)) continue;
				if (i + 1 < n && built.floorZ[t + 1] > -1.0e29f) {
					const bool e = (built.sideBits[t] & N::kSideE) != 0;
					const bool w = (built.sideBits[t + 1] & N::kSideW) != 0;
					if (e != w) sym = false;
				}
				if (j + 1 < n && built.floorZ[t + n] > -1.0e29f) {
					const bool no = (built.sideBits[t] & N::kSideN) != 0;
					const bool so = (built.sideBits[t + n] & N::kSideS) != 0;
					if (no != so) sym = false;
				}
			}
		}

		// Check centre bowl (water clamped to -10, poolFactor = 1.0), mist OBB centre (~0.6), and door texel invalidated
		auto texAt = [&](float a_wx, float a_wy) -> std::size_t {
			const int i = std::clamp(static_cast<int>(std::floor((a_wx - built.originX) / built.texel)), 0, n - 1);
			const int j = std::clamp(static_cast<int>(std::floor((a_wy - built.originY) / built.texel)), 0, n - 1);
			return static_cast<std::size_t>(j * n + i);
		};
		const auto tBowl = texAt(0.0f, 0.0f);
		const auto tMist = texAt(160.0f, 0.0f);
		const auto tDry = texAt(0.0f, 180.0f);
		const auto tDoor = texAt(-210.0f, -245.0f);   // inside tri 0 (-256,-256)-(-192,-256)-(-192,-192)
		const float poolBowl = static_cast<float>((built.floorMeta[tBowl] >> 16) & 0xFFu) / 255.0f;
		const float mistIn = M::DecodeMistScale(built.floorMeta[tMist]);
		const float mistOut = M::DecodeMistScale(built.floorMeta[tDry]);
		const float openDry = static_cast<float>((built.floorMeta[tDry] >> 8) & 0xFFu) / 255.0f;

		const bool ok = built.hasValidFloor && built.startNode >= 0 && !farOut.hasValidFloor && farOut.startNode < 0 && sym &&
		                std::fabs(built.floorZ[tBowl] - (-10.0f)) < 1e-3f && poolBowl > 0.95f && std::fabs(mistIn - 0.4f) < 0.03f &&
		                std::fabs(mistOut - 1.0f) < 0.03f && openDry > 0.5f && !(built.floorZ[tDoor] > -1.0e29f) && built.floorMeta[tDoor] == 0u;
		Check(ok, "indoor field: Severio fallback, door invalidation, SideBits symmetry, water/hollow pool, rotated MistObb",
			std::format("start {}, farStart {}, sym {}, bowlZ {:.1f} pool {:.2f}, mistScale {:.2f}/{:.2f}, open {:.2f}, doorValid {}",
				built.startNode, farOut.startNode, sym, built.floorZ[tBowl], poolBowl, mistIn, mistOut, openDry, built.floorZ[tDoor] > -1.0e29f));

		// Asymmetric elongated OBB rotated +45 deg around Z (checks NiMatrix3::SetEulerAnglesXYZ sign convention)
		M::MistObb obbAsym;
		obbAsym.pos[0] = 0.0f; obbAsym.pos[1] = 0.0f; obbAsym.pos[2] = 0.0f;
		obbAsym.rot[2] = 0.78539816f;
		obbAsym.bmin[0] = -100.0f; obbAsym.bmin[1] = -10.0f; obbAsym.bmin[2] = -10.0f;
		obbAsym.bmax[0] = 100.0f;  obbAsym.bmax[1] = 10.0f;  obbAsym.bmax[2] = 10.0f;
		obbAsym.scale = 1.0f;
		const std::vector<M::MistObb> asymList{ obbAsym };
		const float asymIn = M::MistSuppressAt(42.4264f, -42.4264f, 0.0f, asymList, 0.6f);
		const float asymMirrorOut = M::MistSuppressAt(42.4264f, 42.4264f, 0.0f, asymList, 0.6f);
		Check(std::fabs(asymIn - 0.6f) < 1e-3f && asymMirrorOut == 0.0f,
			"indoor field: asymmetric rotated MistObb matches NiMatrix3::SetEulerAnglesXYZ handedness",
			std::format("inside {:.3f} (~0.600), mirrored outside {:.3f} (0.000)", asymIn, asymMirrorOut));
	}

	void TestMultiLevelAndRecenter()
	{
		// Two disconnected floors stacked at z = 0 and z = 300 (same XY [-192, 192]^2)
		M::SnapshotInput in;
		in.entryGen = 10;
		in.worldSize = 1024.0f;
		in.resolution = 64;
		in.nav.meshes.push_back(MakeQuadMesh(0x201u, -192.0f, -192.0f, 192.0f, 192.0f, 0.0f));
		in.nav.meshes.push_back(MakeQuadMesh(0x202u, -192.0f, -192.0f, 192.0f, 192.0f, 300.0f));
		in.playerPos = { 0.0f, 0.0f, 0.0f };
		const auto f0 = M::BuildFromSnapshot(in, 1);

		// First mismatch observation only arms hysteresis (even with elapsed >= 30); requires 30 elapsed frames after arming
		M::FloorSwitchTracker tr;
		tr.Reset(0.0f, true);
		const int armOnly = tr.Check(f0, 0.0f, 0.0f, 220.0f, 30);
		const int at15 = tr.Check(f0, 0.0f, 0.0f, 220.0f, 15);
		const int at29 = tr.Check(f0, 0.0f, 0.0f, 220.0f, 14);
		const int at30 = tr.Check(f0, 0.0f, 0.0f, 220.0f, 1);

		// Large vertical jump (>= 256u) triggers immediately on 1 frame
		tr.Reset(0.0f, true);
		const int jump = tr.Check(f0, 0.0f, 0.0f, 300.0f, 1);

		// Recovery from initial !hasValidFloor build when player walks back onto the navmesh
		in.playerPos = { -900.0f, 0.0f, 0.0f };
		const auto fMissing = M::BuildFromSnapshot(in, 9);
		tr.Reset(0.0f, false);
		const int recovered = tr.Check(fMissing, 0.0f, 0.0f, 0.0f, 1);

		// Large sloped triangle: standing at low corner (8, 8, 4) where centroid Z is ~85 must NOT trigger false reflood
		M::SnapshotInput slopeIn;
		slopeIn.entryGen = 11;
		slopeIn.worldSize = 1024.0f;
		slopeIn.resolution = 64;
		N::Mesh slopeMesh;
		slopeMesh.formId = 0x203u;
		slopeMesh.verts = { { 0.0f, 0.0f, 0.0f }, { 512.0f, 0.0f, 256.0f }, { 0.0f, 512.0f, 0.0f } };
		N::Tri st;
		st.v[0] = 0; st.v[1] = 1; st.v[2] = 2;
		st.adj[0] = N::kNone16; st.adj[1] = N::kNone16; st.adj[2] = N::kNone16;
		slopeMesh.tris = { st };
		slopeIn.nav.meshes.push_back(std::move(slopeMesh));
		slopeIn.playerPos = { 8.0f, 8.0f, 4.0f };
		const auto fSlope = M::BuildFromSnapshot(slopeIn, 1);
		tr.Reset(4.0f, true);
		const int slope1 = tr.Check(fSlope, 8.0f, 8.0f, 4.0f, 30);
		const int slope2 = tr.Check(fSlope, 8.0f, 8.0f, 4.0f, 30);

		// Re-flood onto upper floor -> 0% height overlap -> partialUpdate == false
		const M::MistConfig wayACfg{ 0, 0, 0.6f, 0.75f, 1.5f };
		const auto fUpper = M::RefloodFromGraph(f0, jump, false, -1e30f, {}, wayACfg, {}, 2);
		// Re-flood onto same floor -> 100% overlap -> partialUpdate == true
		const auto fSame = M::RefloodFromGraph(f0, f0.startNode, false, -1e30f, {}, wayACfg, {}, 3);

		// Recenter across a wide floor [-600, 600]^2 that crosses grid borders: test small shift, N/2-1 (31), and N/2 (32)
		M::SnapshotInput wideIn;
		wideIn.entryGen = 12;
		wideIn.worldSize = 1024.0f;
		wideIn.resolution = 64;   // texel = 16
		wideIn.nav.meshes.push_back(MakePatchMesh(0x204u, 12, 12, -600.0f, -600.0f, 100.0f, [](float, float) { return 0.0f; }));
		wideIn.playerPos = { 0.0f, 0.0f, 0.0f };
		const auto wideBase = M::BuildFromSnapshot(wideIn, 1);
		auto compareRecenter = [&](float a_wx, float a_wy, int& a_dx, int& a_dy) -> int {
			const auto rec = M::RecenterGrid(wideBase, a_wx, a_wy, false, -1e30f, {}, wayACfg, {}, 2);
			a_dx = rec.shiftDx;
			a_dy = rec.shiftDy;
			wideIn.playerPos = { a_wx, a_wy, 0.0f };
			const auto fresh = M::BuildFromSnapshot(wideIn, 3);
			int        diff = 0;
			for (std::size_t t = 0; t < rec.floorZ.size(); ++t) {
				const bool va = rec.floorZ[t] > -1.0e29f;
				const bool vb = fresh.floorZ[t] > -1.0e29f;
				if (va != vb || (va && std::fabs(rec.floorZ[t] - fresh.floorZ[t]) > 1e-3f) || rec.sideBits[t] != fresh.sideBits[t]) ++diff;
			}
			return diff;
		};
		int        dxSmall = 0, dySmall = 0, dx31 = 0, dy31 = 0, dx32 = 0, dy32 = 0;
		const int  diffSmall = compareRecenter(64.0f, -32.0f, dxSmall, dySmall);
		const int  diff31 = compareRecenter(31.0f * 16.0f, 0.0f, dx31, dy31);
		const int  diff32 = compareRecenter(32.0f * 16.0f, 0.0f, dx32, dy32);

		const bool ok = armOnly < 0 && at15 < 0 && at29 < 0 && at30 >= 0 && jump >= 0 && !fMissing.hasValidFloor && recovered >= 0 &&
		                slope1 < 0 && slope2 < 0 && !fUpper.partialUpdate && fSame.partialUpdate &&
		                dxSmall == 4 && dySmall == -2 && diffSmall == 0 && dx31 == 31 && diff31 == 0 && dx32 == 32 && diff32 == 0;
		Check(ok, "indoor field: hysteresis arm+30, 256u jump, !validFloor recovery, slope stability, exposed-strip recenter (4/31/32)",
			std::format("arm/hyst {}/{}/{}/{}, jump {}, recov {}, slope {}/{}, partial {}/{}, recDiff small/31/32={}/{}/{}",
				armOnly, at15, at29, at30, jump, recovered, slope1, slope2, fUpper.partialUpdate, fSame.partialUpdate, diffSmall, diff31, diff32));

		// Far disconnected-room jump (BleakFallsBarrow01 moveto 00077782 regression): reflood must also recenter onto player
		// so the grid never stalls at the stale entrance origin with !hasValidFloor forever.
		M::SnapshotInput farIn;
		farIn.entryGen = 13;
		farIn.worldSize = 1024.0f;
		farIn.resolution = 64;
		farIn.nav.meshes.push_back(MakePatchMesh(0x205u, 4, 4, -7600.0f, 900.0f, 100.0f, [](float, float) { return 573.0f; }));
		farIn.nav.meshes.push_back(MakePatchMesh(0x206u, 4, 4, 6400.0f, -8800.0f, 100.0f, [](float, float) { return -2562.0f; }));
		farIn.playerPos = { -7400.0f, 1100.0f, 573.0f };
		const auto farBase = M::BuildFromSnapshot(farIn, 1);
		tr.Reset(573.0f, true);
		const int farJump = tr.Check(farBase, 6600.0f, -8600.0f, -2562.0f, 30);
		const auto farReflood = M::RefloodFromGraph(farBase, farJump, false, -1e30f, {}, wayACfg, {}, 2, 6600.0f, -8600.0f, 128.0f);
		const int  farNext = tr.Check(farReflood, 6600.0f, -8600.0f, -2562.0f, 30);
		const bool farOk = farBase.hasValidFloor && farJump >= 0 && farReflood.hasValidFloor && !farReflood.partialUpdate &&
		                   farReflood.originX > 5500.0f && farReflood.originY < -9000.0f && farNext < 0;
		Check(farOk, "indoor field: far disconnected-room jump refloods AND recenters without !hasValidFloor livelock",
			std::format("jump={} valid={} partial={} origin=({:.0f},{:.0f}) nextCheck={}",
				farJump, farReflood.hasValidFloor, farReflood.partialUpdate, farReflood.originX, farReflood.originY, farNext));
	}

	void TestLineVisible()
	{
		constexpr int n = 16;
		std::vector<std::uint8_t> bits(n * n, 0);
		auto at = [](int x, int y) { return static_cast<std::size_t>(y * n + x); };
		// Vertical partition between x=7 and x=8, with a 1-texel doorway at y=8
		for (int y = 0; y < n; ++y) {
			if (y == 8) continue;
			bits[at(7, y)] |= N::kSideE;
			bits[at(8, y)] |= N::kSideW;
		}
		// Closed diagonal corner at (3,3) -> (4,4): block both L-paths (3,3)->E and (3,3)->N
		bits[at(3, 3)] |= N::kSideE | N::kSideN;
		bits[at(4, 3)] |= N::kSideW;
		bits[at(3, 4)] |= N::kSideS;

		const bool sameRoom = M::LineVisible(bits, n, 5, 2, 6, 12);
		const bool throughObstacle = M::LineVisible(bits, n, 2, 2, 6, 12);
		const bool throughWall = M::LineVisible(bits, n, 5, 4, 10, 4);
		const bool throughDoor = M::LineVisible(bits, n, 5, 8, 10, 8);
		const bool diagBlocked = M::LineVisible(bits, n, 3, 3, 4, 4);
		// Open one L-path (3,3)->N->(3,4)->E->(4,4) by clearing (3,3) N
		bits[at(3, 3)] &= static_cast<std::uint8_t>(~N::kSideN);
		bits[at(3, 4)] &= static_cast<std::uint8_t>(~N::kSideS);
		const bool diagOneL = M::LineVisible(bits, n, 3, 3, 4, 4);

		const bool ok = sameRoom && !throughObstacle && !throughWall && throughDoor && !diagBlocked && diagOneL;
		Check(ok, "indoor field: 2D SideBits LineVisible (same room, obstacle/wall blocked, doorway open, diagonal corner guard)",
			std::format("same {}, obst {}, wall {}, door {}, diagBlocked {}, diagOneL {}", sameRoom, throughObstacle, throughWall, throughDoor, diagBlocked, diagOneL));
	}

	// ---- D3D11 WARP GPU checks for CSIndoorLand + 7 kernels 4-bit SideBits ----

	std::vector<float> ReadFloatTex(ID3D11Device* a_dev, ID3D11DeviceContext* a_ctx, ID3D11Texture2D* a_tex, int a_res, int a_channels, int a_ch, bool* a_readOk = nullptr)
	{
		if (a_readOk) *a_readOk = false;
		D3D11_TEXTURE2D_DESC d{};
		a_tex->GetDesc(&d);
		d.Usage = D3D11_USAGE_STAGING;
		d.BindFlags = 0;
		d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
		ID3D11Texture2D* stage = nullptr;
		std::vector<float> out(static_cast<std::size_t>(a_res * a_res), 0.0f);
		if (FAILED(a_dev->CreateTexture2D(&d, nullptr, &stage))) return out;
		a_ctx->CopyResource(stage, a_tex);
		D3D11_MAPPED_SUBRESOURCE m{};
		if (SUCCEEDED(a_ctx->Map(stage, 0, D3D11_MAP_READ, 0, &m))) {
			const bool isHalf = d.Format == DXGI_FORMAT_R16G16_FLOAT || d.Format == DXGI_FORMAT_R16_FLOAT;
			auto halfToFloat = [](std::uint16_t h) -> float {
				const std::uint32_t s = (h & 0x8000u) << 16;
				const std::uint32_t e = (h >> 10) & 0x1Fu;
				const std::uint32_t f = h & 0x03FFu;
				std::uint32_t       bits = 0;
				if (e == 0) {
					if (f != 0) {
						float v = static_cast<float>(f) / 1024.0f * (1.0f / 16384.0f);
						return s ? -v : v;
					}
					bits = s;
				} else if (e == 31) {
					bits = s | 0x7F800000u | (f << 13);
				} else {
					bits = s | ((e + 112) << 23) | (f << 13);
				}
				float v = 0.0f;
				std::memcpy(&v, &bits, 4);
				return v;
			};
			for (int y = 0; y < a_res; ++y) {
				const auto* row = static_cast<const std::uint8_t*>(m.pData) + static_cast<std::size_t>(y) * m.RowPitch;
				for (int x = 0; x < a_res; ++x) {
					if (isHalf) {
						const auto* p = reinterpret_cast<const std::uint16_t*>(row) + x * a_channels;
						out[static_cast<std::size_t>(y * a_res + x)] = halfToFloat(p[a_ch]);
					} else {
						const auto* p = reinterpret_cast<const float*>(row) + x * a_channels;
						out[static_cast<std::size_t>(y * a_res + x)] = p[a_ch];
					}
				}
			}
			a_ctx->Unmap(stage, 0);
			if (a_readOk) *a_readOk = true;
		}
		stage->Release();
		return out;
	}

	struct GpuIndoorInputs
	{
		ID3D11Texture2D*          floorZTex{ nullptr };
		ID3D11ShaderResourceView* floorZSrv{ nullptr };
		ID3D11Texture2D*          metaTex{ nullptr };
		ID3D11ShaderResourceView* metaSrv{ nullptr };
		ID3D11Texture2D*          sideTex{ nullptr };
		ID3D11ShaderResourceView* sideSrv{ nullptr };

		bool Create(ID3D11Device* a_dev, int a_n, const std::vector<float>& a_fz, const std::vector<std::uint32_t>& a_meta,
			const std::vector<std::uint8_t>& a_side)
		{
			auto mk = [&](DXGI_FORMAT a_fmt, const void* a_data, UINT a_pitch, ID3D11Texture2D*& a_t, ID3D11ShaderResourceView*& a_s) {
				D3D11_TEXTURE2D_DESC d{};
				d.Width = d.Height = static_cast<UINT>(a_n);
				d.MipLevels = d.ArraySize = 1;
				d.Format = a_fmt;
				d.SampleDesc.Count = 1;
				d.Usage = D3D11_USAGE_IMMUTABLE;
				d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
				D3D11_SUBRESOURCE_DATA init{ a_data, a_pitch, 0 };
				return SUCCEEDED(a_dev->CreateTexture2D(&d, &init, &a_t)) && SUCCEEDED(a_dev->CreateShaderResourceView(a_t, nullptr, &a_s));
			};
			return mk(DXGI_FORMAT_R32_FLOAT, a_fz.data(), static_cast<UINT>(a_n * sizeof(float)), floorZTex, floorZSrv) &&
			       mk(DXGI_FORMAT_R8G8B8A8_UNORM, a_meta.data(), static_cast<UINT>(a_n * sizeof(std::uint32_t)), metaTex, metaSrv) &&
			       mk(DXGI_FORMAT_R8_UINT, a_side.data(), static_cast<UINT>(a_n * sizeof(std::uint8_t)), sideTex, sideSrv);
		}
		void Release()
		{
			if (floorZSrv) floorZSrv->Release();
			if (floorZTex) floorZTex->Release();
			if (metaSrv) metaSrv->Release();
			if (metaTex) metaTex->Release();
			if (sideSrv) sideSrv->Release();
			if (sideTex) sideTex->Release();
		}
	};


	void TestIndoorCarryMapOnWarp()
	{
		ID3D11Device* dev = nullptr;
		ID3D11DeviceContext* ctx = nullptr;
		if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0,
			D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
			Check(false, "indoor carry: WARP device creation", "D3D11CreateDevice failed");
			return;
		}
		constexpr int n = 64;
		constexpr float cell = 16.0f;
		WindSim sim;
		std::string err;
		if (!sim.Create(dev, n, err)) {
			Check(false, "indoor carry: WindSim::Create", err);
			ctx->Release();
			dev->Release();
			return;
		}
		std::vector<float> floor(n * n, M::kInvalidFloorZ);
		std::vector<std::uint32_t> meta(n * n, 0u);
		std::vector<std::uint8_t> sides(n * n, 0u);
		for (int y = 1; y < n - 1; ++y) {
			for (int x = 1; x < n - 1; ++x) {
				const auto i = static_cast<std::size_t>(y * n + x);
				floor[i] = 100.0f;
				meta[i] = M::PackRgba8(1.0f, 1.0f, 0.0f, M::EncodeMistScale(1.0f));
				if (x == 1 || x == 32) sides[i] |= N::kSideW;
				if (x == 31 || x == n - 2) sides[i] |= N::kSideE;
				if (y == 1) sides[i] |= N::kSideS;
				if (y == n - 2) sides[i] |= N::kSideN;
			}
		}
		GpuIndoorInputs gpu;
		if (!gpu.Create(dev, n, floor, meta, sides)) {
			Check(false, "indoor carry: room textures", "Create failed");
			gpu.Release();
			sim.Release();
			ctx->Release();
			dev->Release();
			return;
		}

		struct Stats
		{
			float roomA{ 0.0f }, roomB{ 0.0f }, walls{ 0.0f };
			bool valid{ true };
		};
		auto read = [&]() {
			bool readX = false, readY = false;
			const auto cx = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 0, &readX);
			const auto cy = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 1, &readY);
			Stats r;
			r.valid = readX && readY;
			for (int y = 0; y < n; ++y) {
				for (int x = 0; x < n; ++x) {
					const auto i = static_cast<std::size_t>(y * n + x);
					const float d = std::hypot(cx[i], cy[i]);
					r.valid = r.valid && std::isfinite(cx[i]) && std::isfinite(cy[i]) && std::isfinite(d);
					if (x == 0 || y == 0 || x == n - 1 || y == n - 1) r.walls = std::max(r.walls, d);
					else if (x < 32) r.roomA = std::max(r.roomA, d);
					else r.roomB = std::max(r.roomB, d);
				}
			}
			return r;
		};
		const auto created = read();
		Check(created.valid && created.roomA == 0.0f && created.roomB == 0.0f && created.walls == 0.0f,
			"indoor carry: Create initializes the reference map", "finite zero displacement before Reset");

		sim.Reset(ctx);
		WindShaders::SimCB cb{};
		cb.grid[2] = cell; cb.grid[3] = static_cast<float>(n);
		cb.time[0] = 1.0f / 15.0f;
		// Reset base velocity each step, then add actor/eddy forces. Removing those forces gives truly still air,
		// so the decay assertion measures Carry settling alone, not continuing transport by residual momentum.
		cb.wind[2] = 1.0f / cb.time[0];
		cb.gust[1] = 600.0f; cb.gust[2] = 0.06f; cb.gust[3] = 0.2f;
		cb.pushHead[2] = 1.0f;
		sim.UpdateIndoorLand(ctx, cb, gpu.floorZSrv, gpu.metaSrv);

		// Uniform-flow 1-step MacCormack exactness check (Claude review #1): with uniform +x wind (120 u/s) and
		// zero pressure iterations, 2-pass Selle 2008 must give carry.x = -v*dt*exp(-0.35*dt) (~ -7.8155 u), never 1.5x.
		{
			WindShaders::SimCB ucb = cb;
			ucb.wind[0] = 120.0f;
			ucb.wind[1] = 0.0f;
			ucb.gust[0] = 0.0f;
			ucb.gust[3] = 0.0f;
			ucb.time[1] = ucb.time[0];
			sim.Step(ctx, ucb, nullptr, 0, gpu.sideSrv);
			bool uxOk = false, uyOk = false;
			const auto ucx = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 0, &uxOk);
			const auto ucy = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 1, &uyOk);
			const auto mid = static_cast<std::size_t>(32 * n + 16);
			const float expectedX = -120.0f * ucb.time[0] * std::exp(-0.35f * ucb.time[0]);
			Check(uxOk && uyOk && std::fabs(ucx[mid] - expectedX) < 0.15f && std::fabs(ucy[mid]) < 0.05f,
				"indoor carry: 2-pass Selle 2008 MacCormack matches exact uniform translation (no 1.5x overshoot)",
				std::format("measured ({:.4f}, {:.4f}) u vs expected ({:.4f}, 0.0000) u", ucx[mid], ucy[mid], expectedX));
		}
		sim.Reset(ctx);

		cb.counts[0] = 1.0f;
		cb.dragParams[1] = 8.0f;
		cb.dragSize[0][0] = 1.0f / (64.0f * 64.0f);
		cb.drags[0][0] = 30.5f * cell;
		cb.pushHead[3] = 2.0f;
		cb.eddies[0][0] = 29.5f * cell; cb.eddies[0][1] = 28.5f * cell;
		cb.eddies[1][0] = 29.5f * cell; cb.eddies[1][1] = 36.5f * cell;
		cb.eddies[0][2] = cb.eddies[1][2] = 1.0f / (80.0f * 80.0f);
		float peak = 0.0f, leak = 0.0f, wall = 0.0f;
		bool finite = true;
		Stats active;
		for (int step = 0; step < 45; ++step) {
			cb.time[1] += cb.time[0];
			const float phase = static_cast<float>(step) * 0.12f;
			cb.drags[0][1] = (32.5f + 3.0f * std::sin(phase)) * cell;
			cb.drags[0][3] = 3.0f * cell * (0.12f / cb.time[0]) * std::cos(phase);
			const float sign = ((step / 9) % 2) == 0 ? 1.0f : -1.0f;
			cb.eddies[0][3] = 260.0f * sign; cb.eddies[1][3] = -260.0f * sign;
			sim.Step(ctx, cb, nullptr, 24, gpu.sideSrv);
			active = read();
			finite = finite && active.valid;
			peak = std::max(peak, active.roomA);
			leak = std::max(leak, active.roomB);
			wall = std::max(wall, active.walls);
		}
		Check(finite && peak > 10.0f && peak <= 160.1f && active.roomA > 10.0f,
			"indoor carry: alternating eddies and actor drag accumulate bounded finite displacement",
			std::format("peak {:.6f} u, final active {:.6f} u", peak, active.roomA));

		cb.counts[0] = 0.0f;
		cb.pushHead[3] = 0.0f;
		float previous = active.roomA;
		float worstRise = 0.0f, worstDrop = 0.0f;
		bool smooth = true;
		for (int step = 0; step < 60; ++step) {
			cb.time[1] += cb.time[0];
			sim.Step(ctx, cb, nullptr, 24, gpu.sideSrv);
			const auto still = read();
			finite = finite && still.valid;
			leak = std::max(leak, still.roomB);
			wall = std::max(wall, still.walls);
			worstRise = std::max(worstRise, still.roomA - previous);
			worstDrop = std::max(worstDrop, previous - still.roomA);
			// Expected decay is 2.31% per step; allow FP16 rounding, but no jumps or resets.
			smooth = smooth && still.roomA <= previous + 0.02f &&
			         still.roomA >= previous * 0.94f - 0.125f;
			previous = still.roomA;
		}
		Check(finite && leak == 0.0f && wall == 0.0f,
			"indoor carry: zero-thickness SideBits wall isolates room B and wall cells",
			std::format("roomB {:.6f} u, walls {:.6f} u", leak, wall));
		Check(finite && smooth && previous < 0.5f * peak && previous < 0.5f * active.roomA,
			"indoor carry: 60 still steps decay smoothly below half the active displacement",
			std::format("peak {:.6f}, before {:.6f}, after {:.6f}, worst rise {:.6f}, drop {:.6f}",
				peak, active.roomA, previous, worstRise, worstDrop));

		// An integer recenter must copy offsets exactly and fill exposed cells with zero.
		bool beforeX = false, beforeY = false, afterX = false, afterY = false;
		const auto x0 = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 0, &beforeX);
		const auto y0 = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 1, &beforeY);
		sim.Shift(ctx, 3, -2);
		const auto x1 = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 0, &afterX);
		const auto y1 = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 1, &afterY);
		bool shiftOk = beforeX && beforeY && afterX && afterY;
		for (int y = 0; y < n; ++y) {
			for (int x = 0; x < n; ++x) {
				const auto i = static_cast<std::size_t>(y * n + x);
				const bool inside = x + 3 < n && y - 2 >= 0;
				const auto j = inside ? static_cast<std::size_t>((y - 2) * n + x + 3) : 0;
				shiftOk = shiftOk && x1[i] == (inside ? x0[j] : 0.0f) && y1[i] == (inside ? y0[j] : 0.0f);
			}
		}
		Check(shiftOk, "indoor carry: Shift copies offsets without interpolation", "shift (+3,-2), exposed cells zero");

		// Active dual-room wall isolation test (Claude review #6): drive +x wind across BOTH rooms so Room B's x=32
		// column traces across the zero-thickness SideBits wall (fractional f != 0), while Room A has strong Y swirl.
		// Any SideBits leak across x=31|32 would inject nonzero carry.y into Room B.
		{
			sim.Reset(ctx);
			WindShaders::SimCB wcb = cb;
			wcb.wind[0] = 96.0f;   // 0.4 cells/step across x=31|32
			wcb.wind[1] = 0.0f;
			wcb.gust[0] = 0.0f;
			wcb.gust[3] = 0.0f;
			wcb.counts[0] = 0.0f;
			wcb.pushHead[3] = 1.0f;
			wcb.eddies[0][0] = 30.5f * cell;
			wcb.eddies[0][1] = 32.5f * cell;
			wcb.eddies[0][2] = 1.0f / (64.0f * 64.0f);
			wcb.eddies[0][3] = 320.0f;
			float roomAY = 0.0f, roomBY = 0.0f;
			bool  wValid = true;
			for (int step = 0; step < 12; ++step) {
				wcb.time[1] += wcb.time[0];
				sim.Step(ctx, wcb, nullptr, 0, gpu.sideSrv);
			}
			bool okY = false;
			const auto cy = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 1, &okY);
			wValid = okY;
			for (int y = 1; y < n - 1; ++y) {
				for (int x = 1; x < n - 1; ++x) {
					const float ay = std::fabs(cy[static_cast<std::size_t>(y * n + x)]);
					wValid = wValid && std::isfinite(ay);
					if (x < 32) roomAY = std::max(roomAY, ay);
					else roomBY = std::max(roomBY, ay);
				}
			}
			Check(wValid && roomAY > 5.0f && roomBY == 0.0f,
				"indoor carry: active cross-wall flow isolates Room B carry.y from Room A swirl",
				std::format("roomA max |cy| {:.4f} u, roomB max |cy| {:.6f} u", roomAY, roomBY));
		}

		sim.Reset(ctx);
		const auto reset = read();
		// Zero-velocity Step swaps ping-pong targets without overwriting via Shift (Claude review #6).
		cb.counts[0] = 0.0f;
		cb.pushHead[3] = 0.0f;
		cb.wind[0] = cb.wind[1] = 0.0f;
		cb.time[1] += cb.time[0];
		sim.Step(ctx, cb, nullptr, 0, gpu.sideSrv);
		const auto resetStep = read();
		Check(reset.valid && resetStep.valid && reset.roomA == 0.0f && reset.roomB == 0.0f && reset.walls == 0.0f &&
			resetStep.roomA == 0.0f && resetStep.roomB == 0.0f && resetStep.walls == 0.0f,
			"indoor carry: Reset clears carry through a subsequent Step swap", "both ping-pong targets remain at rest");

		// Outdoor wind-relative 2-pass Selle 2008 MacCormack Carry checks:
		// (a) steady outdoor wind (120, 0) with zero actor/eddy disturbance must keep Carry = 0 (zero drift/stalling);
		// (b) eddy disturbance in steady 120 u/s wind must accumulate bounded finite Carry (> 5 u, <= 260.1 u).
		{
			sim.Reset(ctx);
			WindShaders::SimCB ocb{};
			ocb.grid[2] = 32.0f; ocb.grid[3] = static_cast<float>(n);
			ocb.time[0] = 1.0f / 30.0f;
			ocb.shift[2] = 1.0f / 30.0f;
			ocb.wind[0] = 120.0f; ocb.wind[1] = 0.0f; ocb.wind[2] = 1.0f / ocb.time[0];
			ocb.gust[0] = 0.0f; ocb.gust[1] = 600.0f; ocb.gust[2] = 0.06f; ocb.gust[3] = 0.0f;
			ocb.pushHead[2] = 0.0f;   // outdoor mode
			for (int step = 0; step < 10; ++step) {
				ocb.time[1] += ocb.time[0];
				sim.Step(ctx, ocb, nullptr, 0, nullptr, 0, true, false);
			}
			bool oxOk = false, oyOk = false;
			const auto ocx = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 0, &oxOk);
			const auto ocy = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 1, &oyOk);
			float maxSteady = 0.0f;
			for (int y = 4; y < n - 4; ++y) {
				for (int x = 4; x < n - 4; ++x) {
					maxSteady = std::max(maxSteady, std::hypot(ocx[static_cast<std::size_t>(y * n + x)], ocy[static_cast<std::size_t>(y * n + x)]));
				}
			}
			ocb.pushHead[3] = 1.0f;
			ocb.eddies[0][0] = 28.5f * 32.0f; ocb.eddies[0][1] = 32.5f * 32.0f;
			ocb.eddies[0][2] = 1.0f / (128.0f * 128.0f); ocb.eddies[0][3] = 320.0f;
			for (int step = 0; step < 15; ++step) {
				ocb.time[1] += ocb.time[0];
				sim.Step(ctx, ocb, nullptr, 4, nullptr, 0, true, false);
			}
			bool exOk = false, eyOk = false;
			const auto ecx = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 0, &exOk);
			const auto ecy = ReadFloatTex(dev, ctx, sim.CarryTexture(), n, 2, 1, &eyOk);
			float maxEddy = 0.0f;
			bool  eFinite = exOk && eyOk;
			for (int i = 0; i < n * n; ++i) {
				const float d = std::hypot(ecx[static_cast<std::size_t>(i)], ecy[static_cast<std::size_t>(i)]);
				eFinite = eFinite && std::isfinite(d);
				maxEddy = std::max(maxEddy, d);
			}
			Check(oxOk && oyOk && maxSteady < 0.05f && eFinite && maxEddy > 5.0f && maxEddy <= 260.1f,
				"outdoor carry: wind-relative MacCormack holds 0 in steady wind and swirls on eddies",
				std::format("steady 120u/s max {:.5f} u, eddy max {:.4f} u", maxSteady, maxEddy));
		}
		gpu.Release();
		sim.Release();
		ctx->Release();
		dev->Release();
	}

	void TestIndoorWindSimOnWarp(bool a_soak)
	{
		ID3D11Device*        dev = nullptr;
		ID3D11DeviceContext* ctx = nullptr;
		const HRESULT        hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
		if (FAILED(hr)) {
			Check(false, "indoor windsim: WARP device creation", "D3D11CreateDevice failed");
			return;
		}

		constexpr int   kN = 64;
		constexpr float kCell = 16.0f;
		WindSim         sim;
		std::string     err;
		if (!sim.Create(dev, kN, err, 0)) {
			Check(false, "indoor windsim: WindSim::Create (12 kernels including CSIndoorLand)", err);
			ctx->Release();
			dev->Release();
			return;
		}

		auto buildRoom = [&](bool a_withDoor) {
			std::vector<float>         fz(kN * kN, M::kInvalidFloorZ);
			std::vector<std::uint32_t> meta(kN * kN, 0u);
			std::vector<std::uint8_t>  side(kN * kN, 0u);
			auto at = [](int x, int y) { return static_cast<std::size_t>(y * kN + x); };
			for (int y = 8; y <= 55; ++y) {
				for (int x = 8; x <= 55; ++x) {
					const auto t = at(x, y);
					fz[t] = 100.0f;
					// Right half x >= 44 has 0.4 mistScale (0.6 suppression) for CSColumn mistScale verification
					const float mistScale = x >= 44 ? 0.4f : 1.0f;
					meta[t] = M::PackRgba8(1.0f, 1.0f, 0.0f, M::EncodeMistScale(mistScale));
					std::uint8_t b = 0;
					if (x == 8) b |= N::kSideW;
					if (x == 55) b |= N::kSideE;
					if (y == 8) b |= N::kSideS;
					if (y == 55) b |= N::kSideN;
					// Zero-thickness SideBits partition between x=31 and x=32 (both sides have valid floor!)
					const bool inDoor = a_withDoor && y >= 30 && y <= 33;
					if (!inDoor) {
						if (x == 31) b |= N::kSideE;
						if (x == 32) b |= N::kSideW;
					}
					side[t] = b;
				}
			}
			GpuIndoorInputs gpu;
			gpu.Create(dev, kN, fz, meta, side);
			return gpu;
		};

		// ---- Test A: Zero-thickness SideBits partition (no doorway) -> zero leak across wall ----
		{
			auto gpu = buildRoom(false);
			sim.Reset(ctx);
			WindShaders::SimCB cb{};
			cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = kCell; cb.grid[3] = static_cast<float>(kN);
			cb.time[0] = 1.0f / 30.0f;
			cb.wind[2] = 0.5f; cb.wind[3] = 0.5f;
			cb.gust[0] = 0.0f; cb.gust[1] = 600.0f; cb.gust[2] = 0.06f; cb.gust[3] = 0.2f;
			cb.pushHead[2] = 1.0f;   // indoorMode = 1
			sim.UpdateIndoorLand(ctx, cb, gpu.floorZSrv, gpu.metaSrv);

			// Inject a strong blast + kick inside room A far enough that its Gaussian tail is float-zero at x=32
			// ((248 / 24)^2 = 106.8 -> exp(-106.8) == 0), so any non-zero value in room B is purely a solver/advection leak.
			cb.counts[1] = 1.0f;
			cb.blasts[0][0] = 16.5f * kCell; cb.blasts[0][1] = 32.5f * kCell;
			cb.blasts[0][2] = 1.0f / (24.0f * 24.0f);
			cb.blasts[0][3] = 8.0f;
			cb.blastKicks[0][0] = 900.0f; cb.blastKicks[0][1] = 0.0f;
			for (int s = 0; s < 30; ++s) {
				cb.time[1] = static_cast<float>(s + 1) * cb.time[0];
				if (s >= 6) {
					cb.counts[1] = 0.0f;
				}
				sim.Step(ctx, cb, nullptr, 12, gpu.sideSrv);
			}
			const auto vx = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 0);
			const auto vy = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 1);
			const auto rho = ReadFloatTex(dev, ctx, sim.FogTexture(), kN, 2, 0);
			float      roomAMaxV = 0.0f, roomBMaxV = 0.0f, roomBMaxDRho = 0.0f, outMaxV = 0.0f;
			for (int y = 0; y < kN; ++y) {
				for (int x = 0; x < kN; ++x) {
					const auto  t = static_cast<std::size_t>(y * kN + x);
					const float spd = std::hypot(vx[t], vy[t]);
					if (x < 8 || x > 55 || y < 8 || y > 55) {
						outMaxV = std::max(outMaxV, spd);
					} else if (x <= 31) {
						roomAMaxV = std::max(roomAMaxV, spd);
					} else {
						roomBMaxV = std::max(roomBMaxV, spd);
						roomBMaxDRho = std::max(roomBMaxDRho, std::fabs(rho[t] - 1.0f));
					}
				}
			}
			gpu.Release();
			const bool ok = roomAMaxV > 1.0f && roomBMaxV == 0.0f && roomBMaxDRho == 0.0f && outMaxV == 0.0f;
			Check(ok, "indoor windsim: zero-thickness SideBits partition isolates room B completely (0.000 leak)",
				std::format("roomA maxV {:.2f}, roomB maxV {:.6f} max|dRho| {:.6f}, outside maxV {:.6f}", roomAMaxV, roomBMaxV, roomBMaxDRho, outMaxV));
		}

		// ---- Test B: Closed 64x64 room + partition with 1 doorway (10 s default; 300 s / 4500 steps with --indoor-soak) ----
		{
			const int soakSteps = a_soak ? 4500 : 150;
			auto gpu = buildRoom(true);
			sim.Reset(ctx);
			WindShaders::SimCB cb{};
			cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = kCell; cb.grid[3] = static_cast<float>(kN);
			cb.time[0] = 1.0f / 15.0f;   // 150 steps = 10 s (default); 4500 steps = 300 s (--indoor-soak)
			cb.wind[2] = 0.5f; cb.wind[3] = 0.5f;
			cb.gust[0] = 1.5f; cb.gust[1] = 600.0f; cb.gust[2] = 0.06f; cb.gust[3] = 0.2f;
			cb.counts[3] = 0.5f;         // wisp amount
			cb.pushHead[2] = 1.0f;
			sim.UpdateIndoorLand(ctx, cb, gpu.floorZSrv, gpu.metaSrv);

			for (int s = 0; s < soakSteps; ++s) {
				cb.time[1] = static_cast<float>(s + 1) * cb.time[0];
				sim.Step(ctx, cb, nullptr, 8, gpu.sideSrv);
			}
			sim.BuildColumns(ctx, nullptr, 95.0f, static_cast<float>(soakSteps) * cb.time[0], 0.0f, 0.0f, nullptr, { 1.15f, 0.0f, 1.0f, 0.0f },
				{ 0.0f, 0.0f, 0.0f, 1.5f }, { 0, 0, 0, 0 }, { 0.5f, 0, 0, 0 }, nullptr, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, 0, true);

			const auto vx = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 0);
			const auto vy = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 1);
			const auto rho = ReadFloatTex(dev, ctx, sim.FogTexture(), kN, 2, 0);
			const auto colW = ReadFloatTex(dev, ctx, sim.ColumnTexture(), kN, 4, 1);
			const auto colK = ReadFloatTex(dev, ctx, sim.ColumnTexture(), kN, 4, 3);

			bool   finite = true;
			float  outMaxV = 0.0f, outMaxK = 0.0f;
			double rhoSum = 0.0;
			int    rhoCnt = 0;
			float  cornerMaxRho = 0.0f;
			double wUnSup = 0.0, wSup = 0.0;
			int    nUnSup = 0, nSup = 0;

			for (int y = 0; y < kN; ++y) {
				for (int x = 0; x < kN; ++x) {
					const auto t = static_cast<std::size_t>(y * kN + x);
					if (!std::isfinite(vx[t]) || !std::isfinite(vy[t]) || !std::isfinite(rho[t]) || !std::isfinite(colW[t])) finite = false;
					if (x < 8 || x > 55 || y < 8 || y > 55) {
						outMaxV = std::max(outMaxV, std::hypot(vx[t], vy[t]));
						outMaxK = std::max(outMaxK, colK[t]);
					} else {
						rhoSum += rho[t];
						++rhoCnt;
						const bool isCorner = (x <= 10 || x >= 53 || x == 31 || x == 32) && (y <= 10 || y >= 53);
						if (isCorner) cornerMaxRho = std::max(cornerMaxRho, rho[t]);
						if (x >= 16 && x <= 24 && y >= 24 && y <= 40) { wUnSup += colW[t]; ++nUnSup; }
						if (x >= 45 && x <= 51 && y >= 24 && y <= 40) { wSup += colW[t]; ++nSup; }
					}
				}
			}
			const double meanRho = rhoCnt > 0 ? rhoSum / rhoCnt : 0.0;
			const double ratioCorner = meanRho > 1e-6 ? cornerMaxRho / meanRho : 99.0;
			const double mistRatio = (nUnSup > 0 && nSup > 0 && wUnSup > 1e-6) ? (wSup / nSup) / (wUnSup / nUnSup) : 0.0;
			gpu.Release();

			const bool ok = finite && outMaxV == 0.0f && outMaxK == 0.0f && ratioCorner <= 1.5 && mistRatio > 0.25 && mistRatio < 0.55;
			Check(ok, "indoor windsim: closed 64x64 room + doorway: finite, 0 outside, corner <= 1.5x mean, mistKeep scales W",
				std::format("steps {} ({:.0f} s), finite {}, outV {:.6f} outK {:.6f}, meanRho {:.3f} corner/mean {:.3f} (<=1.5), mistSup W ratio {:.3f} (~0.40)",
					soakSteps, static_cast<float>(soakSteps) * cb.time[0], finite, outMaxV, outMaxK, meanRho, ratioCorner, mistRatio));
		}

		// ---- Test C: IndoorLandReady lifecycle + ComputeGuard t10/t11 SRV restoration ----
		{
			auto gpu = buildRoom(false);
			sim.Reset(ctx);
			const bool readyAfterReset = sim.IndoorLandReady();
			WindShaders::SimCB cb{};
			cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = kCell; cb.grid[3] = static_cast<float>(kN);
			cb.time[0] = 1.0f / 30.0f;
			cb.pushHead[2] = 1.0f;
			sim.UpdateIndoorLand(ctx, cb, gpu.floorZSrv, gpu.metaSrv);
			const bool readyAfterUpload = sim.IndoorLandReady();

			// Bind sentinel SRVs to t10 and t11 before Step and verify ComputeGuard restores both
			ID3D11ShaderResourceView* sentinels[2]{ gpu.floorZSrv, gpu.metaSrv };
			ctx->CSSetShaderResources(10, 2, sentinels);
			sim.Step(ctx, cb, nullptr, 4, gpu.sideSrv);
			ID3D11ShaderResourceView* restored[2]{ nullptr, nullptr };
			ctx->CSGetShaderResources(10, 2, restored);
			const bool t10Ok = restored[0] == sentinels[0];
			const bool t11Ok = restored[1] == sentinels[1];
			if (restored[0]) restored[0]->Release();
			if (restored[1]) restored[1]->Release();
			ID3D11ShaderResourceView* nulls[2]{ nullptr, nullptr };
			ctx->CSSetShaderResources(10, 2, nulls);
			gpu.Release();

			Check(!readyAfterReset && readyAfterUpload && t10Ok && t11Ok,
				"indoor windsim: IndoorLandReady resets on Reset() and ComputeGuard restores t10/t11 SRVs",
				std::format("afterReset {}, afterUpload {}, t10Restored {}, t11Restored {}", readyAfterReset, readyAfterUpload, t10Ok, t11Ok));
		}

		sim.Release();
		ctx->Release();
		dev->Release();
	}

	void TestLightMask16()
	{
		// Build a 32x32 synthetic grid with 3 rooms:
		//   Room 0: x in [4, 15], y in [4, 27]
		//   Room 1: x in [16, 27], y in [4, 27] — separated by SideBits wall at x=15|16 with 1-texel doorway at y=16, connected via portal (0,1)
		//   Room 2: x in [16, 27], y in [22, 27] — NOT connected to Room 0 by portal (tests room candidate filter)
		constexpr int   kN = 32;
		constexpr float kTex = 16.0f;
		M::BuiltGrid    g;
		g.floorGen = 42;
		g.resolution = kN;
		g.originX = 0.0f;
		g.originY = 0.0f;
		g.texel = kTex;
		g.worldSize = kN * kTex;
		g.hasValidFloor = true;
		g.floorZ.assign(kN * kN, M::kInvalidFloorZ);
		g.sideBits.assign(kN * kN, 0u);
		g.texelRoom.assign(kN * kN, -1);
		auto adj = std::make_shared<std::vector<std::vector<int>>>(3);
		(*adj)[0] = { 1 };
		(*adj)[1] = { 0 };
		g.roomAdj = adj;
		auto at = [](int x, int y) { return static_cast<std::size_t>(y * kN + x); };

		for (int y = 4; y <= 27; ++y) {
			for (int x = 4; x <= 27; ++x) {
				const auto t = at(x, y);
				g.floorZ[t] = 50.0f;
				g.texelRoom[t] = (x <= 15) ? 0 : (y >= 22 ? 2 : 1);
				std::uint8_t b = 0;
				if (x == 4) b |= N::kSideW;
				if (x == 27) b |= N::kSideE;
				if (y == 4) b |= N::kSideS;
				if (y == 27) b |= N::kSideN;
				if (y != 16) {
					if (x == 15) b |= N::kSideE;
					if (x == 16) b |= N::kSideW;
				}
				g.sideBits[t] = b;
			}
		}

		// Light 0 inside Room 0 at (10, 16)
		M::LightQuery l0;
		l0.lightId = 0x1001u;
		l0.x = 10.5f * kTex; l0.y = 16.5f * kTex; l0.z = 90.0f; l0.radius = 200.0f;
		l0.rooms[0] = 0; l0.roomCount = 1;
		// Light 1: wall-mounted sconce 1 texel outside Room 0 west wall at (3, 10) -> must anchor at (4, 10)
		float gz1 = 0.0f;
		int   ax1 = -1, ay1 = -1;
		const bool anchorOk = M::FindLightAnchorTexel(g, 3.5f * kTex, 10.5f * kTex, 2, gz1, ax1, ay1);
		M::LightQuery l1;
		l1.lightId = 0x1002u;
		l1.x = 3.5f * kTex; l1.y = 10.5f * kTex; l1.z = 100.0f; l1.radius = 180.0f;
		l1.anchorX = ax1; l1.anchorY = ay1;
		l1.rooms[0] = 0; l1.roomCount = 1;

		M::LightMaskCache          cache;
		std::vector<std::uint16_t> r16;
		const bool up1 = cache.Update(g, { l0, l1 }, 1.0f, r16);
		const bool sameRoomVis = (r16[at(12, 16)] & 1u) != 0;
		const bool throughDoorVis = (r16[at(18, 16)] & 1u) != 0;
		const bool behindWallBlk = (r16[at(18, 8)] & 1u) == 0;
		const bool unconnectedRoomBlk = (r16[at(18, 24)] & 1u) == 0;
		const bool sconceVis = (r16[at(6, 10)] & 2u) != 0;

		// Repeat identical call -> 0 uploads
		const bool upSame = cache.Update(g, { l0, l1 }, 1.0f, r16);
		const auto missesBeforeSwap = cache.cacheMisses;
		// Swap slots [l1, l0] -> 0 cache misses, 2 hits, bit 0 and bit 1 swapped!
		const bool upSwap = cache.Update(g, { l1, l0 }, 1.0f, r16);
		const bool swapZeroMiss = (cache.cacheMisses == missesBeforeSwap);
		const bool swappedBits = (r16[at(12, 16)] & 2u) != 0 && (r16[at(6, 10)] & 1u) != 0;

		// Move l0 by 1 texel -> cache miss + recompute
		M::LightQuery l0Moved = l0;
		l0Moved.x += kTex;
		const auto missesBeforeMove = cache.cacheMisses;
		const bool upMove = cache.Update(g, { l1, l0Moved }, 1.0f, r16);
		const bool moveMiss = (cache.cacheMisses == missesBeforeMove + 1);

		const bool ok = anchorOk && ax1 == 4 && ay1 == 10 && up1 && sameRoomVis && throughDoorVis && behindWallBlk && unconnectedRoomBlk &&
		                sconceVis && !upSame && upSwap && swapZeroMiss && swappedBits && upMove && moveMiss;
		Check(ok, "indoor lightmask: room+SideBits dual block, 2-texel sconce anchor, 0-upload idle, slot-swap reuse, 1-texel move invalidation",
			std::format("anchor({},{}) vis same/door/wall/unconn={}/{}/{}/{} sconce {}, up1/same/swap/move={}/{}/{}/{}, swapZeroMiss {} moveMiss {}",
				ax1, ay1, sameRoomVis, throughDoorVis, behindWallBlk, unconnectedRoomBlk, sconceVis, up1, upSame, upSwap, upMove, swapZeroMiss, moveMiss));
	}

	void TestIndoorRaymarchOnWarp()
	{
		ID3D11Device*        dev = nullptr;
		ID3D11DeviceContext* ctx = nullptr;
		if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
			Check(false, "indoor raymarch: WARP device creation", "D3D11CreateDevice failed");
			return;
		}
		auto compile = [](const std::string& a_src, const char* a_profile) -> ID3DBlob* {
			const std::string key = ShaderCache::detail::Key(a_src, "main", a_profile);
			for (const char* dir : { "dist/SKSE/Plugins/GroundFogShaders", "../dist/SKSE/Plugins/GroundFogShaders", "../../dist/SKSE/Plugins/GroundFogShaders" }) {
				if (ID3DBlob* cached = ShaderCache::detail::DiskLoad(dir, key)) return cached;
			}
			ID3DBlob* code = nullptr;
			ID3DBlob* err = nullptr;
			const HRESULT hr = D3DCompile(a_src.data(), a_src.size(), "IndoorRayTest", nullptr, nullptr, "main", a_profile,
				D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &err);
			if (FAILED(hr) && err) std::printf("IndoorRayTest compile error: %s\n", static_cast<const char*>(err->GetBufferPointer()));
			if (err) err->Release();
			return SUCCEEDED(hr) ? code : nullptr;
		};
		const std::string vsSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kVS;
		const std::string marchSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kMarchPS;
		const std::string compSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kCompositePS;
		const std::string tempSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kTemporalPS;
		ID3DBlob* vsBlob = compile(vsSrc, "vs_5_0");
		ID3DBlob* mBlob = compile(marchSrc, "ps_5_0");
		ID3DBlob* cBlob = compile(compSrc, "ps_5_0");
		ID3DBlob* tBlob = compile(tempSrc, "ps_5_0");
		ID3D11VertexShader* vs = nullptr;
		ID3D11PixelShader*  marchPs = nullptr;
		ID3D11PixelShader*  compPs = nullptr;
		ID3D11PixelShader*  tempPs = nullptr;
		ID3D11Buffer*       cb = nullptr;
		ID3D11SamplerState* samp = nullptr;
		D3D11_BUFFER_DESC cbd{ sizeof(RaymarchShaders::RayCB), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
		D3D11_SAMPLER_DESC sd{};
		sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
		sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
		const bool shadersOk = vsBlob && mBlob && cBlob && tBlob &&
		                       SUCCEEDED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs)) &&
		                       SUCCEEDED(dev->CreatePixelShader(mBlob->GetBufferPointer(), mBlob->GetBufferSize(), nullptr, &marchPs)) &&
		                       SUCCEEDED(dev->CreatePixelShader(cBlob->GetBufferPointer(), cBlob->GetBufferSize(), nullptr, &compPs)) &&
		                       SUCCEEDED(dev->CreatePixelShader(tBlob->GetBufferPointer(), tBlob->GetBufferSize(), nullptr, &tempPs)) &&
		                       SUCCEEDED(dev->CreateBuffer(&cbd, nullptr, &cb)) && SUCCEEDED(dev->CreateSamplerState(&sd, &samp));
		if (vsBlob) vsBlob->Release();
		if (mBlob) mBlob->Release();
		if (cBlob) cBlob->Release();
		if (tBlob) tBlob->Release();
		if (!shadersOk) {
			Check(false, "indoor raymarch: shader compilation", "VS/MarchPS/CompositePS/TemporalPS failed");
			if (samp) samp->Release();
			if (cb) cb->Release();
			if (tempPs) tempPs->Release();
			if (compPs) compPs->Release();
			if (marchPs) marchPs->Release();
			if (vs) vs->Release();
			ctx->Release();
			dev->Release();
			return;
		}

		// 1x1 targets (depth, marchOut, compOut) + 4x4 columns + 4x4 lightMask
		auto mkTex = [&](UINT a_w, UINT a_h, DXGI_FORMAT a_fmt, UINT a_bind, const void* a_init, UINT a_pitch,
						 ID3D11Texture2D*& a_t, ID3D11ShaderResourceView*& a_srv, ID3D11RenderTargetView*& a_rtv) {
			D3D11_TEXTURE2D_DESC d{};
			d.Width = a_w; d.Height = a_h; d.MipLevels = d.ArraySize = 1; d.Format = a_fmt; d.SampleDesc.Count = 1;
			d.Usage = D3D11_USAGE_DEFAULT; d.BindFlags = a_bind;
			D3D11_SUBRESOURCE_DATA init{ a_init, a_pitch, 0 };
			if (FAILED(dev->CreateTexture2D(&d, a_init ? &init : nullptr, &a_t))) return false;
			if ((a_bind & D3D11_BIND_SHADER_RESOURCE) && FAILED(dev->CreateShaderResourceView(a_t, nullptr, &a_srv))) return false;
			if ((a_bind & D3D11_BIND_RENDER_TARGET) && FAILED(dev->CreateRenderTargetView(a_t, nullptr, &a_rtv))) return false;
			return true;
		};
		// Camera looking along +Y, near=10, far=1000, scene depth at y=500 -> d = (500*A + B)/500
		constexpr float kNear = 10.0f, kFar = 1000.0f;
		constexpr float kA = kFar / (kFar - kNear);
		constexpr float kB = -kNear * kFar / (kFar - kNear);
		const float     depthVal = (500.0f * kA + kB) / 500.0f;
		ID3D11Texture2D*          depthTex = nullptr, *marchTex = nullptr, *compTex = nullptr, *colTex = nullptr, *upTex = nullptr, *lmTex = nullptr;
		ID3D11ShaderResourceView* depthSrv = nullptr, *marchSrv = nullptr, *compSrv = nullptr, *colSrv = nullptr, *upSrv = nullptr, *lmSrv = nullptr;
		ID3D11RenderTargetView*   depthRtv = nullptr, *marchRtv = nullptr, *compRtv = nullptr, *colRtv = nullptr, *upRtv = nullptr, *lmRtv = nullptr;
		const float               zeroUp[4 * 4 * 2]{};
		mkTex(1, 1, DXGI_FORMAT_R32_FLOAT, D3D11_BIND_SHADER_RESOURCE, &depthVal, sizeof(float), depthTex, depthSrv, depthRtv);
		mkTex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, nullptr, 0, marchTex, marchSrv, marchRtv);
		mkTex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, nullptr, 0, compTex, compSrv, compRtv);
		mkTex(4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE, nullptr, 0, colTex, colSrv, colRtv);
		mkTex(4, 4, DXGI_FORMAT_R32G32_FLOAT, D3D11_BIND_SHADER_RESOURCE, zeroUp, 4 * 2 * sizeof(float), upTex, upSrv, upRtv);
		mkTex(4, 4, DXGI_FORMAT_R16_UINT, D3D11_BIND_SHADER_RESOURCE, nullptr, 0, lmTex, lmSrv, lmRtv);

		auto makeBaseCb = [&](float a_eyeX, float a_eyeY, float a_eyeZ) {
			RaymarchShaders::RayCB rc{};
			// InvViewProj for +Y look, +X right, +Z up
			rc.invViewProj[0] = 1.0f;
			rc.invViewProj[6] = 1.0f;
			rc.invViewProj[11] = 1.0f / kB;
			rc.invViewProj[13] = 1.0f;
			rc.invViewProj[15] = -kA / kB;
			rc.field[0] = -256.0f; rc.field[1] = -256.0f; rc.field[2] = 512.0f; rc.field[3] = 1.0f;
			rc.box[0] = -16.0f; rc.box[1] = 300.0f; rc.box[2] = 512.0f; rc.box[3] = 32.0f;
			rc.fog[0] = 0.8f; rc.fog[1] = 1.5f;
			rc.depth[0] = kA; rc.depth[1] = kB; rc.depth[2] = 1.0f; rc.depth[3] = 1.0f;
			rc.lowRes[0] = 1.0f; rc.lowRes[1] = 1.0f; rc.lowRes[2] = 1.0f;
			rc.posAdjust[0] = a_eyeX; rc.posAdjust[1] = a_eyeY; rc.posAdjust[2] = a_eyeZ;
			rc.distFog[0] = 1e6f; rc.distFog[1] = 2e6f; rc.distFog[2] = 1.0f; rc.distFog[3] = 0.0f;
			rc.body[0] = 2.0f;
			rc.fluff2[3] = 300.0f;
			return rc;
		};
		auto runPass = [&](const RaymarchShaders::RayCB& a_rc, std::array<float, 4>& a_marchOut, std::array<float, 4>& a_compOut) {
			ctx->UpdateSubresource(cb, 0, nullptr, &a_rc, 0, 0);
			const D3D11_VIEWPORT vp{ 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };
			ctx->RSSetViewports(1, &vp);
			ctx->IASetInputLayout(nullptr);
			ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
			ctx->VSSetShader(vs, nullptr, 0);
			ctx->PSSetConstantBuffers(0, 1, &cb);
			ctx->PSSetSamplers(0, 1, &samp);
			// Pass 1: March
			ctx->OMSetRenderTargets(1, &marchRtv, nullptr);
			ctx->PSSetShader(marchPs, nullptr, 0);
			ID3D11ShaderResourceView* mIn[2]{ depthSrv, colSrv };
			ctx->PSSetShaderResources(0, 2, mIn);
			ctx->PSSetShaderResources(4, 1, &upSrv);
			ctx->Draw(3, 0);
			ID3D11ShaderResourceView* noSrv[3]{};
			ctx->PSSetShaderResources(0, 3, noSrv);
			ctx->PSSetShaderResources(4, 1, noSrv);
			// Pass 2: Composite
			ctx->OMSetRenderTargets(1, &compRtv, nullptr);
			ctx->PSSetShader(compPs, nullptr, 0);
			ID3D11ShaderResourceView* cIn[3]{ depthSrv, colSrv, marchSrv };
			ctx->PSSetShaderResources(0, 3, cIn);
			ctx->PSSetShaderResources(4, 1, &upSrv);
			ctx->PSSetShaderResources(21, 1, &lmSrv);
			ctx->Draw(3, 0);
			ctx->PSSetShaderResources(0, 3, noSrv);
			ctx->PSSetShaderResources(4, 1, noSrv);
			ctx->PSSetShaderResources(21, 1, noSrv);
			ctx->OMSetRenderTargets(0, nullptr, nullptr);
			for (int c = 0; c < 4; ++c) {
				a_marchOut[c] = ReadFloatTex(dev, ctx, marchTex, 1, 4, c)[0];
				a_compOut[c] = ReadFloatTex(dev, ctx, compTex, 1, 4, c)[0];
			}
		};

		// Subtest 1: Point-Load boundary prevents floating ghost floor between two adjacent storeys (z=0 and z=200)
		{
			float cols[4 * 4 * 4]{};
			for (int y = 0; y < 4; ++y) {
				for (int x = 0; x < 4; ++x) {
					float* p = &cols[(y * 4 + x) * 4];
					p[0] = 50.0f; p[1] = 3.0f; p[2] = (x < 2 ? 0.0f : 200.0f); p[3] = 1.0f;
				}
			}
			ctx->UpdateSubresource(colTex, 0, nullptr, cols, 4 * 4 * sizeof(float), 0);
			// Shoot ray right along the x=0 border (u=0.5) at z=110 (mid-air gap between [0..50] and [200..250])
			auto rcOut = makeBaseCb(0.0f, -200.0f, 110.0f);
			rcOut.body[2] = 0.0f;   // outdoor bilinear
			auto rcIn = rcOut;
			rcIn.body[2] = 1.0f; rcIn.body[3] = 0.55f; rcIn.indoor[1] = 4.0f; rcIn.indoor[3] = 1.0f;   // indoor point Load
			std::array<float, 4> mOut{}, cOut{}, mIn{}, cIn{};
			runPass(rcOut, mOut, cOut);
			runPass(rcIn, mIn, cIn);
			Check(mOut[0] > 0.05f && mIn[0] == 0.0f,
				"indoor raymarch: point-loaded Columns eliminate bilinear ghost floor between adjacent storeys",
				std::format("outdoor bilinear ghost fog {:.4f} (>0.05), indoor point-Load fog {:.6f} (0.000000)", mOut[0], mIn[0]));
		}

		// Subtest 2: Dark-room darkAlphaCap (<= 10% black smoke), 300 ms fade linearity, and Style 1/3 linear->sRGB <= 2/255
		{
			auto srgbToLinear = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
			auto linearToSrgb = [](float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f; };
			float cols[4 * 4 * 4]{};
			for (int i = 0; i < 16; ++i) {
				cols[i * 4 + 0] = 100.0f; cols[i * 4 + 1] = 25.0f; cols[i * 4 + 2] = 0.0f; cols[i * 4 + 3] = 1.0f;
			}
			ctx->UpdateSubresource(colTex, 0, nullptr, cols, 4 * 4 * sizeof(float), 0);
			auto rc = makeBaseCb(0.0f, -200.0f, 10.0f);   // ray inside lower 10% of very dense layer
			rc.body[2] = 1.0f;
			rc.body[3] = IndoorPresets::kDarkAlphaFloor;  // 0.10 cap in dark room
			rc.indoor[1] = 4.0f;
			rc.indoor[3] = 1.0f;
			// Style 1: floorFloor = 0
			rc.indoor[0] = 0.0f;
			std::array<float, 4> m1{}, c1{}, mHalf{}, cHalf{}, m3{}, c3{};
			runPass(rc, m1, c1);
			// Half-way fade (150 ms -> indoorFade = 0.5) must produce ~0.05, not early-saturated 0.10 (GPT review #5)
			rc.indoor[3] = 0.5f;
			runPass(rc, mHalf, cHalf);
			rc.indoor[3] = 1.0f;
			// Style 3: linear working-space floorFloor = ToWorking(1.5/255) -> final sRGB on black bg <= 2/255
			rc.indoor[0] = srgbToLinear(IndoorPresets::ForStyle(3).floorFloorSrgb);
			runPass(rc, m3, c3);
			const float liftS3Srgb = linearToSrgb(c3[3] * c3[0]);
			const bool  ok = m1[0] <= 0.1001f && c1[3] <= 0.1001f && c1[0] == 0.0f &&
			                 std::fabs(mHalf[0] - 0.05f) < 0.005f &&
			                 m3[0] <= 0.1001f && c3[3] <= 0.1001f && liftS3Srgb <= (2.0f / 255.0f);
			Check(ok, "indoor raymarch: darkAlphaCap <= 0.10, linear 300ms fade, Style 1 (0/255) & Style 3 linear->sRGB <= 2/255",
				std::format("S1 a={:.4f} rgb={:.6f}, fade0.5 a={:.4f} (~0.05), S3 a={:.4f} sRGB={:.5f} (<= {:.5f})",
					c1[3], c1[0], mHalf[0], c3[3], liftS3Srgb, 2.0f / 255.0f));
		}

		// Subtest 3: Non-uniform LocalGlowFog t21 IndoorLightMask proves per-step (j=0..3) lookup, not single-point lookup
		{
			std::uint16_t maskAll[16];
			std::uint16_t maskSplit[16];
			for (int y = 0; y < 4; ++y) {
				for (int x = 0; x < 4; ++x) {
					maskAll[y * 4 + x] = 0x0001u;                  // bit 0 ON everywhere, bit 1 OFF everywhere
					maskSplit[y * 4 + x] = (y >= 2) ? 0x0001u : 0u; // bit 0 ON only in far half (y >= 0), blocked in near half (y < 0)
				}
			}
			auto rc = makeBaseCb(0.0f, -200.0f, 20.0f);
			rc.body[2] = 1.0f; rc.body[3] = 0.55f;
			rc.indoor[0] = 0.0f; rc.indoor[1] = 4.0f; rc.indoor[2] = 1.0f; rc.indoor[3] = 1.0f;
			rc.lightInfo[0] = 2.0f; rc.lightInfo[1] = 1.0f; rc.lightInfo[2] = 1.0f; rc.lightInfo[3] = 0.0f;
			// Light 0 (red) and Light 1 (green) placed at world y = 0 (midway along ray spanning [-200, +300])
			rc.lightPos[0][0] = 0.0f; rc.lightPos[0][1] = 200.0f; rc.lightPos[0][2] = 10.0f; rc.lightPos[0][3] = 250.0f;
			rc.lightCol[0][0] = 4.0f; rc.lightCol[0][1] = 0.0f;   rc.lightCol[0][2] = 0.0f;  rc.lightCol[0][3] = 0.0f;
			rc.lightPos[1][0] = 0.0f; rc.lightPos[1][1] = 200.0f; rc.lightPos[1][2] = 10.0f; rc.lightPos[1][3] = 250.0f;
			rc.lightCol[1][0] = 0.0f; rc.lightCol[1][1] = 4.0f;   rc.lightCol[1][2] = 0.0f;  rc.lightCol[1][3] = 0.0f;
			ctx->UpdateSubresource(lmTex, 0, nullptr, maskAll, 4 * sizeof(std::uint16_t), 0);
			std::array<float, 4> mAll{}, cAll{}, mSp{}, cSp{};
			runPass(rc, mAll, cAll);
			ctx->UpdateSubresource(lmTex, 0, nullptr, maskSplit, 4 * sizeof(std::uint16_t), 0);
			runPass(rc, mSp, cSp);
			Check(cAll[0] > 0.05f && cAll[1] == 0.0f && cSp[0] > 0.01f && cSp[0] < cAll[0] * 0.85f && cSp[1] == 0.0f,
				"indoor raymarch: LocalGlowFog t21 non-uniform mask blocks per-step (partial ray < full ray, blocked bit = 0.000)",
				std::format("all R={:.3f} G={:.6f}, splitFarOnly R={:.3f} (< {:.3f}) G={:.6f}", cAll[0], cAll[1], cSp[0], cAll[0] * 0.85f, cSp[1]));
		}

		// Subtest 4: kTemporalPS enforces indoor darkAlphaCap even when history held 0.55 and TemporalClamp = 0 (GPT review #2)
		{
			ID3D11Texture2D*          histTex = nullptr, *tempOutTex = nullptr;
			ID3D11ShaderResourceView* histSrv = nullptr, *tempOutSrv = nullptr;
			ID3D11RenderTargetView*   histRtv = nullptr, *tempOutRtv = nullptr;
			const float               histInit[4]{ 0.55f, 0.5f, 250.0f, 500.0f };
			const float               curInit[4]{ 0.10f, 0.5f, 250.0f, 500.0f };
			mkTex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE, histInit, 4 * sizeof(float), histTex, histSrv, histRtv);
			mkTex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_RENDER_TARGET, nullptr, 0, tempOutTex, tempOutSrv, tempOutRtv);
			ctx->UpdateSubresource(marchTex, 0, nullptr, curInit, 4 * sizeof(float), 0);
			auto rc = makeBaseCb(0.0f, -200.0f, 20.0f);
			// prevViewProj = inverse of InvViewProj (+Y look: clip = (x, z, y*A + B, y))
			rc.prevViewProj[0] = 1.0f;
			rc.prevViewProj[6] = kA;
			rc.prevViewProj[7] = 1.0f;
			rc.prevViewProj[9] = 1.0f;
			rc.prevViewProj[14] = kB;
			rc.prevPos[3] = 1.0f;
			rc.temporal[0] = 0.1f; rc.temporal[1] = 0.1f; rc.temporal[2] = 0.0f;   // TemporalClamp = 0
			rc.body[2] = 1.0f; rc.body[3] = IndoorPresets::kDarkAlphaFloor;        // cap = 0.10
			rc.indoor[1] = 4.0f; rc.indoor[3] = 1.0f;
			ctx->UpdateSubresource(cb, 0, nullptr, &rc, 0, 0);
			const D3D11_VIEWPORT vp{ 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };
			ctx->RSSetViewports(1, &vp);
			ctx->OMSetRenderTargets(1, &tempOutRtv, nullptr);
			ctx->VSSetShader(vs, nullptr, 0);
			ctx->PSSetShader(tempPs, nullptr, 0);
			ctx->PSSetConstantBuffers(0, 1, &cb);
			ctx->PSSetShaderResources(0, 1, &depthSrv);
			ID3D11ShaderResourceView* tIn[2]{ marchSrv, histSrv };
			ctx->PSSetShaderResources(2, 2, tIn);
			ctx->Draw(3, 0);
			ID3D11ShaderResourceView* noSrv[4]{};
			ctx->PSSetShaderResources(0, 4, noSrv);
			ctx->OMSetRenderTargets(0, nullptr, nullptr);
			const float tempAlpha = ReadFloatTex(dev, ctx, tempOutTex, 1, 4, 0)[0];
			if (histSrv) histSrv->Release();
			if (histTex) histTex->Release();
			if (tempOutRtv) tempOutRtv->Release();
			if (tempOutTex) tempOutTex->Release();
			Check(tempAlpha <= 0.1001f && tempAlpha >= 0.09f,
				"indoor raymarch: kTemporalPS enforces indoor darkAlphaCap (<= 0.10) even with 0.55 history and TemporalClamp=0",
				std::format("temporal alpha {:.4f} (would be 0.5050 uncapped)", tempAlpha));
		}

		// Subtest 5-8: Revised candidate B' (t23 IndoorSideBits wall- & height-aware 2x2 interpolation, soft LightMask,
		// H/UpperCols/ReliefCols preservation, water-jump guard, diagonal 2-hop block, t23 fallback, kGlowPS & kProbeCS)
		{
			const std::string glowSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kGlowPS;
			const std::string probeSrc = std::string(RaymarchShaders::kCommon) + RaymarchShaders::kProbeCS;
			ID3DBlob* gBlob = compile(glowSrc, "ps_5_0");
			ID3DBlob* pBlob = compile(probeSrc, "cs_5_0");
			ID3D11PixelShader*   glowPs = nullptr;
			ID3D11ComputeShader* probeCs = nullptr;
			const bool extraOk = gBlob && pBlob &&
			                     SUCCEEDED(dev->CreatePixelShader(gBlob->GetBufferPointer(), gBlob->GetBufferSize(), nullptr, &glowPs)) &&
			                     SUCCEEDED(dev->CreateComputeShader(pBlob->GetBufferPointer(), pBlob->GetBufferSize(), nullptr, &probeCs));
			if (gBlob) gBlob->Release();
			if (pBlob) pBlob->Release();

			constexpr int   kN = 8;
			constexpr float kTex = 16.0f;
			constexpr float kWorld = kN * kTex;   // 128u field -> exact 16-unit texels
			const float     zeroUp8[kN * kN * 2]{};
			const float     oneRel8[kN * kN]{};
			ID3D11Texture2D*          col8 = nullptr, *up8 = nullptr, *lm8 = nullptr, *sb8 = nullptr, *rel8 = nullptr;
			ID3D11ShaderResourceView* col8Srv = nullptr, *up8Srv = nullptr, *lm8Srv = nullptr, *sb8Srv = nullptr, *rel8Srv = nullptr;
			ID3D11RenderTargetView*   dumRtv = nullptr;
			mkTex(kN, kN, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE, nullptr, 0, col8, col8Srv, dumRtv);
			mkTex(kN, kN, DXGI_FORMAT_R32G32_FLOAT, D3D11_BIND_SHADER_RESOURCE, zeroUp8, kN * 2 * sizeof(float), up8, up8Srv, dumRtv);
			mkTex(kN, kN, DXGI_FORMAT_R16_UINT, D3D11_BIND_SHADER_RESOURCE, nullptr, 0, lm8, lm8Srv, dumRtv);
			mkTex(kN, kN, DXGI_FORMAT_R8_UINT, D3D11_BIND_SHADER_RESOURCE, nullptr, 0, sb8, sb8Srv, dumRtv);
			mkTex(kN, kN, DXGI_FORMAT_R32_FLOAT, D3D11_BIND_SHADER_RESOURCE, oneRel8, kN * sizeof(float), rel8, rel8Srv, dumRtv);

			ID3D11Texture2D*          glowTex = nullptr;
			ID3D11ShaderResourceView* glowSrv = nullptr;
			ID3D11RenderTargetView*   glowRtv = nullptr;
			mkTex(1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, nullptr, 0, glowTex, glowSrv, glowRtv);

			// Short ray [y=0 .. y=32] looking +Y at fixed x=eyeX, z=eyeZ so every march/glow sample stays on constant world X
			const float depthShort = (32.0f * kA + kB) / 32.0f;
			ID3D11Texture2D*          depthShortTex = nullptr;
			ID3D11ShaderResourceView* depthShortSrv = nullptr;
			mkTex(1, 1, DXGI_FORMAT_R32_FLOAT, D3D11_BIND_SHADER_RESOURCE, &depthShort, sizeof(float), depthShortTex, depthShortSrv, dumRtv);

			auto make8Cb = [&](float a_eyeX, float a_eyeY, float a_eyeZ, bool a_sideBitsOn) {
				auto rc = makeBaseCb(a_eyeX, a_eyeY, a_eyeZ);
				rc.field[0] = 0.0f; rc.field[1] = 0.0f; rc.field[2] = kWorld; rc.field[3] = 1.0f;
				rc.box[0] = -32.0f; rc.box[1] = 600.0f; rc.box[2] = 64.0f; rc.box[3] = 24.0f;
				rc.fog[0] = 0.5f; rc.fog[1] = 1.0f;
				rc.colorLow[0] = 1.0f; rc.colorLow[1] = 1.0f; rc.colorLow[2] = 1.0f;
				rc.colorHigh[0] = 1.0f; rc.colorHigh[1] = 1.0f; rc.colorHigh[2] = 1.0f;
				rc.body[2] = 1.0f; rc.body[3] = 0.95f;
				rc.indoor[0] = 0.0f; rc.indoor[1] = static_cast<float>(kN); rc.indoor[2] = 0.0f; rc.indoor[3] = 1.0f;
				rc.stereo[1] = a_sideBitsOn ? 1.0f : 0.0f;
				return rc;
			};
			auto run8 = [&](const RaymarchShaders::RayCB& a_rc, bool a_bindSb, std::array<float, 4>& a_mOut, std::array<float, 4>& a_cOut,
							std::array<float, 4>* a_gOut = nullptr) {
				ctx->UpdateSubresource(cb, 0, nullptr, &a_rc, 0, 0);
				const D3D11_VIEWPORT vp{ 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f };
				ctx->RSSetViewports(1, &vp);
				ctx->IASetInputLayout(nullptr);
				ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
				ctx->VSSetShader(vs, nullptr, 0);
				ctx->PSSetConstantBuffers(0, 1, &cb);
				ctx->PSSetSamplers(0, 1, &samp);
				ID3D11ShaderResourceView* sbBind = a_bindSb ? sb8Srv : nullptr;
				ctx->PSSetShaderResources(23, 1, &sbBind);
				// Pass 1: March
				ctx->OMSetRenderTargets(1, &marchRtv, nullptr);
				ctx->PSSetShader(marchPs, nullptr, 0);
				ID3D11ShaderResourceView* mIn[2]{ depthShortSrv, col8Srv };
				ctx->PSSetShaderResources(0, 2, mIn);
				ctx->PSSetShaderResources(4, 1, &up8Srv);
				ctx->Draw(3, 0);
				ID3D11ShaderResourceView* noSrv[3]{};
				ctx->PSSetShaderResources(0, 3, noSrv);
				ctx->PSSetShaderResources(4, 1, noSrv);
				// Optional half-res Glow pass (kGlowPS)
				if (a_gOut && glowPs) {
					ctx->OMSetRenderTargets(1, &glowRtv, nullptr);
					ctx->PSSetShader(glowPs, nullptr, 0);
					ID3D11ShaderResourceView* gIn[3]{ depthShortSrv, col8Srv, marchSrv };
					ctx->PSSetShaderResources(0, 3, gIn);
					ctx->PSSetShaderResources(4, 1, &up8Srv);
					ctx->PSSetShaderResources(21, 1, &lm8Srv);
					ctx->Draw(3, 0);
					ctx->PSSetShaderResources(0, 3, noSrv);
					ctx->PSSetShaderResources(4, 1, noSrv);
					ctx->PSSetShaderResources(21, 1, noSrv);
					for (int c = 0; c < 4; ++c) (*a_gOut)[c] = ReadFloatTex(dev, ctx, glowTex, 1, 4, c)[0];
				}
				// Pass 2: Composite
				ctx->OMSetRenderTargets(1, &compRtv, nullptr);
				ctx->PSSetShader(compPs, nullptr, 0);
				ID3D11ShaderResourceView* cIn[3]{ depthShortSrv, col8Srv, marchSrv };
				ctx->PSSetShaderResources(0, 3, cIn);
				ctx->PSSetShaderResources(4, 1, &up8Srv);
				ctx->PSSetShaderResources(7, 1, &rel8Srv);
				ctx->PSSetShaderResources(21, 1, &lm8Srv);
				ctx->Draw(3, 0);
				ctx->PSSetShaderResources(0, 3, noSrv);
				ctx->PSSetShaderResources(4, 1, noSrv);
				ctx->PSSetShaderResources(7, 1, noSrv);
				ctx->PSSetShaderResources(21, 1, noSrv);
				ctx->PSSetShaderResources(23, 1, noSrv);
				ctx->OMSetRenderTargets(0, nullptr, nullptr);
				for (int c = 0; c < 4; ++c) {
					a_mOut[c] = ReadFloatTex(dev, ctx, marchTex, 1, 4, c)[0];
					a_cOut[c] = ReadFloatTex(dev, ctx, compTex, 1, 4, c)[0];
				}
			};

			// Subtest 5: 16u grid zero-thickness SideBits partition wall -> 0.000000 fog, light & openness leak across wall
			{
				float         cols[kN * kN * 4]{};
				float         rel[kN * kN]{};
				std::uint8_t  sb[kN * kN]{};
				std::uint16_t lm[kN * kN]{};
				for (int y = 0; y < kN; ++y) {
					for (int x = 0; x < kN; ++x) {
						const int idx = y * kN + x;
						cols[idx * 4 + 0] = 80.0f;
						cols[idx * 4 + 1] = (x < 4) ? 4.0f : 0.0f;   // Room A foggy, Room B clear
						cols[idx * 4 + 2] = 0.0f;
						cols[idx * 4 + 3] = 1.0f;
						rel[idx] = (x < 4) ? 1.0f : 0.0f;
						if (x == 3) sb[idx] = N::kSideE;
						if (x == 4) sb[idx] = N::kSideW;
						lm[idx] = (x < 4) ? 0x0001u : 0u;
					}
				}
				ctx->UpdateSubresource(col8, 0, nullptr, cols, kN * 4 * sizeof(float), 0);
				ctx->UpdateSubresource(up8, 0, nullptr, zeroUp8, kN * 2 * sizeof(float), 0);
				ctx->UpdateSubresource(rel8, 0, nullptr, rel, kN * sizeof(float), 0);
				ctx->UpdateSubresource(sb8, 0, nullptr, sb, kN * sizeof(std::uint8_t), 0);
				ctx->UpdateSubresource(lm8, 0, nullptr, lm, kN * sizeof(std::uint16_t), 0);
				// Stand 2.4u inside Room B (x = 4*16 + 2.4 = 66.4): 0-light fog leak must be 0.000000
				auto rc0 = make8Cb(66.4f, 32.0f, 16.0f, true);
				std::array<float, 4> mB0{}, cB0{};
				run8(rc0, true, mB0, cB0);
				// Now make Room B foggy too, put red light in Room A (bit 0 = 1 in A, 0 in B), check Room B R == 0 (full & half-res Glow) + openness
				for (int y = 0; y < kN; ++y) {
					for (int x = 4; x < kN; ++x) cols[(y * kN + x) * 4 + 1] = 4.0f;
				}
				ctx->UpdateSubresource(col8, 0, nullptr, cols, kN * 4 * sizeof(float), 0);
				auto rcL = make8Cb(66.4f, 32.0f, 16.0f, true);
				rcL.indoor[2] = 1.0f;
				rcL.lightInfo[0] = 1.0f; rcL.lightInfo[1] = 1.0f; rcL.lightInfo[2] = 1.0f; rcL.lightInfo[3] = 0.0f;
				rcL.lightPos[0][0] = 48.0f - rcL.posAdjust[0]; rcL.lightPos[0][1] = 48.0f - rcL.posAdjust[1];
				rcL.lightPos[0][2] = 20.0f - rcL.posAdjust[2]; rcL.lightPos[0][3] = 200.0f;
				rcL.lightCol[0][0] = 6.0f; rcL.lightCol[0][1] = 0.0f; rcL.lightCol[0][2] = 0.0f; rcL.lightCol[0][3] = 0.0f;
				rcL.colorLow[0] = 0.0f; rcL.colorLow[1] = 0.0f; rcL.colorLow[2] = 1.0f;   // pure blue ambient -> red channel isolates light leak
				rcL.colorHigh[0] = 0.0f; rcL.colorHigh[1] = 0.0f; rcL.colorHigh[2] = 1.0f;
				std::array<float, 4> mBL{}, cBL{}, gBL{};
				run8(rcL, true, mBL, cBL, &gBL);
				// Compare against Room B interior (x = 96, rel = 0.0): blue ambient must match (no openness=1.0 bleed from Room A)
				auto rcBfar = rcL;
				rcBfar.posAdjust[0] = 96.0f;
				rcBfar.lightPos[0][0] = 48.0f - rcBfar.posAdjust[0];
				std::array<float, 4> mBF{}, cBF{};
				run8(rcBfar, true, mBF, cBF);
				const bool ok = extraOk && mB0[0] == 0.0f && mBL[0] > 0.05f && cBL[0] == 0.0f && gBL[0] == 0.0f &&
				                std::fabs(cBL[2] - cBF[2]) < 1e-4f;
				Check(ok, "indoor smooth B': 16u zero-thickness SideBits wall blocks fog, full/half-res light & openness leak (0.000000)",
					std::format("fogLeak={:.6f}, lightLeakFull={:.6f}, lightLeakGlowPS={:.6f}, ambNear/Far={:.4f}/{:.4f}",
						mB0[0], cBL[0], gBL[0], cBL[2], cBF[2]));
			}

			// Subtest 6: Invalid gap (z=0 / invalid / z=200), diagonal 2-hop block, water-jump guard (0 vs 512.5 with open SideBits), and t23 fallback
			{
				// 6a: z=0 / invalid / z=200 at z=110 across the invalid strip (x=48..64 -> texel 3 invalid)
				float        cols[kN * kN * 4]{};
				std::uint8_t sb[kN * kN]{};
				for (int y = 0; y < kN; ++y) {
					for (int x = 0; x < kN; ++x) {
						const int idx = y * kN + x;
						if (x < 3) { cols[idx * 4 + 0] = 50.0f; cols[idx * 4 + 1] = 3.0f; cols[idx * 4 + 2] = 0.0f; cols[idx * 4 + 3] = 1.0f; }
						else if (x > 3) { cols[idx * 4 + 0] = 50.0f; cols[idx * 4 + 1] = 3.0f; cols[idx * 4 + 2] = 200.0f; cols[idx * 4 + 3] = 1.0f; }
					}
				}
				ctx->UpdateSubresource(col8, 0, nullptr, cols, kN * 4 * sizeof(float), 0);
				ctx->UpdateSubresource(sb8, 0, nullptr, sb, kN * sizeof(std::uint8_t), 0);
				std::array<float, 4> mG1{}, cG1{}, mG2{}, cG2{};
				run8(make8Cb(52.0f, 32.0f, 110.0f, true), true, mG1, cG1);   // invalid strip near z=0 side
				run8(make8Cb(60.0f, 32.0f, 110.0f, true), true, mG2, cG2);   // invalid strip near z=200 side
				// 6b: Water-jump counterexample (SideBits all 0 open, floorZ jumps 0 -> 512.5 across x=3|4): z=250 ghost must be 0
				std::memset(cols, 0, sizeof(cols));
				for (int y = 0; y < kN; ++y) {
					for (int x = 0; x < kN; ++x) {
						const int idx = y * kN + x;
						cols[idx * 4 + 0] = 50.0f; cols[idx * 4 + 1] = 3.0f;
						cols[idx * 4 + 2] = (x < 4) ? 0.0f : 512.5f;
						cols[idx * 4 + 3] = 1.0f;
					}
				}
				ctx->UpdateSubresource(col8, 0, nullptr, cols, kN * 4 * sizeof(float), 0);
				std::array<float, 4> mW{}, cW{}, mFb{}, cFb{};
				run8(make8Cb(64.0f, 32.0f, 250.0f, true), true, mW, cW);
				// 6c: t23 unbound safety fallback (Stereo.y = 0, t23 = nullptr) must still produce 0.000000 ghost
				run8(make8Cb(64.0f, 32.0f, 250.0f, false), false, mFb, cFb);
				// 6d: Diagonal 2-hop block: (3,3) valid foggy+lit, (4,4) valid clear, (4,3) & (3,4) invalid -> no diagonal leak at (4.1, 4.1)
				std::memset(cols, 0, sizeof(cols));
				std::uint16_t lmDiag[kN * kN]{};
				for (int y = 0; y < kN; ++y) {
					for (int x = 0; x < kN; ++x) {
						const int idx = y * kN + x;
						if (x <= 3 && y <= 3) {
							cols[idx * 4 + 0] = 80.0f; cols[idx * 4 + 1] = 4.0f; cols[idx * 4 + 2] = 0.0f; cols[idx * 4 + 3] = 1.0f;
							lmDiag[idx] = 0x0001u;
						} else if (x >= 4 && y >= 4) {
							cols[idx * 4 + 0] = 80.0f; cols[idx * 4 + 1] = 0.0f; cols[idx * 4 + 2] = 0.0f; cols[idx * 4 + 3] = 1.0f;
						}
					}
				}
				ctx->UpdateSubresource(col8, 0, nullptr, cols, kN * 4 * sizeof(float), 0);
				ctx->UpdateSubresource(lm8, 0, nullptr, lmDiag, kN * sizeof(std::uint16_t), 0);
				auto rcD = make8Cb(65.5f, 65.5f, 16.0f, true);   // inside texel (4,4), corner (3,3) is diagonally opposite across invalid (4,3)/(3,4)
				std::array<float, 4> mD{}, cD{};
				run8(rcD, true, mD, cD);
				// 6e: Ray crossing a 2-texel invalid navmesh gap (kWorld=64 -> 8u texels; y=3,4 invalid [24..40], rel=0; y<=2 and y>=5 valid, rel=1):
				// ray [16..48] has meanDist ~16 -> pm.y ~32 where all 4 corners (y=3,4) are invalid (tap.wFloor == 0).
				// CompositeOut must bracket valid floor along the ray instead of snapping to 0.5x dark ring.
				float         relGap[kN * kN]{};
				std::uint16_t zeroLmGap[kN * kN]{};
				std::memset(cols, 0, sizeof(cols));
				for (int y = 0; y < kN; ++y) {
					for (int x = 0; x < kN; ++x) {
						const int idx = y * kN + x;
						if (y <= 2 || y >= 5) {
							cols[idx * 4 + 0] = 80.0f; cols[idx * 4 + 1] = 2.0f; cols[idx * 4 + 2] = 0.0f; cols[idx * 4 + 3] = 1.0f;
							relGap[idx] = 1.0f;
						}
					}
				}
				ctx->UpdateSubresource(col8, 0, nullptr, cols, kN * 4 * sizeof(float), 0);
				ctx->UpdateSubresource(rel8, 0, nullptr, relGap, kN * sizeof(float), 0);
				ctx->UpdateSubresource(lm8, 0, nullptr, zeroLmGap, kN * sizeof(std::uint16_t), 0);
				auto rcGap = make8Cb(32.0f, 16.0f, 20.0f, true);
				rcGap.field[2] = 64.0f;   // 8u texels so ray [16..48] spans both valid sides + 16u invalid gap [24..40]
				std::array<float, 4> mGap{}, cGap{};
				run8(rcGap, true, mGap, cGap);
				const bool gapOk = mGap[0] > 0.05f && mGap[2] > 12.0f && mGap[2] < 20.0f && cGap[0] > 0.95f;
				const bool ok = mG1[0] == 0.0f && mG2[0] == 0.0f && mW[0] == 0.0f && mFb[0] == 0.0f && mD[0] == 0.0f && gapOk;
				Check(ok, "indoor smooth B': invalid gap, open-SideBits water jump (0/512.5), diagonal 2-hop block, t23-off fallback, and ReliefCols hole-bracket",
					std::format("gap={:.6f}/{:.6f}, waterJump={:.6f}, t23Fallback={:.6f}, diag2hop={:.6f}, holeMeanDist={:.1f} holeColor={:.3f}",
						mG1[0], mG2[0], mW[0], mFb[0], mD[0], mGap[2], cGap[0]));

				// 6f: asymmetric wall-side hole (near side y<=2 rel = 0.1, far side y>=5 rel = 0.3, gap y=3,4 rel = 0): pm lands in
				// the hole, so bracketing BOTH sides along the ray must average to open ~0.2 -> shade lerp(0.50, 1.0, 0.2) = 0.60
				// of 6e's colour (single-side would read 0.55 or 0.65; snapping to 1.0 would read 1.00).
				float relWall[kN * kN]{};
				for (int y = 0; y < kN; ++y) {
					const float r = (y <= 2) ? 0.1f : ((y >= 5) ? 0.3f : 0.0f);
					for (int x = 0; x < kN; ++x) relWall[y * kN + x] = r;
				}
				ctx->UpdateSubresource(rel8, 0, nullptr, relWall, kN * sizeof(float), 0);
				std::array<float, 4> mGapLow{}, cGapLow{};
				run8(rcGap, true, mGapLow, cGapLow);
				const float lowRatio = cGap[0] > 1e-6f ? cGapLow[0] / cGap[0] : 0.0f;
				const bool  lowOk = mGapLow[2] > 12.0f && mGapLow[2] < 20.0f && cGapLow[0] > 0.54f && cGapLow[0] < 0.66f &&
				                   lowRatio > 0.57f && lowRatio < 0.63f;
				Check(lowOk, "indoor edge glow 6f: asymmetric wall-side hole brackets both sides (~0.60 shade, neither single-side nor 1.0)",
					std::format("holeMeanDist={:.1f} holeColor={:.4f} (6e {:.4f}, ratio {:.4f}, expect ~0.60)", mGapLow[2], cGapLow[0], cGap[0], lowRatio));

				// 6g: Style 2 room-wide lift (IndoorP.x = -0.9) with dark fog colour 0.3 is shaded by openness: at open ~0.2 the
				// base colour is 0.3 * 0.60 = 0.18 and shaded lift is 0.9 * 0.60 = 0.54 (proves exact shaded lift, not unshaded 0.9
				// and not zeroed lift 0.18). At open = 1.0 (6e's rel = 1 ground) the lift still raises 0.3 to 0.9 as before.
				auto rcLift = rcGap;
				rcLift.indoor[0] = -0.9f;
				rcLift.colorLow[0] = 0.3f; rcLift.colorLow[1] = 0.3f; rcLift.colorLow[2] = 0.3f;
				rcLift.colorHigh[0] = 0.3f; rcLift.colorHigh[1] = 0.3f; rcLift.colorHigh[2] = 0.3f;
				std::array<float, 4> mLiftLow{}, cLiftLow{};
				run8(rcLift, true, mLiftLow, cLiftLow);
				ctx->UpdateSubresource(rel8, 0, nullptr, relGap, kN * sizeof(float), 0);
				std::array<float, 4> mLiftOpen{}, cLiftOpen{};
				run8(rcLift, true, mLiftOpen, cLiftOpen);
				const bool liftOk = std::fabs(cLiftLow[0] - 0.54f) < 0.03f && std::fabs(cLiftOpen[0] - 0.9f) < 0.02f;
				Check(liftOk, "indoor edge glow 6g: Style 2 lift shaded by openness (wall-side hole 0.54, open floor 0.90)",
					std::format("liftHole={:.4f} (expect ~0.54), liftOpen={:.4f} (expect 0.90)", cLiftLow[0], cLiftOpen[0]));
			}

			// Subtest 7: Smoothness & monotonicity across invalid floor edge and shadow boundary + H/UpperCols preservation
			{
				float         cols[kN * kN * 4]{};
				float         up[kN * kN * 2]{};
				float         rel[kN * kN]{};
				std::uint8_t  sb[kN * kN]{};
				std::uint16_t lm[kN * kN]{};
				for (int y = 0; y < kN; ++y) {
					for (int x = 0; x < kN; ++x) {
						const int idx = y * kN + x;
						if (x >= 4) {
							cols[idx * 4 + 0] = 80.0f; cols[idx * 4 + 1] = 3.0f; cols[idx * 4 + 2] = 0.0f; cols[idx * 4 + 3] = 1.0f;
							up[idx * 2 + 0] = 300.0f;  up[idx * 2 + 1] = 0.8f;
							rel[idx] = 1.0f;
						}
					}
				}
				ctx->UpdateSubresource(col8, 0, nullptr, cols, kN * 4 * sizeof(float), 0);
				// Isolate low-layer H preservation with UpperCols=0 (Codex round-2 #1: prevents upper haze masking flattened low H)
				ctx->UpdateSubresource(up8, 0, nullptr, zeroUp8, kN * 2 * sizeof(float), 0);
				ctx->UpdateSubresource(rel8, 0, nullptr, rel, kN * sizeof(float), 0);
				ctx->UpdateSubresource(sb8, 0, nullptr, sb, kN * sizeof(std::uint8_t), 0);
				// Sweep x across edge between invalid x=3 (centre 56) and valid x=4 (centre 72) at z=60 (0.75 * H):
				// proves BOTH monotonic smooth fade AND H preservation (if H flattened to q*H=40 at x=64, z=60 would read 0!).
				std::array<float, 4> mA{}, cA{}, mB{}, cB{}, mC{}, cC{}, mPt{}, cPt{}, mUp{}, cUp{};
				run8(make8Cb(60.0f, 32.0f, 60.0f, true), true, mA, cA);    // q = 0.25 (smooth B')
				run8(make8Cb(64.0f, 32.0f, 60.0f, true), true, mB, cB);    // q = 0.50 (border!)
				run8(make8Cb(72.0f, 32.0f, 60.0f, true), true, mC, cC);    // q = 1.00 (inside)
				run8(make8Cb(60.0f, 32.0f, 60.0f, false), false, mPt, cPt);   // legacy point-Load at x=60 (invalid texel -> 0.0000)
				// Separate UpperCols check at z=150 (above low H=80, inside upper H=300 at q=0.50)
				ctx->UpdateSubresource(up8, 0, nullptr, up, kN * 2 * sizeof(float), 0);
				auto rcUpOn = make8Cb(64.0f, 32.0f, 150.0f, true);
				rcUpOn.stereo[2] = 1.0f;
				run8(rcUpOn, true, mUp, cUp);
				std::array<float, 4> mUpOff{}, cUpOff{};
				auto rcUpOff = make8Cb(64.0f, 32.0f, 150.0f, true);
				rcUpOff.stereo[2] = 0.0f;
				run8(rcUpOff, true, mUpOff, cUpOff);
				// Subtest 8 (Codex round-2 #2): Dispatch kProbeCS with CS t23 bound and verify ProbeOut matches PS at x=64 (q=0.5)
				bool probeMatch = false;
				float probeQ = -1.0f, probeH = -1.0f, probeFog = -1.0f;
				if (probeCs) {
					ctx->UpdateSubresource(up8, 0, nullptr, zeroUp8, kN * 2 * sizeof(float), 0);
					constexpr UINT kProbeElems = RaymarchShaders::kProbeCols * RaymarchShaders::kProbeRows * RaymarchShaders::kProbeSlots + RaymarchShaders::kProbeExtra;
					D3D11_BUFFER_DESC pbd{ kProbeElems * 16u, D3D11_USAGE_DEFAULT, D3D11_BIND_UNORDERED_ACCESS, 0, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 16u };
					D3D11_BUFFER_DESC sbd{ kProbeElems * 16u, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0 };
					D3D11_BUFFER_DESC cbdP{ 16u, D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
					const float       phase0[4]{ 0.0f, 0.0f, 0.0f, 0.0f };
					D3D11_SUBRESOURCE_DATA pInit{ phase0, 16u, 0 };
					ID3D11Buffer*             pBuf = nullptr, *pStg = nullptr, *pCb = nullptr;
					ID3D11UnorderedAccessView* pUav = nullptr;
					if (SUCCEEDED(dev->CreateBuffer(&pbd, nullptr, &pBuf)) &&
						SUCCEEDED(dev->CreateBuffer(&sbd, nullptr, &pStg)) &&
						SUCCEEDED(dev->CreateBuffer(&cbdP, &pInit, &pCb)) &&
						SUCCEEDED(dev->CreateUnorderedAccessView(pBuf, nullptr, &pUav))) {
						auto rcP = make8Cb(64.0f, 32.0f, 60.0f, true);
						ctx->UpdateSubresource(cb, 0, nullptr, &rcP, 0, 0);
						ID3D11Buffer* cbs[2]{ cb, pCb };
						ID3D11ShaderResourceView* srvs[8]{ depthShortSrv, col8Srv, marchSrv, compSrv, up8Srv, nullptr, nullptr, rel8Srv };
						ctx->CSSetShader(probeCs, nullptr, 0);
						ctx->CSSetConstantBuffers(0, 2, cbs);
						ctx->CSSetShaderResources(0, 8, srvs);
						ctx->CSSetShaderResources(23, 1, &sb8Srv);
						ctx->CSSetSamplers(0, 1, &samp);
						ctx->CSSetUnorderedAccessViews(0, 1, &pUav, nullptr);
						ctx->Dispatch(1, 1, 1);
						ID3D11UnorderedAccessView* noUav = nullptr;
						ID3D11ShaderResourceView*  noCs[8]{};
						ctx->CSSetUnorderedAccessViews(0, 1, &noUav, nullptr);
						ctx->CSSetShaderResources(0, 8, noCs);
						ctx->CSSetShaderResources(23, 1, noCs);
						ctx->CSSetShader(nullptr, nullptr, 0);
						ctx->CopyResource(pStg, pBuf);
						D3D11_MAPPED_SUBRESOURCE mp{};
						if (SUCCEEDED(ctx->Map(pStg, 0, D3D11_MAP_READ, 0, &mp))) {
							const auto* f = static_cast<const float*>(mp.pData);
							// Point 0 (px=(0,0) on 1x1 viewport): slot 3 = ReadColumns(cuv), slot 4 = MarchPixel
							probeH = f[3 * 4 + 0];
							probeQ = f[3 * 4 + 3];
							probeFog = f[4 * 4 + 0];
							ctx->Unmap(pStg, 0);
							probeMatch = std::fabs(probeH - 80.0f) < 1e-2f && std::fabs(probeQ - 0.5f) < 1e-2f && std::fabs(probeFog - mB[0]) < 2e-3f;
						}
					}
					if (pUav) pUav->Release();
					if (pCb) pCb->Release();
					if (pStg) pStg->Release();
					if (pBuf) pBuf->Release();
				}
				// Shadow boundary inside one open room (all valid, x<4 bit 0 OFF, x>=4 bit 0 ON): sweep x=60, 64, 72
				for (int y = 0; y < kN; ++y) {
					for (int x = 0; x < kN; ++x) {
						const int idx = y * kN + x;
						cols[idx * 4 + 0] = 80.0f; cols[idx * 4 + 1] = 3.0f; cols[idx * 4 + 2] = 0.0f; cols[idx * 4 + 3] = 1.0f;
						lm[idx] = (x >= 4) ? 0x0001u : 0u;
					}
				}
				ctx->UpdateSubresource(col8, 0, nullptr, cols, kN * 4 * sizeof(float), 0);
				ctx->UpdateSubresource(up8, 0, nullptr, zeroUp8, kN * 2 * sizeof(float), 0);
				ctx->UpdateSubresource(lm8, 0, nullptr, lm, kN * sizeof(std::uint16_t), 0);
				auto sweepLight = [&](float a_x, bool a_sbOn) {
					auto rc = make8Cb(a_x, 32.0f, 16.0f, a_sbOn);
					rc.indoor[2] = 1.0f;
					rc.colorLow[0] = 0.0f; rc.colorLow[1] = 0.0f; rc.colorLow[2] = 0.0f;
					rc.colorHigh[0] = 0.0f; rc.colorHigh[1] = 0.0f; rc.colorHigh[2] = 0.0f;
					rc.lightInfo[0] = 1.0f; rc.lightInfo[1] = 1.0f; rc.lightInfo[2] = 1.0f; rc.lightInfo[3] = 0.0f;
					rc.lightPos[0][0] = 64.0f - a_x; rc.lightPos[0][1] = 16.0f; rc.lightPos[0][2] = 4.0f; rc.lightPos[0][3] = 250.0f;
					rc.lightCol[0][0] = 6.0f; rc.lightCol[0][1] = 0.0f; rc.lightCol[0][2] = 0.0f; rc.lightCol[0][3] = 0.0f;
					std::array<float, 4> mm{}, cc{};
					run8(rc, a_sbOn, mm, cc);
					return cc[0];
				};
				const float rA = sweepLight(60.0f, true);   // vis ~ 0.25
				const float rB = sweepLight(64.0f, true);   // vis ~ 0.50
				const float rC = sweepLight(72.0f, true);   // vis ~ 1.00
				const float rPt = sweepLight(60.0f, false); // legacy point-Load at x=60 (bit 0 OFF -> 0.0000)
				const bool  ok = (mPt[0] == 0.0f) && (mA[0] > 0.005f) && (mB[0] > mA[0] * 1.15f) && (mC[0] > mB[0] * 1.15f) && (mUp[0] > 0.005f) &&
				                 (mUpOff[0] < 1e-4f) &&
				                 (rPt == 0.0f) && (rA > 0.005f) && (rB > rA * 1.25f) && (rC > rB * 1.25f) && probeMatch;
				Check(ok, "indoor smooth B': monotonic edge & light-shadow gradients (Upper=0 H preserved, UpperOn gate, point-Load contrast, kProbeCS CS t23 match)",
					std::format("pt60={:.4f}/{:.4f}, edgeFog(60/64/72)={:.4f}/{:.4f}/{:.4f}, upper@64(on/off)={:.4f}/{:.4f}, shadowR(60/64/72)={:.4f}/{:.4f}/{:.4f}, probe(H={:.1f},q={:.2f},fog={:.4f})",
						mPt[0], rPt, mA[0], mB[0], mC[0], mUp[0], mUpOff[0], rA, rB, rC, probeH, probeQ, probeFog));
			}

			for (auto* p : { col8Srv, up8Srv, lm8Srv, sb8Srv, rel8Srv, glowSrv, depthShortSrv }) if (p) p->Release();
			if (glowRtv) glowRtv->Release();
			for (auto* p : { col8, up8, lm8, sb8, rel8, glowTex, depthShortTex }) if (p) p->Release();
			if (probeCs) probeCs->Release();
			if (glowPs) glowPs->Release();
		}

		// Subtest 9: Indoor wispy strands (stereo[3] = WispStrength + NoiseVol t14) reusing compiled vs/marchPs/compPs:
		// creates spatial strand variation vs flat stereo[3]=0 while keeping dark-room Style 3 alpha cap <= 0.10.
		{
			ID3D11Texture3D*          noiseTex = nullptr;
			ID3D11ShaderResourceView* noiseSrv = nullptr;
			ID3D11SamplerState*       wrapSamp = nullptr;
			D3D11_SAMPLER_DESC        wsd{};
			wsd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
			wsd.AddressU = wsd.AddressV = wsd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
			wsd.MaxLOD = D3D11_FLOAT32_MAX;
			const auto vol = NoiseVolume::BuildPerlinWorley(true);
			const auto nStats = NoiseVolume::Measure(vol, true, true);
			const bool noiseOk = NoiseVolume::CreateTexture(dev, vol, noiseTex, noiseSrv) &&
			                     SUCCEEDED(dev->CreateSamplerState(&wsd, &wrapSamp));
			if (noiseOk) {
				float cols[4 * 4 * 4]{};
				for (int i = 0; i < 16; ++i) {
					cols[i * 4 + 0] = 60.0f; cols[i * 4 + 1] = 2.0f; cols[i * 4 + 2] = 0.0f; cols[i * 4 + 3] = 1.0f;
				}
				const std::uint16_t zeroLm[4 * 4]{};
				ctx->UpdateSubresource(colTex, 0, nullptr, cols, 4 * 4 * sizeof(float), 0);
				ctx->UpdateSubresource(upTex, 0, nullptr, zeroUp, 4 * 2 * sizeof(float), 0);
				ctx->UpdateSubresource(lmTex, 0, nullptr, zeroLm, 4 * sizeof(std::uint16_t), 0);
				ctx->PSSetSamplers(2, 1, &wrapSamp);
				ctx->PSSetShaderResources(14, 1, &noiseSrv);

				auto sampleWisp = [&](float a_eyeX, float a_wispStr, float a_cap, float a_W, float a_mask = 0.0f) {
					float cols[4 * 4 * 4]{};
					for (int i = 0; i < 16; ++i) {
						cols[i * 4 + 0] = 60.0f; cols[i * 4 + 1] = a_W; cols[i * 4 + 2] = 0.0f; cols[i * 4 + 3] = 1.0f;
					}
					ctx->UpdateSubresource(colTex, 0, nullptr, cols, 4 * 4 * sizeof(float), 0);
					auto rc = makeBaseCb(a_eyeX, 0.0f, 52.0f);
					rc.field[0] = -512.0f; rc.field[1] = -512.0f; rc.field[2] = 1024.0f; rc.field[3] = 1.0f;
					rc.box[0] = -16.0f; rc.box[1] = 220.0f; rc.box[2] = 512.0f; rc.box[3] = 16.0f;
					rc.fog[0] = 0.6f; rc.fog[1] = 1.2f;
					rc.body[2] = 1.0f; rc.body[3] = a_cap;
					rc.indoor[0] = 0.0f; rc.indoor[1] = 4.0f; rc.indoor[2] = 1.0f; rc.indoor[3] = 1.0f;
					rc.fluff[0] = a_wispStr > 0.0f ? 0.14f : 0.0f;
					rc.fluff[1] = 0.25f; rc.fluff[2] = 0.35f; rc.fluff[3] = 0.35f;
					rc.fluff2[0] = a_wispStr > 0.0f ? 1.0f : 0.0f;
					rc.fluff2[3] = 100.0f;
					rc.flow[0] = 1.0f; rc.flow[1] = 2.0f; rc.flow[2] = 0.62f; rc.flow[3] = 0.0f;   // explicit indoor ParticleScale=1.0, FlowSpeed=2.0, CoarseShare=0.62 (matches 1241d52 test span)
					rc.flow2[0] = 1.0f;
					rc.flow2[1] = nStats.q10; rc.flow2[2] = nStats.q90;
					rc.stereo[3] = a_wispStr;
					rc.colorLow[0] = 0.25f; rc.colorLow[1] = 0.27f; rc.colorLow[2] = 0.30f;
					rc.colorHigh[0] = 0.25f; rc.colorHigh[1] = 0.27f; rc.colorHigh[2] = 0.30f;
					rc.handP[2] = a_mask;   // StylizedMaskStrength (t26), subtest 10
					std::array<float, 4> mm{}, cc{};
					runPass(rc, mm, cc);
					return std::pair<float, float>{ mm[0], cc[3] };
				};
				float flatMin = 1e9f, flatMax = 0.0f, wispMin = 1e9f, wispMax = 0.0f, maxDarkA = 0.0f;
				bool  wispFinite = true;
				for (int i = 0; i < 8; ++i) {
					const float x = -140.0f + 40.0f * static_cast<float>(i);
					// Lit room (cap=0.55, W=0.6) shows wispy strand variation cleanly; dark room (cap=0.10, W=2.0) enforces cap.
					const auto [mf, af] = sampleWisp(x, 0.0f, 0.55f, 0.6f);
					const auto [mw, aw] = sampleWisp(x, 1.0f, 0.55f, 0.6f);
					const auto [md, ad] = sampleWisp(x, 1.0f, IndoorPresets::kDarkAlphaFloor, 2.0f);
					if (!std::isfinite(mw) || !std::isfinite(aw) || !std::isfinite(ad)) wispFinite = false;
					flatMin = std::min(flatMin, mf); flatMax = std::max(flatMax, mf);
					wispMin = std::min(wispMin, mw); wispMax = std::max(wispMax, mw);
					maxDarkA = std::max(maxDarkA, ad);
				}

				// Subtest 10 (method A): StylizedMaskStrength (HandP.z) with stylized_mask.png on t26 in the same lit wispy room.
				// 0.0 with the texture bound must equal the unbound run bit for bit (off path), 0.8 must vary the fog from
				// place to place (not one uniform scale), every value finite, and the dark room still capped at 0.10.
				{
					ID3D11Texture2D*          maskTex = nullptr;
					ID3D11ShaderResourceView* maskSrv = nullptr;
					const std::filesystem::path maskPath = std::filesystem::path(GROUNDFOG_SOURCE_DIR) / "dist" / "SKSE" / "Plugins" /
					                                       StylizedTextures::kFolder / StylizedTextures::kMaskFile;
					if (StylizedTextures::LoadTexture(dev, maskPath, maskTex, maskSrv)) {
						bool  offExact = true, maskFinite = true;
						float maxDiff = 0.0f, ratioMin = 1e9f, ratioMax = -1e9f, maskDarkA = 0.0f, flatSum = 0.0f;
						for (int i = 0; i < 8; ++i) {
							const float x = -140.0f + 40.0f * static_cast<float>(i);
							const auto [m0, a0] = sampleWisp(x, 1.0f, 0.55f, 0.6f);                       // t26 unbound
							ctx->PSSetShaderResources(26, 1, &maskSrv);
							const auto [mb, ab] = sampleWisp(x, 1.0f, 0.55f, 0.6f, 0.0f);                 // bound, strength 0
							const auto [m8, a8] = sampleWisp(x, 1.0f, 0.55f, 0.6f, 0.8f);                 // bound, strength 0.8
							const auto [md, ad] = sampleWisp(x, 1.0f, IndoorPresets::kDarkAlphaFloor, 2.0f, 0.8f);
							ID3D11ShaderResourceView* no26 = nullptr;
							ctx->PSSetShaderResources(26, 1, &no26);
							offExact = offExact && mb == m0 && ab == a0;
							maskFinite = maskFinite && std::isfinite(m8) && std::isfinite(a8) && std::isfinite(md) && std::isfinite(ad);
							maxDiff = std::max(maxDiff, std::fabs(m8 - m0));
							flatSum += m0;
							if (m0 > 1e-4f) {
								ratioMin = std::min(ratioMin, m8 / m0);
								ratioMax = std::max(ratioMax, m8 / m0);
							}
							maskDarkA = std::max(maskDarkA, ad);
						}
						const float ratioSpan = ratioMax - ratioMin;
						Check(offExact && maskFinite && flatSum > 0.01f && maxDiff > 1e-3f && ratioSpan > 2e-3f && maskDarkA <= 0.105f,
							"indoor stylized mask WARP: HandP.z=0.8 + t26 varies the fog by place, 0.0 bound == unbound bit-exact, finite, dark-room alpha <= 0.10",
							std::format("offExact={} finite={} flatSum={:.4f} maxDiff={:.5f} (>0.001) ratio=[{:.4f},{:.4f}] span={:.5f} (>0.002) darkA={:.4f}",
								offExact, maskFinite, flatSum, maxDiff, ratioMin, ratioMax, ratioSpan, maskDarkA));
					} else {
						Check(false, "indoor stylized mask WARP: load stylized_mask.png", maskPath.string());
					}
					if (maskSrv) maskSrv->Release();
					if (maskTex) maskTex->Release();
				}

				ID3D11ShaderResourceView* no14 = nullptr;
				ctx->PSSetShaderResources(14, 1, &no14);
				const float flatSpan = flatMax - flatMin;
				const float wispSpan = wispMax - wispMin;
				const bool  okWisp = wispFinite && flatSpan < 0.02f && wispSpan > flatSpan * 2.5f && wispSpan > 0.025f && maxDarkA <= 0.105f;
				Check(okWisp, "indoor wisps WARP: stereo[3]=1 creates 3D strand variation vs flat 0 while dark-room alpha <= 0.10",
					std::format("flat=[{:.4f},{:.4f}] span={:.5f} wisp=[{:.4f},{:.4f}] span={:.4f} maxDarkA={:.4f}",
						flatMin, flatMax, flatSpan, wispMin, wispMax, wispSpan, maxDarkA));
			} else {
				Check(false, "indoor wisps WARP: NoiseVol create", "failed");
			}
			if (wrapSamp) wrapSamp->Release();
			if (noiseSrv) noiseSrv->Release();
			if (noiseTex) noiseTex->Release();
		}

		// Subtest 11 (method B): StylizedLutStrength (HandP.w) with stylized_lut.png on t27. Neutral grey fog on a level ray at
		// half the layer height (m.y ~ 0.5: the middle of band 1, the steel-blue dungeon band), Style 1 (no floor lift, whose
		// max() would change the luminance), no fluff: 0.8 keeps the composite's luminance within 2 % and alpha unchanged
		// while the colour turns blue (B > R) from a grey with R = B.
		{
			ID3D11Texture2D*            lutTex = nullptr;
			ID3D11ShaderResourceView*   lutSrv = nullptr;
			const std::filesystem::path lutPath = std::filesystem::path(GROUNDFOG_SOURCE_DIR) / "dist" / "SKSE" / "Plugins" /
			                                      StylizedTextures::kFolder / StylizedTextures::kLutFile;
			if (StylizedTextures::LoadTexture(dev, lutPath, lutTex, lutSrv)) {
				float cols[4 * 4 * 4]{};
				for (int i = 0; i < 16; ++i) {
					cols[i * 4 + 0] = 100.0f; cols[i * 4 + 1] = 1.0f; cols[i * 4 + 2] = 0.0f; cols[i * 4 + 3] = 1.0f;
				}
				const std::uint16_t zeroLm[4 * 4]{};
				ctx->UpdateSubresource(colTex, 0, nullptr, cols, 4 * 4 * sizeof(float), 0);
				ctx->UpdateSubresource(upTex, 0, nullptr, zeroUp, 4 * 2 * sizeof(float), 0);
				ctx->UpdateSubresource(lmTex, 0, nullptr, zeroLm, 4 * sizeof(std::uint16_t), 0);
				auto rc = makeBaseCb(0.0f, -200.0f, 50.0f);
				rc.body[2] = 1.0f; rc.body[3] = 0.55f;
				rc.indoor[0] = 0.0f; rc.indoor[1] = 4.0f; rc.indoor[3] = 1.0f;
				for (int c = 0; c < 3; ++c) rc.colorLow[c] = rc.colorHigh[c] = 0.27f;
				std::array<float, 4> m0{}, c0{}, m8{}, c8{};
				ctx->PSSetShaderResources(27, 1, &lutSrv);
				runPass(rc, m0, c0);   // strength 0, texture bound
				rc.handP[3] = 0.8f;
				runPass(rc, m8, c8);
				ID3D11ShaderResourceView* no27 = nullptr;
				ctx->PSSetShaderResources(27, 1, &no27);
				auto lum = [](const std::array<float, 4>& a_c) { return 0.2126f * a_c[0] + 0.7152f * a_c[1] + 0.0722f * a_c[2]; };
				const float lum0 = lum(c0), lum8 = lum(c8);
				bool        finite = true;
				for (int c = 0; c < 4; ++c) finite = finite && std::isfinite(c0[c]) && std::isfinite(c8[c]);
				const float lumRatio = lum0 > 1e-6f ? lum8 / lum0 : 0.0f;
				// Also verify black-LUT guard (1x1 pure black texture must keep cF luminance intact, not drop to ~55%)
				// and outdoor Band 0 (day, SunDir.z=0.8) vs Band 2 (dusk, SunDir.z=0.0) distinct tinting.
				const std::uint32_t       blackPx = 0xFF000000u;
				ID3D11Texture2D*          blkTex = nullptr;
				ID3D11ShaderResourceView* blkSrv = nullptr;
				ID3D11RenderTargetView*   blkRtv = nullptr;
				mkTex(1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D11_BIND_SHADER_RESOURCE, &blackPx, 4, blkTex, blkSrv, blkRtv);
				std::array<float, 4> mBlk{}, cBlk{};
				ctx->PSSetShaderResources(27, 1, &blkSrv);
				runPass(rc, mBlk, cBlk);
				ctx->PSSetShaderResources(27, 1, &lutSrv);
				auto rcDay = rc;
				rcDay.body[2] = 0.0f;   // outdoor
				rcDay.sunDir[2] = 0.8f; // day -> Band 0 (sage-teal/cream)
				std::array<float, 4> mDay{}, cDay{}, mDusk{}, cDusk{};
				runPass(rcDay, mDay, cDay);
				auto rcDusk = rcDay;
				rcDusk.sunDir[2] = 0.0f; // dusk -> Band 2 (warm amber-gray)
				runPass(rcDusk, mDusk, cDusk);
				ctx->PSSetShaderResources(27, 1, &no27);
				if (blkSrv) blkSrv->Release();
				if (blkTex) blkTex->Release();
				const float blkLumRatio = lum0 > 1e-6f ? lum(cBlk) / lum0 : 0.0f;
				const bool  bandDiffOk = (cDay[1] - cDay[0]) > (cDusk[1] - cDusk[0]) + 0.005f;   // day is cooler/greener than dusk
				const bool  ok = finite && c0[3] > 0.01f && lum0 > 1e-4f && std::fabs(lumRatio - 1.0f) < 0.02f && c8[2] > c8[0] &&
				                std::fabs(c0[0] - c0[2]) < 1e-5f && c8[3] == c0[3] && std::fabs(blkLumRatio - 1.0f) < 0.01f && bandDiffOk;
				Check(ok, "indoor stylized LUT WARP: HandP.w=0.8 + t27 keeps luminance (incl. black LUT), indoor steel blue (B>R), outdoor day vs dusk bands",
					std::format("m.y={:.3f} a={:.4f}/{:.4f} rgb0=({:.4f},{:.4f},{:.4f}) rgb0.8=({:.4f},{:.4f},{:.4f}) lumRatio={:.4f} blkLumRatio={:.4f} dayG-R={:.4f} duskG-R={:.4f}",
						m0[1], c0[3], c8[3], c0[0], c0[1], c0[2], c8[0], c8[1], c8[2], lumRatio, blkLumRatio, cDay[1] - cDay[0], cDusk[1] - cDusk[0]));
			} else {
				Check(false, "indoor stylized LUT WARP: load stylized_lut.png", lutPath.string());
			}
			if (lutSrv) lutSrv->Release();
			if (lutTex) lutTex->Release();
		}

		for (auto* p : { depthSrv, marchSrv, compSrv, colSrv, upSrv, lmSrv }) if (p) p->Release();
		for (auto* p : { depthRtv, marchRtv, compRtv, colRtv, upRtv, lmRtv }) if (p) p->Release();
		for (auto* p : { depthTex, marchTex, compTex, colTex, upTex, lmTex }) if (p) p->Release();
		samp->Release();
		cb->Release();
		tempPs->Release();
		compPs->Release();
		marchPs->Release();
		vs->Release();
		ctx->Release();
		dev->Release();
	}
	void TestPhase123Regressions()
	{
		// 1. LightMaskCache flickering radius ceiling (63 -> 50 -> 63 = 0 misses/uploads; 63 -> 65 = recompute + upload; Codex #4)
		{
			M::BuiltGrid g{};
			g.resolution = 16;
			g.texel = 32.0f;
			g.worldSize = 512.0f;
			g.originX = 0.0f;
			g.originY = 0.0f;
			g.floorGen = 1;
			g.hasValidFloor = true;
			g.floorZ.assign(16 * 16, 0.0f);
			g.sideBits.assign(16 * 16, 0u);
			M::LightQuery q{};
			q.lightId = 0x1001;
			q.x = 256.0f; q.y = 256.0f; q.z = 16.0f;
			q.anchorX = 8; q.anchorY = 8;
			q.radius = 63.0f;
			M::LightMaskCache cache;
			std::vector<std::uint16_t> out;
			const bool up0 = cache.Update(g, { q }, 1.0f, out);
			const auto miss0 = cache.cacheMisses;
			q.radius = 50.0f;
			const bool upShrink = cache.Update(g, { q }, 1.0f, out);
			q.radius = 63.0f;
			const bool upBack = cache.Update(g, { q }, 1.0f, out);
			const auto missFlicker = cache.cacheMisses;
			q.radius = 65.0f;
			const bool upExpand = cache.Update(g, { q }, 1.0f, out);
			const auto missExpand = cache.cacheMisses;
			Check(up0 && !upShrink && !upBack && missFlicker == miss0 && upExpand && missExpand == miss0 + 1,
				"phase1b lightmask: flicker 63->50->63 has 0 misses/uploads, expand 63->65 recomputes & uploads",
				std::format("up0/shrink/back/expand={}/{}/{}/{}, misses {}/{}/{}", up0, upShrink, upBack, upExpand, miss0, missFlicker, missExpand));
		}

		// 2. NoiseVolume one-fetch (64^3 Value + Perlin-Worley + same-point Measure stats & corr bounds)
		{
			const auto vVal = NoiseVolume::BuildValueOneFetch();
			const auto sVal = NoiseVolume::Measure(vVal, true, true);
			const auto vPw = NoiseVolume::BuildPerlinWorley(true);
			const auto sPw = NoiseVolume::Measure(vPw, true, true);
			bool corrFinite = !sPw.corr.empty() && !sVal.corr.empty();
			for (float c : sPw.corr) {
				if (!std::isfinite(c) || c < -1.001f || c > 1.001f) { corrFinite = false; break; }
			}
			const bool ok = vVal.size == 64 && vPw.size == 64 &&
			                std::fabs(sVal.mean - 0.5f) < 0.03f && std::fabs(sPw.mean - 0.5f) < 0.03f &&
			                sPw.q10 < sPw.q90 && sPw.var[0] > 0.005f && sPw.var[1] > 0.005f && corrFinite;
			Check(ok, "phase2a noise one-fetch: 64^3 Value & Perlin-Worley mean ~0.5, q10<q90, finite corr",
				std::format("valMean={:.3f} pwMean={:.3f} q10/q90={:.3f}/{:.3f} var={:.4f}/{:.4f} corrOk={}",
					sVal.mean, sPw.mean, sPw.q10, sPw.q90, sPw.var[0], sPw.var[1], corrFinite));
		}

		// 3. WindSim WARP: CSFlowGrad non-null & finite + ActorEddies bounded alternating swirls (0 = still, 2 = bounded curl)
		{
			ID3D11Device*        dev = nullptr;
			ID3D11DeviceContext* ctx = nullptr;
			if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
				Check(false, "phase2b/3 windsim WARP: device creation", "D3D11CreateDevice failed");
				return;
			}
			WindSim     sim;
			std::string err;
			const bool  created = sim.Create(dev, 64, err, 0);
			if (!created) {
				Check(false, "phase2b/3 windsim WARP: Create", err);
				ctx->Release();
				dev->Release();
				return;
			}
			WindShaders::SimCB cb{};
			cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = 32.0f; cb.grid[3] = 64.0f;
			cb.time[0] = 1.0f / 30.0f;
			cb.wind[2] = 0.5f; cb.wind[3] = 2.0f;
			cb.gust[2] = 0.06f; cb.gust[3] = 0.2f;
			// Case A: 0 eddies in still air -> velocity stays 0.0
			sim.Reset(ctx);
			cb.pushHead[3] = 0.0f;
			sim.Step(ctx, cb, nullptr, 6);
			const auto vx0 = ReadFloatTex(dev, ctx, sim.VelTexture(), 64, 2, 0);
			float maxV0 = 0.0f;
			for (float v : vx0) maxV0 = std::max(maxV0, std::fabs(v));
			// Case B: 2 alternating eddies over 120 steps (4 s) -> nonzero swirl, tightly bounded near 0.429*220 (~94 u/s)
			sim.Reset(ctx);
			cb.pushHead[3] = 2.0f;
			cb.eddies[0][0] = 900.0f;  cb.eddies[0][1] = 1024.0f; cb.eddies[0][2] = 1.0f / (96.0f * 96.0f); cb.eddies[0][3] = +220.0f;
			cb.eddies[1][0] = 1150.0f; cb.eddies[1][1] = 1024.0f; cb.eddies[1][2] = 1.0f / (96.0f * 96.0f); cb.eddies[1][3] = -220.0f;
			for (int s = 0; s < 120; ++s) {
				cb.time[1] = (s + 1) * cb.time[0];
				sim.Step(ctx, cb, nullptr, 6);
			}
			const auto vx2 = ReadFloatTex(dev, ctx, sim.VelTexture(), 64, 2, 0);
			const auto vy2 = ReadFloatTex(dev, ctx, sim.VelTexture(), 64, 2, 1);
			float maxV2 = 0.0f;
			bool  finite = true;
			for (std::size_t i = 0; i < vx2.size(); ++i) {
				if (!std::isfinite(vx2[i]) || !std::isfinite(vy2[i])) { finite = false; break; }
				maxV2 = std::max(maxV2, std::hypot(vx2[i], vy2[i]));
			}
			const bool hasFg = sim.FlowGradSrv() != nullptr;
			Check(hasFg && maxV0 == 0.0f && finite && maxV2 > 5.0f && maxV2 < 160.0f,
				"phase2b/3 windsim WARP: FlowGradSrv valid, eddy=0 still, eddy=2 alternating swirls tightly bounded over 120 steps",
				std::format("flowGrad={} maxV(0)={:.4f} maxV(2)={:.2f} finite={}", hasFg, maxV0, maxV2, finite));

			// Case C: low-strength / fading eddy (w=1.3, ~actorEddies=0.01) must NOT brake ambient wind (Codex + Claude 2026-12-01)
			auto runAmbient = [&](float a_eddyW) {
				sim.Reset(ctx);
				WindShaders::SimCB c2 = cb;
				c2.wind[0] = 100.0f; c2.wind[1] = 0.0f;
				c2.pushHead[3] = a_eddyW > 0.0f ? 1.0f : 0.0f;
				c2.eddies[0][0] = 1024.0f; c2.eddies[0][1] = 1024.0f; c2.eddies[0][2] = 1.0f / (96.0f * 96.0f); c2.eddies[0][3] = a_eddyW;
				for (int s = 0; s < 30; ++s) {
					c2.time[1] = (s + 1) * c2.time[0];
					sim.Step(ctx, c2, nullptr, 6);
				}
				return ReadFloatTex(dev, ctx, sim.VelTexture(), 64, 2, 0);
			};
			const auto vxBase = runAmbient(0.0f);
			const auto vxWeak = runAmbient(1.3f);
			float maxDiff = 0.0f;
			bool  cFinite = vxBase.size() == vxWeak.size() && !vxBase.empty();
			for (std::size_t i = 0; i < vxBase.size() && cFinite; ++i) {
				if (!std::isfinite(vxBase[i]) || !std::isfinite(vxWeak[i])) {
					cFinite = false;
					break;
				}
				maxDiff = std::max(maxDiff, std::fabs(vxWeak[i] - vxBase[i]));
			}
			Check(cFinite && maxDiff < 1.5f,
				"phase3 eddy envelope: low-strength/fading eddy (w=1.3) vanishes continuously without braking 100 u/s ambient wind",
				std::format("finite={} max|vx(w=1.3)-vx(w=0)|={:.4f} u/s (<1.5)", cFinite, maxDiff));
			sim.Release();
			ctx->Release();
			dev->Release();
		}
	}
	void TestWayBMistReplacement()
	{
		// 1. Model classifier (scope 0 = fxmistlow* only, scope 1 = extended floor mist, non-floor FX always excluded)
		const bool s0Low = M::ClassifyMistModel("Effects\\FXMistLow01.nif", 0);
		const bool s0Vol = M::ClassifyMistModel("Effects\\FXVolumeMist01.nif", 0);
		const bool s0Fog = M::ClassifyMistModel("Effects\\FXFogRollingFacing.nif", 0);
		const bool s1Low = M::ClassifyMistModel("Effects\\FXMistLow01.nif", 1);
		const bool s1Vol = M::ClassifyMistModel("Effects\\FXVolumeMist01.nif", 1);
		const bool s1Fog = M::ClassifyMistModel("Effects\\FXFogRollingFacing.nif", 1);
		const bool s1Blow = M::ClassifyMistModel("Effects\\FXAmbBlowingFog.nif", 1);
		const bool exBeam = M::ClassifyMistModel("Effects\\LuxFXAmbBeam01.nif", 1);
		const bool exWater = M::ClassifyMistModel("Effects\\FXMistLowWaterfall.nif", 1);
		const bool exSmoke = M::ClassifyMistModel("Effects\\FXSmokeLarge01.nif", 1);
		const bool exDust = M::ClassifyMistModel("Effects\\FXMistLowDust.nif", 1);
		Check(s0Low && !s0Vol && !s0Fog && s1Low && s1Vol && s1Fog && s1Blow && !exBeam && !exWater && !exSmoke && !exDust,
			"way B mist: ClassifyMistModel scope 0/1 prefixes and non-floor FX exclusions",
			std::format("s0(low/vol/fog)={}/{}/{} s1(low/vol/fog/blow)={}/{}/{}/{} ex(beam/wf/smoke/dust)={}/{}/{}/{}",
				s0Low, s0Vol, s0Fog, s1Low, s1Vol, s1Fog, s1Blow, exBeam, exWater, exSmoke, exDust));

		// 2. Flat/thin Z OBB keeps full XY ellipse weight; ceiling OBB (> +180u) rejected
		M::MistObb thinObb;
		thinObb.refFormId = 0x5001u;
		thinObb.pos[0] = 0.0f; thinObb.pos[1] = 0.0f; thinObb.pos[2] = 18.0f;
		thinObb.bmin[0] = -120.0f; thinObb.bmin[1] = -80.0f; thinObb.bmin[2] = -1.0f;
		thinObb.bmax[0] = 120.0f;  thinObb.bmax[1] = 80.0f;  thinObb.bmax[2] = 1.0f;
		const float wCenter = M::MistWeight2D(thinObb, 0.0f, 0.0f, 0.0f);
		const float wMid = M::MistWeight2D(thinObb, 96.0f, 0.0f, 0.0f);      // rNorm = 0.8
		const float wOut = M::MistWeight2D(thinObb, 150.0f, 0.0f, 0.0f);     // rNorm = 1.25
		M::MistObb ceilObb = thinObb;
		ceilObb.refFormId = 0x5002u;
		ceilObb.pos[2] = 350.0f;
		// Even with vanilla +-457 cube Z-bounds intersecting z=0, origin Z=+350 must be rejected as ceiling mist
		ceilObb.bmin[2] = -457.0f; ceilObb.bmax[2] = 457.0f;
		const float wCeil = M::MistWeight2D(ceilObb, 0.0f, 0.0f, 0.0f);
		Check(wCenter > 0.99f && wMid > 0.25f && wMid < 0.75f && wOut == 0.0f && wCeil == 0.0f,
			"way B mist: 2D XY ellipse feather works on flat Z OBB and rejects ceiling OBB",
			std::format("center={:.3f} mid(0.8R)={:.3f} out(1.25R)={:.3f} ceil={:.3f}", wCenter, wMid, wOut, wCeil));

		// 3. Hybrid Way B bake: replaceable boost, baseFloorScale=0 pure-spot, unreplaced overlap Way A fallback, hysteresis 0.70/0.80
		M::SnapshotInput in;
		in.entryGen = 50;
		in.worldSize = 1024.0f;   // halfWorld = 512, texel = 16
		in.resolution = 64;
		in.nav.meshes.push_back(MakeQuadMesh(0x500u, -480.0f, -480.0f, 480.0f, 480.0f, 0.0f));
		in.playerPos = { 0.0f, 0.0f, 0.0f };
		in.mistCfg = { 1, 0, 0.6f, 0.75f, 1.5f };

		// OBB A: replaceable at centre (0, 0)
		M::MistObb obbCenter = thinObb;
		obbCenter.refFormId = 0x6001u;
		// OBB B: border hysteresis test at x = 384 (rCenter = 384 / 512 = 0.75, between 0.70 enter and 0.80 keep)
		M::MistObb obbBorder = thinObb;
		obbBorder.refFormId = 0x6002u;
		obbBorder.pos[0] = 384.0f; obbBorder.pos[1] = 0.0f; obbBorder.pos[2] = 20.0f;
		obbBorder.bmin[0] = -40.0f; obbBorder.bmax[0] = 40.0f;
		obbBorder.bmin[1] = -40.0f; obbBorder.bmax[1] = 40.0f;
		// OBB C: non-replaceable (refFormId = 0) overlapping OBB A at (80, 0, 24) to test Way A fallback on overlap
		M::MistObb obbFallback;
		obbFallback.refFormId = 0u;
		obbFallback.pos[0] = 40.0f; obbFallback.pos[1] = 0.0f; obbFallback.pos[2] = 24.0f;
		obbFallback.bmin[0] = -24.0f; obbFallback.bmax[0] = 24.0f;
		obbFallback.bmin[1] = -24.0f; obbFallback.bmax[1] = 24.0f;
		obbFallback.bmin[2] = -24.0f; obbFallback.bmax[2] = 24.0f;
		in.mistObbs = { obbCenter, obbBorder, ceilObb, obbFallback };

		const auto bFresh = M::BuildFromSnapshot(in, 1);
		in.previouslyCulledIds = { 0x6002u };
		const auto bHyst = M::BuildFromSnapshot(in, 2);

		auto hasId = [](const std::vector<std::uint32_t>& a_v, std::uint32_t a_id) {
			return std::binary_search(a_v.begin(), a_v.end(), a_id);
		};
		auto texAt = [](const M::BuiltGrid& a_g, float a_wx, float a_wy) -> std::size_t {
			const int n = a_g.resolution;
			const int i = std::clamp(static_cast<int>(std::floor((a_wx - a_g.originX) / a_g.texel)), 0, n - 1);
			const int j = std::clamp(static_cast<int>(std::floor((a_wy - a_g.originY) / a_g.texel)), 0, n - 1);
			return static_cast<std::size_t>(j * n + i);
		};

		const float sCenter = M::DecodeMistScale(bFresh.floorMeta[texAt(bFresh, -40.0f, 0.0f)]);
		const float sOverlap = M::DecodeMistScale(bFresh.floorMeta[texAt(bFresh, 40.0f, 0.0f)]);
		const float sBase = M::DecodeMistScale(bFresh.floorMeta[texAt(bFresh, -300.0f, -300.0f)]);

		// Pure-spot mode (BaseFloorScale = 0.0)
		in.previouslyCulledIds.clear();
		in.mistCfg.baseFloorScale = 0.0f;
		const auto bPure = M::BuildFromSnapshot(in, 3);
		const float sPureBase = M::DecodeMistScale(bPure.floorMeta[texAt(bPure, -300.0f, -300.0f)]);
		const float sPureSpot = M::DecodeMistScale(bPure.floorMeta[texAt(bPure, -40.0f, 0.0f)]);

		// Tiny mist OBB sitting between 64u coarse texel centres (Codex R2 #4): must NOT be culled with 0 baked texel boost
		M::SnapshotInput tinyIn;
		tinyIn.entryGen = 51;
		tinyIn.worldSize = 1024.0f;
		tinyIn.resolution = 16;   // texel = 64u (centres at -32, +32, ...)
		tinyIn.nav.meshes.push_back(MakeQuadMesh(0x501u, -480.0f, -480.0f, 480.0f, 480.0f, 0.0f));
		tinyIn.playerPos = { 0.0f, 0.0f, 0.0f };
		tinyIn.mistCfg = { 1, 0, 0.6f, 0.0f, 1.5f };
		M::MistObb tinyObb;
		tinyObb.refFormId = 0x7001u;
		tinyObb.pos[0] = 0.0f; tinyObb.pos[1] = 0.0f; tinyObb.pos[2] = 18.0f;
		tinyObb.bmin[0] = -16.0f; tinyObb.bmax[0] = 16.0f;
		tinyObb.bmin[1] = -16.0f; tinyObb.bmax[1] = 16.0f;
		tinyObb.bmin[2] = -1.0f;  tinyObb.bmax[2] = 1.0f;
		tinyIn.mistObbs = { tinyObb };
		const auto bTiny = M::BuildFromSnapshot(tinyIn, 5);
		const bool tinyRejected = !hasId(bTiny.replaceableMistIds, 0x7001u);

		// No-OBB Way A & Keep baselines stay ~1.0
		in.mistObbs.clear();
		in.mistCfg = { 0, 0, 0.6f, 0.75f, 1.5f };
		const auto bNoObbA = M::BuildFromSnapshot(in, 4);
		const float sNoObbA = M::DecodeMistScale(bNoObbA.floorMeta[texAt(bNoObbA, 0.0f, 0.0f)]);

		const bool okCpu = hasId(bFresh.replaceableMistIds, 0x6001u) && !hasId(bFresh.replaceableMistIds, 0x6002u) &&
		                   !hasId(bFresh.replaceableMistIds, 0x5002u) && hasId(bHyst.replaceableMistIds, 0x6002u) && tinyRejected &&
		                   std::fabs(sCenter - 1.5f) < 0.05f && std::fabs(sOverlap - 0.6f) < 0.05f &&
		                   std::fabs(sBase - 0.75f) < 0.05f && sPureBase < 0.02f && std::fabs(sPureSpot - 1.5f) < 0.05f &&
		                   std::fabs(sNoObbA - 1.0f) < 0.03f;
		Check(okCpu, "way B mist: boost/base/overlap/pure-spot scales, ceiling/tiny reject, and 0.70/0.80 recenter hysteresis",
			std::format("center={:.2f}(~1.5) overlap={:.2f}(~0.6) base={:.2f}(~0.75) pure={:.2f}/{:.2f} noObb={:.2f} borderFresh/Hyst={}/{} tinyRej={}",
				sCenter, sOverlap, sBase, sPureBase, sPureSpot, sNoObbA,
				hasId(bFresh.replaceableMistIds, 0x6002u), hasId(bHyst.replaceableMistIds, 0x6002u), tinyRejected));

		// 4. WARP GPU CSIndoorLand + CSColumn: mistScale > 1 boosts W, min(mistScale, 1) caps upperW, Boost=3+pool=1 finite
		ID3D11Device*        dev = nullptr;
		ID3D11DeviceContext* ctx = nullptr;
		if (SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
			constexpr int kN = 64;
			WindSim       sim;
			std::string   err;
			if (sim.Create(dev, kN, err, 0)) {
				std::vector<float>         fz(kN * kN, 100.0f);
				std::vector<std::uint32_t> meta(kN * kN, 0u);
				std::vector<std::uint8_t>  side(kN * kN, 0u);
				// Four symmetric quadrants around centre (32, 32) so radial edge() matches across quadrants:
				//   SW (x<32, y<32): mistScale=1.0, pool=0 (reference)
				//   SE (x>=32, y<32): mistScale=0.75, pool=0 (baseFloorScale)
				//   NW (x<32, y>=32): mistScale=1.5, pool=0 (Way B boost)
				//   NE (x>=32, y>=32): mistScale=3.0, pool=1.0 (max boost + full pool stress test)
				for (int y = 0; y < kN; ++y) {
					for (int x = 0; x < kN; ++x) {
						const auto  t = static_cast<std::size_t>(y * kN + x);
						const float ms = (y < 32) ? (x < 32 ? 1.0f : 0.75f) : (x < 32 ? 1.5f : 3.0f);
						const float pool = (y >= 32 && x >= 32) ? 1.0f : 0.0f;
						meta[t] = M::PackRgba8(1.0f, 1.0f, pool, M::EncodeMistScale(ms));
					}
				}
				GpuIndoorInputs gpu;
				gpu.Create(dev, kN, fz, meta, side);
				sim.Reset(ctx);
				WindShaders::SimCB cb{};
				cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = 16.0f; cb.grid[3] = static_cast<float>(kN);
				cb.time[0] = 1.0f / 30.0f;
				cb.pushHead[2] = 1.0f;
				sim.UpdateIndoorLand(ctx, cb, gpu.floorZSrv, gpu.metaSrv);
				// Style 2 upperH=260, upperD=0.05, poolBoost=1.5, wisp=0 so LayerShape=1 everywhere
				sim.BuildColumns(ctx, nullptr, 95.0f, 0.0f, 0.0f, 0.0f, nullptr, { 1.0f, 0.0f, 1.0f, 0.0f },
					{ 0.0f, 260.0f, 0.05f, 1.5f }, { 0, 0, 0, 0 }, { 0.0f, 0, 0, 0 }, nullptr, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, 0, true);

				const auto colW = ReadFloatTex(dev, ctx, sim.ColumnTexture(), kN, 4, 1);
				const auto upW = ReadFloatTex(dev, ctx, sim.UpperTexture(), kN, 2, 1);
				auto idx = [&](int x, int y) { return static_cast<std::size_t>(y * kN + x); };
				// Symmetric points equidistant from (31.5, 31.5)
				const float wRef = colW[idx(24, 24)];
				const float wBase = colW[idx(39, 24)];
				const float wBoost = colW[idx(24, 39)];
				const float wMax = colW[idx(39, 39)];
				const float uRef = upW[idx(24, 24)];
				const float uBase = upW[idx(39, 24)];
				const float uBoost = upW[idx(24, 39)];

				const float rBase = wRef > 1e-6f ? wBase / wRef : 0.0f;
				const float rBoost = wRef > 1e-6f ? wBoost / wRef : 0.0f;
				const float rUpBoost = uRef > 1e-6f ? uBoost / uRef : 0.0f;
				const float rUpBase = uRef > 1e-6f ? uBase / uRef : 0.0f;
				const bool  okGpu = std::isfinite(wMax) && wMax > wBoost && wMax < 100.0f &&
				                    std::fabs(rBase - 0.75f) < 0.04f && std::fabs(rBoost - 1.50f) < 0.04f &&
				                    std::fabs(rUpBoost - 1.00f) < 0.03f && std::fabs(rUpBase - 0.75f) < 0.04f;
				Check(okGpu, "way B mist WARP: CSColumn scales W by mistScale, caps upperW at min(mistScale,1), Boost=3+pool=1 finite",
					std::format("W ratio base={:.3f}(~0.75) boost={:.3f}(~1.50) max(3+pool)={:.3f}, upperW ratio base={:.3f}(~0.75) boost={:.3f}(~1.00)",
						rBase, rBoost, wMax, rUpBase, rUpBoost));
				gpu.Release();
				sim.Release();
			} else {
				Check(false, "way B mist WARP: WindSim::Create", err);
			}
			ctx->Release();
			dev->Release();
		} else {
			Check(false, "way B mist WARP: D3D11CreateDevice", "failed");
		}
	}

	void TestIndoorVariationWispsAndReactions()
	{
		// 1. IndoorVariation::Compute: disabled=1, determinism, smooth 13:00-15:00 boundary (zero midnight pop),
		//    combined clamp [0.45, 1.65] / [0.75, 1.30], and kind exposure ordering (kCave > kCrypt > kDwemer).
		{
			IndoorVariation::Input off{};
			off.cellFormId = 0x12345u;
			off.kind = GateRule::Kind::kCave;
			off.year = 201; off.month = 7; off.day = 17; off.hour = 12.0f;
			off.hasCalendarDate = true;
			off.exteriorWeatherFactor = 1.6f;
			off.airCold = 1.0f;
			off.rainy = true;
			off.randomVariation = 0.0f;
			off.weatherCoupling = 0.0f;
			const auto rOff = IndoorVariation::Compute(off);

			IndoorVariation::Input base = off;
			base.randomVariation = 0.35f;
			base.weatherCoupling = 0.30f;
			const auto rDet1 = IndoorVariation::Compute(base);
			const auto rDet2 = IndoorVariation::Compute(base);

			// Midnight continuity (day 17 23.95h vs day 18 0.05h) + smooth 13:00..15:00 transition
			float maxMidnightJump = 0.0f;
			float maxDayStep = 0.0f;
			float minDens = 10.0f, maxDens = 0.0f, minH = 10.0f, maxH = 0.0f;
			for (std::uint32_t cid = 1; cid <= 32; ++cid) {
				IndoorVariation::Input a = base;
				a.cellFormId = cid * 0x9E37u;
				a.day = 17; a.hour = 23.95f;
				IndoorVariation::Input b = a;
				b.day = 18; b.hour = 0.05f;
				const auto ra = IndoorVariation::Compute(a);
				const auto rb = IndoorVariation::Compute(b);
				maxMidnightJump = std::max(maxMidnightJump, std::fabs(ra.densityScale - rb.densityScale));

				float prevD = -1.0f;
				for (int step = 0; step <= 20; ++step) {
					IndoorVariation::Input s = a;
					s.day = 18;
					s.hour = 13.0f + 0.1f * static_cast<float>(step);
					const auto rs = IndoorVariation::Compute(s);
					if (prevD >= 0.0f) {
						maxDayStep = std::max(maxDayStep, std::fabs(rs.densityScale - prevD));
					}
					prevD = rs.densityScale;
					minDens = std::min(minDens, rs.densityScale);
					maxDens = std::max(maxDens, rs.densityScale);
					minH = std::min(minH, rs.heightScale);
					maxH = std::max(maxH, rs.heightScale);
				}
			}

			// Extreme clamp stress test
			IndoorVariation::Input hi = base;
			hi.randomVariation = 1.0f;
			hi.weatherCoupling = 1.0f;
			hi.exteriorWeatherFactor = 4.0f;
			hi.airCold = 1.0f;
			hi.rainy = true;
			IndoorVariation::Input lo = hi;
			lo.exteriorWeatherFactor = 0.0f;
			lo.airCold = 0.0f;
			lo.rainy = false;
			lo.pleasant = true;
			bool clampOk = true;
			for (std::uint32_t cid = 1; cid <= 64; ++cid) {
				hi.cellFormId = lo.cellFormId = cid * 0x101u;
				const auto rHi = IndoorVariation::Compute(hi);
				const auto rLo = IndoorVariation::Compute(lo);
				if (rHi.densityScale < 0.45f || rHi.densityScale > 1.65f || rLo.densityScale < 0.45f || rLo.densityScale > 1.65f ||
				    rHi.heightScale < 0.75f || rHi.heightScale > 1.30f || rLo.heightScale < 0.75f || rLo.heightScale > 1.30f) {
					clampOk = false;
				}
			}
			const float expCave = IndoorVariation::ExposureForKind(GateRule::Kind::kCave);
			const float expCrypt = IndoorVariation::ExposureForKind(GateRule::Kind::kCrypt);
			const float expDwemer = IndoorVariation::ExposureForKind(GateRule::Kind::kDwemer);

			const bool ok = (std::fabs(rOff.densityScale - 1.0f) < 1e-6f) && (std::fabs(rOff.heightScale - 1.0f) < 1e-6f) &&
			                (rDet1.densityScale == rDet2.densityScale) && (rDet1.heightScale == rDet2.heightScale) &&
			                (maxMidnightJump < 0.02f) && (maxDayStep < 0.08f) && (maxDens - minDens > 0.20f) &&
			                clampOk && (expCave > expCrypt) && (expCrypt > expDwemer);
			Check(ok, "indoor variation: deterministic, smooth 13-15h/midnight, spread, safe clamps, kind exposure",
				std::format("off=({:.2f},{:.2f}) midJump={:.4f} dayStep={:.4f} dens=[{:.2f},{:.2f}] h=[{:.2f},{:.2f}] exp=({:.2f}/{:.2f}/{:.2f})",
					rOff.densityScale, rOff.heightScale, maxMidnightJump, maxDayStep, minDens, maxDens, minH, maxH, expCave, expCrypt, expDwemer));
		}

		// 2. WARP GPU 1b reactions (actor + eddy + wakeEvaporate + large-radius fire blast + spell pusher) right next to
		//    a zero-thickness SideBits wall (x=31|32) -> active in room A, 0.000000 leak into room B, plus IndoorBank spatial variation.
		ID3D11Device*        dev = nullptr;
		ID3D11DeviceContext* ctx = nullptr;
		if (!SUCCEEDED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
			Check(false, "indoor 1b & wisps WARP: D3D11CreateDevice", "failed");
			return;
		}
		{
			constexpr int   kN = 64;
			constexpr float kCell = 16.0f;
			WindSim         sim;
			std::string     err;
			if (sim.Create(dev, kN, err, 0)) {
				std::vector<float>         fz(kN * kN, 100.0f);
				std::vector<std::uint32_t> meta(kN * kN, M::PackRgba8(1.0f, 1.0f, 0.0f, M::EncodeMistScale(1.0f)));
				std::vector<std::uint8_t>  side(kN * kN, 0u);
				auto at = [](int x, int y) { return static_cast<std::size_t>(y * kN + x); };
				for (int y = 0; y < kN; ++y) {
					for (int x = 0; x < kN; ++x) {
						const auto t = at(x, y);
						if (x < 8 || x > 55 || y < 8 || y > 55) {
							fz[t] = M::kInvalidFloorZ;
							meta[t] = 0u;
							continue;
						}
						std::uint8_t b = 0;
						if (x == 8) b |= N::kSideW;
						if (x == 55) b |= N::kSideE;
						if (y == 8) b |= N::kSideS;
						if (y == 55) b |= N::kSideN;
						if (x == 31) b |= N::kSideE;
						if (x == 32) b |= N::kSideW;
						side[t] = b;
					}
				}
				GpuIndoorInputs gpu;
				gpu.Create(dev, kN, fz, meta, side);
				sim.Reset(ctx);
				WindShaders::SimCB cb{};
				cb.grid[0] = 0.0f; cb.grid[1] = 0.0f; cb.grid[2] = kCell; cb.grid[3] = static_cast<float>(kN);
				cb.time[0] = 1.0f / 30.0f;
				cb.shift[2] = cb.time[0];
				cb.wind[2] = 0.5f; cb.wind[3] = 0.5f;
				cb.gust[0] = 0.0f; cb.gust[1] = 600.0f; cb.gust[2] = 0.06f; cb.gust[3] = 0.2f;
				cb.pushHead[2] = 1.0f;   // indoorMode = 1
				sim.UpdateIndoorLand(ctx, cb, gpu.floorZSrv, gpu.metaSrv);

				// Place actor drag + wakeEvaporate + walk eddy, large-radius fire blast (r=120u, spans across x=31|32!),
				// and spell pusher right next to the wall at x=30.5*16 in room A.
				cb.counts[0] = 1.0f;   // 1 actor drag
				cb.counts[1] = 1.0f;   // 1 fire blast
				cb.drags[0][0] = 30.5f * kCell; cb.drags[0][1] = 32.5f * kCell;
				cb.drags[0][2] = 120.0f;        cb.drags[0][3] = 180.0f;
				cb.dragSize[0][0] = 1.0f / (64.0f * 64.0f);
				cb.dragSize[0][1] = 0.025f;
				cb.dragSize[0][2] = 12.0f;
				cb.dragSize[0][3] = 120.0f;
				cb.dragParams[0] = 0.6f; cb.dragParams[1] = 8.0f; cb.dragParams[2] = 1.5f; cb.dragParams[3] = 160.0f;

				cb.blasts[0][0] = 30.5f * kCell; cb.blasts[0][1] = 28.5f * kCell;
				cb.blasts[0][2] = 1.0f / (120.0f * 120.0f); cb.blasts[0][3] = 3.0f;
				cb.blastKicks[0][0] = 400.0f; cb.blastKicks[0][1] = 0.0f; cb.blastKicks[0][2] = 2.5f;

				cb.pushHead[0] = 1.0f;   // 1 pusher
				cb.pushHead[1] = 10.0f;  // follow rate
				cb.pushHead[3] = 1.0f;   // 1 walk eddy
				cb.pushers[0][0][0] = 28.5f * kCell; cb.pushers[0][0][1] = 36.5f * kCell;
				cb.pushers[0][0][2] = 30.5f * kCell; cb.pushers[0][0][3] = 36.5f * kCell;
				cb.pushers[0][1][0] = 250.0f; cb.pushers[0][1][1] = 0.0f;
				cb.pushers[0][1][2] = 1.0f / (96.0f * 96.0f); cb.pushers[0][1][3] = 2.0f;
				cb.pushers[0][2][0] = 1.5f; cb.pushers[0][2][1] = 1.0f;
				cb.eddies[0][0] = 30.5f * kCell; cb.eddies[0][1] = 34.5f * kCell;
				cb.eddies[0][2] = 1.0f / (80.0f * 80.0f); cb.eddies[0][3] = 180.0f;

				for (int s = 0; s < 60; ++s) {
					cb.time[1] = static_cast<float>(s + 1) * cb.time[0];
					sim.Step(ctx, cb, nullptr, 6, gpu.sideSrv);
				}
				const auto vx = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 0);
				const auto vy = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 1);
				const auto rho = ReadFloatTex(dev, ctx, sim.FogTexture(), kN, 2, 0);
				const auto del = ReadFloatTex(dev, ctx, sim.FogTexture(), kN, 2, 1);
				float      roomAMaxV = 0.0f, roomAMaxDRho = 0.0f, roomAMaxDel = 0.0f;
				float      roomBMaxV = 0.0f, roomBMaxDRho = 0.0f, roomBMaxDel = 0.0f;
				bool       finite = true;
				for (int y = 8; y <= 55; ++y) {
					for (int x = 8; x <= 55; ++x) {
						const auto t = at(x, y);
						if (!std::isfinite(vx[t]) || !std::isfinite(vy[t]) || !std::isfinite(rho[t]) || !std::isfinite(del[t])) {
							finite = false;
						}
						const float spd = std::hypot(vx[t], vy[t]);
						const float dr = std::fabs(rho[t] - 1.0f);
						if (x <= 31) {
							roomAMaxV = std::max(roomAMaxV, spd);
							roomAMaxDRho = std::max(roomAMaxDRho, dr);
							roomAMaxDel = std::max(roomAMaxDel, std::fabs(del[t]));
						} else {
							roomBMaxV = std::max(roomBMaxV, spd);
							roomBMaxDRho = std::max(roomBMaxDRho, dr);
							roomBMaxDel = std::max(roomBMaxDel, std::fabs(del[t]));
						}
					}
				}
				const bool okWall = finite && roomAMaxV > 5.0f && roomAMaxDRho > 0.05f && roomAMaxDel > 0.05f &&
				                    roomBMaxV == 0.0f && roomBMaxDRho == 0.0f && roomBMaxDel == 0.0f;
				Check(okWall, "indoor 1b WARP: actor+eddy+fire+pusher+wake right next to 0-thick SideBits wall -> 0.000000 leak",
					std::format("roomA(V={:.1f},dRho={:.3f},del={:.3f}) roomB(V={:.6f},dRho={:.6f},del={:.6f}) finite={}",
						roomAMaxV, roomAMaxDRho, roomAMaxDel, roomBMaxV, roomBMaxDRho, roomBMaxDel, finite));

				// 2b. Standalone omnidirectional non-fire explosion (kick=0, evap=0, Blasts.w>0) AND standalone sustained
				//     frost spell (vel=0, evap=0, Pushers[1].w>0) right next to the 0-thick SideBits wall (Codex R2 #3).
				auto runSoloIndoorTest = [&](bool a_isFrost) {
					sim.Reset(ctx);
					WindShaders::SimCB scb{};
					scb.grid[0] = 0.0f; scb.grid[1] = 0.0f; scb.grid[2] = kCell; scb.grid[3] = static_cast<float>(kN);
					scb.time[0] = 1.0f / 30.0f;
					scb.wind[2] = 0.5f; scb.wind[3] = 0.5f;
					scb.gust[0] = 0.0f; scb.gust[1] = 600.0f; scb.gust[2] = 0.06f; scb.gust[3] = 0.2f;
					scb.pushHead[2] = 1.0f;
					sim.UpdateIndoorLand(ctx, scb, gpu.floorZSrv, gpu.metaSrv);
					if (!a_isFrost) {
						scb.counts[1] = 1.0f;
						scb.blasts[0][0] = 30.5f * kCell; scb.blasts[0][1] = 32.5f * kCell;
						scb.blasts[0][2] = 1.0f / (120.0f * 120.0f); scb.blasts[0][3] = 8.0f;   // non-fire blast, kick=0, evap=0
					} else {
						scb.pushHead[0] = 1.0f; scb.pushHead[1] = 10.0f;
						scb.pushers[0][0][0] = 28.5f * kCell; scb.pushers[0][0][1] = 32.5f * kCell;
						scb.pushers[0][0][2] = 30.5f * kCell; scb.pushers[0][0][3] = 32.5f * kCell;
						scb.pushers[0][1][2] = 1.0f / (96.0f * 96.0f);
						scb.pushers[0][1][3] = 6.0f;   // sustained frost shove only (vel=0, evap=0)
						scb.pushers[0][2][1] = 1.0f;
					}
					for (int s = 0; s < 30; ++s) {
						scb.time[1] = static_cast<float>(s + 1) * scb.time[0];
						sim.Step(ctx, scb, nullptr, 6, gpu.sideSrv);
					}
					const auto svx = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 0);
					const auto svy = ReadFloatTex(dev, ctx, sim.VelTexture(), kN, 2, 1);
					const auto srho = ReadFloatTex(dev, ctx, sim.FogTexture(), kN, 2, 0);
					float aV = 0.0f, aR = 0.0f, bV = 0.0f, bR = 0.0f;
					bool  fin = true;
					for (int y = 8; y <= 55; ++y) {
						for (int x = 8; x <= 55; ++x) {
							const auto t = at(x, y);
							if (!std::isfinite(svx[t]) || !std::isfinite(svy[t]) || !std::isfinite(srho[t])) fin = false;
							const float spd = std::hypot(svx[t], svy[t]);
							const float dr = std::fabs(srho[t] - 1.0f);
							if (x <= 31) { aV = std::max(aV, spd); aR = std::max(aR, dr); }
							else         { bV = std::max(bV, spd); bR = std::max(bR, dr); }
						}
					}
					return std::tuple<bool, float, float, float, float>{ fin && aV > 5.0f && aR > 0.01f && bV == 0.0f && bR == 0.0f, aV, aR, bV, bR };
				};
				const auto [okExp, eAV, eAR, eBV, eBR] = runSoloIndoorTest(false);
				const auto [okFrost, fAV, fAR, fBV, fBR] = runSoloIndoorTest(true);
				Check(okExp && okFrost, "indoor 1b solo WARP: non-fire blast & sustained frost both react in room A with 0.000000 wall leak (Codex R2 #3)",
					std::format("blast(A V={:.1f} dR={:.3f}, B={:.6f}/{:.6f}) frost(A V={:.1f} dR={:.3f}, B={:.6f}/{:.6f})",
						eAV, eAR, eBV, eBR, fAV, fAR, fBV, fBR));

				// 3. IndoorBank (LookP.w): Bank=0 uniform across room B vs Bank=0.5 spatially varies W
				sim.BuildColumns(ctx, nullptr, 95.0f, 0.0f, 0.0f, 0.0f, nullptr, { 1.0f, 0.0f, 1.0f, 0.0f },
					{ 0.0f, 0.0f, 0.0f, 0.0f }, { 0, 0, 0, 0 }, { 0.0f, 0, 0, 0.0f }, nullptr, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, 0, true);
				const auto colW0 = ReadFloatTex(dev, ctx, sim.ColumnTexture(), kN, 4, 1);
				sim.BuildColumns(ctx, nullptr, 95.0f, 0.0f, 0.0f, 0.0f, nullptr, { 1.0f, 0.0f, 1.0f, 0.0f },
					{ 0.0f, 0.0f, 0.0f, 0.0f }, { 0, 0, 0, 0 }, { 0.0f, 0, 0, 0.5f }, nullptr, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, 0, true);
				const auto colW1 = ReadFloatTex(dev, ctx, sim.ColumnTexture(), kN, 4, 1);
				float min0 = 1e9f, max0 = 0.0f, min1 = 1e9f, max1 = 0.0f;
				for (int y = 20; y <= 44; ++y) {
					for (int x = 36; x <= 48; ++x) {
						const auto t = at(x, y);
						min0 = std::min(min0, colW0[t]); max0 = std::max(max0, colW0[t]);
						min1 = std::min(min1, colW1[t]); max1 = std::max(max1, colW1[t]);
					}
				}
				const float spread0 = max0 > 1e-6f ? (max0 - min0) / max0 : 0.0f;
				const float spread1 = max1 > 1e-6f ? (max1 - min1) / max1 : 0.0f;
				Check(spread1 > spread0 + 0.05f && min1 > 0.0f, "indoor bank WARP: LookP.w=0.5 creates spatial bank variation over LookP.w=0",
					std::format("spread0={:.4f} [{:.3f},{:.3f}] spread1={:.4f} [{:.3f},{:.3f}]", spread0, min0, max0, spread1, min1, max1));

				gpu.Release();
				sim.Release();
			} else {
				Check(false, "indoor 1b WARP: WindSim::Create", err);
			}
		}
		ctx->Release();
		dev->Release();
	}
}

int RunIndoorFieldChecks(bool a_soak)
{
	g_fail = 0;
	TestSeverioDoorMetaAndSymmetry();
	TestMultiLevelAndRecenter();
	TestLineVisible();
	TestLightMask16();
	TestIndoorWindSimOnWarp(a_soak);
	TestIndoorCarryMapOnWarp();
	TestIndoorRaymarchOnWarp();
	TestPhase123Regressions();
	TestWayBMistReplacement();
	TestIndoorVariationWispsAndReactions();
	return g_fail;
}
