#include "PCH.h"

#include "IndoorField.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace IndoorField
{
	namespace
	{
		namespace M = IndoorFieldMath;

		constexpr int kObstacleRecheckTicks = 60;
		constexpr int kFloorCheckEvery = 30;

		template <class T>
		void SafeRelease(T*& a_p)
		{
			if (a_p) {
				a_p->Release();
				a_p = nullptr;
			}
		}

		struct Texture
		{
			ID3D11Texture2D*          tex{ nullptr };
			ID3D11ShaderResourceView* srv{ nullptr };
		};

		void ReleaseTex(Texture& a_t)
		{
			SafeRelease(a_t.srv);
			SafeRelease(a_t.tex);
		}

		bool CreateTex(ID3D11Device* a_dev, int a_n, DXGI_FORMAT a_fmt, Texture& a_out)
		{
			ReleaseTex(a_out);
			D3D11_TEXTURE2D_DESC d{};
			d.Width = d.Height = static_cast<UINT>(a_n);
			d.MipLevels = d.ArraySize = 1;
			d.Format = a_fmt;
			d.SampleDesc.Count = 1;
			d.Usage = D3D11_USAGE_DEFAULT;
			d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
			return SUCCEEDED(a_dev->CreateTexture2D(&d, nullptr, &a_out.tex)) &&
			       SUCCEEDED(a_dev->CreateShaderResourceView(a_out.tex, nullptr, &a_out.srv));
		}

		enum class JobKind
		{
			kNone,
			kFullBuild,
			kReflood,
			kRecenter
		};

		struct WorkerJob
		{
			JobKind                         kind{ JobKind::kNone };
			std::uint64_t                   entryGen{ 0 };
			std::uint64_t                   floorGen{ 0 };
			M::SnapshotInput                snap;
			std::shared_ptr<const M::BuiltGrid> base;
			int                             newStart{ -1 };
			float                           playerX{ 0.0f };
			float                           playerY{ 0.0f };
			bool                            hasWater{ false };
			float                           waterHeight{ -1.0e30f };
			std::vector<M::MistObb>         mistObbs;
			float                           mistSuppression{ 0.6f };
		};

		// Shared state between main thread, worker thread, and render thread.
		// Worker thread runs detached and holds a shared_ptr to WorkerState so process exit / DLL unload never triggers
		// std::terminate or loader-lock deadlocks while still shutting down cleanly when Release() signals stop.
		struct WorkerState
		{
			std::mutex              lock;
			std::condition_variable cv;
			bool                    started{ false };
			bool                    stop{ false };
			bool                    busy{ false };
			WorkerJob               pending;
		};

		std::atomic<std::uint64_t>   g_entryGen{ 1 };
		std::atomic<std::uint64_t>   g_nextFloorGen{ 1 };
		std::shared_ptr<WorkerState> g_workerState = std::make_shared<WorkerState>();

		std::mutex                          g_resultLock;
		std::shared_ptr<const M::BuiltGrid> g_completedForGpu;    // waiting for FogRenderer::Draw upload
		std::shared_ptr<const M::BuiltGrid> g_latestBuilt;        // kept for main-thread floor-switch & recenter checks

		// Main-thread tracking state (TickMainThread only)
		struct MainTrack
		{
			std::uint64_t           entryGen{ 0 };
			std::uint32_t           cellFormId{ 0 };
			bool                    submitted{ false };
			bool                    obstacleChecked{ false };
			int                     ticksSinceSubmit{ 0 };
			int                     ticksSinceFloorCheck{ 0 };
			float                   worldSize{ 0.0f };
			int                     resolution{ 0 };
			float                   mistSuppression{ 0.0f };
			bool                    hasWater{ false };
			float                   waterHeight{ -1.0e30f };
			std::vector<M::MistObb> mistObbs;
			M::FloorSwitchTracker   switcher;
		};
		MainTrack g_main;

		// Render-thread GPU state (UploadIfReady / ConsumeState / Release / UpdateLightMask only)
		Texture                             g_floorZ;
		Texture                             g_floorMeta;
		Texture                             g_sideBits;
		Texture                             g_lightMask;   // N x N R16_UINT: per-texel 16-light visibility mask (t21)
		int                                 g_gpuRes{ 0 };
		GridState                           g_gpuState;
		std::shared_ptr<const M::BuiltGrid> g_gpuBuilt;
		M::LightMaskCache                   g_lightCache;
		std::vector<std::uint16_t>          g_lightMaskBuf;
		bool                                g_lightMaskUploaded{ false };
		bool                                g_pendingRebuilt{ false };
		bool                                g_pendingUploaded{ false };
		int                                 g_pendingShiftDx{ 0 };
		int                                 g_pendingShiftDy{ 0 };

		constexpr std::size_t kRoomTestBudget = 500'000;   // conservative cap (< 1 ms on main thread; Claude review #3)

		int FindRoomIndex(const RE::BSPortalGraph* a_graph, const RE::BSMultiBoundRoom* a_room)
		{
			if (!a_graph || !a_room) return -1;
			for (std::size_t i = 0; i < a_graph->rooms.size(); ++i) {
				if (a_graph->rooms[i].get() == a_room) return static_cast<int>(i);
			}
			return -1;
		}

		// Copies portal-graph room assignments (per navmesh triangle centroid +16 z) and room portal adjacency into POD
		// on the main thread (budget-capped at 4M point tests, matching IndoorProbe.cpp).
		void ReadRoomData(RE::TESObjectCELL* a_cell, const IndoorNav::Snapshot& a_nav, M::SnapshotInput& a_out)
		{
			const auto* loaded = a_cell->GetRuntimeData().loadedData;
			auto*       graph = loaded ? loaded->portalGraph.get() : nullptr;
			if (!graph || graph->rooms.empty()) return;

			const std::size_t roomCount = graph->rooms.size();
			std::size_t       totalTris = 0;
			for (const auto& m : a_nav.meshes) totalTris += m.tris.size();
			if (totalTris == 0 || totalTris * roomCount > kRoomTestBudget) return;

			a_out.roomCount = static_cast<int>(roomCount);
			a_out.meshTriRoom.resize(a_nav.meshes.size());
			for (std::size_t mi = 0; mi < a_nav.meshes.size(); ++mi) {
				const auto& mesh = a_nav.meshes[mi];
				auto&       rooms = a_out.meshTriRoom[mi];
				rooms.assign(mesh.tris.size(), -1);
				for (std::size_t ti = 0; ti < mesh.tris.size(); ++ti) {
					const auto& tri = mesh.tris[ti];
					if ((tri.flags & IndoorNav::kDeleted) != 0) continue;
					if (tri.v[0] >= mesh.verts.size() || tri.v[1] >= mesh.verts.size() || tri.v[2] >= mesh.verts.size()) continue;
					const auto& va = mesh.verts[tri.v[0]];
					const auto& vb = mesh.verts[tri.v[1]];
					const auto& vc = mesh.verts[tri.v[2]];
					const RE::NiPoint3 p{ (va.x + vb.x + vc.x) / 3.0f, (va.y + vb.y + vc.y) / 3.0f, (va.z + vb.z + vc.z) / 3.0f + 16.0f };
					for (std::size_t ri = 0; ri < roomCount; ++ri) {
						auto* room = graph->rooms[ri].get();
						if (room && room->parent && room->QPointWithin(p)) {
							rooms[ti] = static_cast<int>(ri);
							break;
						}
					}
				}
			}
			for (std::size_t ri = 0; ri < roomCount; ++ri) {
				const auto* room = graph->rooms[ri].get();
				if (!room || !room->parent) continue;
				for (const auto* portal : room->portalList) {
					if (!portal) continue;
					const int r0 = FindRoomIndex(graph, portal->entranceRoom);
					const int r1 = FindRoomIndex(graph, portal->exitRoom);
					if (r0 >= 0 && r1 >= 0 && r0 != r1) a_out.roomPortals.emplace_back(r0, r1);
				}
			}
		}

		bool IsMistModelName(std::string_view a_path)
		{
			const auto cut = a_path.find_last_of("\\/");
			std::string file(cut == std::string_view::npos ? a_path : a_path.substr(cut + 1));
			for (auto& c : file) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
			static constexpr std::string_view kPrefixes[] = { "fxmistlow", "fxvolumemist", "fxsmokewetmist", "fxmiststreet" };
			for (const auto p : kPrefixes) {
				if (file.rfind(p, 0) == 0) return true;
			}
			return false;
		}

		// Copies cell navmeshes into pure POD (main thread only); returns false if any array pointer/size changed during read.
		bool ReadNavmeshesSafe(RE::TESObjectCELL* a_cell, IndoorNav::Snapshot& a_out, std::size_t& a_obstacles)
		{
			a_out.meshes.clear();
			a_obstacles = 0;
			const auto* arr = a_cell->GetRuntimeData().navMeshes;
			if (!arr) return true;
			for (const auto& ptr : arr->navMeshes) {
				const RE::NavMesh* nm = ptr.get();
				if (!nm) continue;
				const auto* triData = nm->triangles.data();
				const auto  triSize = nm->triangles.size();
				const auto* vertData = nm->vertices.data();
				const auto  vertSize = nm->vertices.size();
				const auto* edgeData = nm->extraEdgeInfo.data();
				const auto  edgeSize = nm->extraEdgeInfo.size();
				const auto* doorData = nm->doorPortals.data();
				const auto  doorSize = nm->doorPortals.size();
				const auto* closedData = nm->closedDoors.data();
				const auto  closedSize = nm->closedDoors.size();

				IndoorNav::Mesh m;
				m.formId = nm->GetFormID();
				m.verts.reserve(vertSize);
				for (const auto& v : nm->vertices) m.verts.push_back({ v.location.x, v.location.y, v.location.z });
				m.tris.reserve(triSize);
				for (const auto& t : nm->triangles) {
					IndoorNav::Tri out;
					for (int k = 0; k < 3; ++k) {
						out.v[k] = t.vertices[k];
						out.adj[k] = t.triangles[k];
					}
					out.flags = t.triangleFlags.underlying();
					m.tris.push_back(out);
				}
				for (const auto& e : nm->extraEdgeInfo) {
					m.edges.push_back({ static_cast<std::uint32_t>(e.type.underlying()), e.portal.otherMeshID, e.portal.triangle, e.portal.edgeIndex });
				}
				for (const auto& d : nm->doorPortals) m.doorTris.push_back(d.owningTriangleIndex);
				for (const auto& d : nm->closedDoors) m.closedTris.push_back(d.triangleIndex);
				a_obstacles += nm->obstacles.size();

				if (nm->triangles.data() != triData || nm->triangles.size() != triSize ||
					nm->vertices.data() != vertData || nm->vertices.size() != vertSize ||
					nm->extraEdgeInfo.data() != edgeData || nm->extraEdgeInfo.size() != edgeSize ||
					nm->doorPortals.data() != doorData || nm->doorPortals.size() != doorSize ||
					nm->closedDoors.data() != closedData || nm->closedDoors.size() != closedSize) {
					logger::warn("[Indoor] field navmesh {:08X}: changed during read, retrying next tick", m.formId);
					return false;
				}
				a_out.meshes.push_back(std::move(m));
			}
			return true;
		}

		// Quick NavSummary without full triangle copy, for the 60-tick obstacle re-check.
		M::NavSummary ReadNavSummaryQuick(RE::TESObjectCELL* a_cell)
		{
			M::NavSummary s;
			const auto*   arr = a_cell->GetRuntimeData().navMeshes;
			if (!arr) return s;
			for (const auto& ptr : arr->navMeshes) {
				const RE::NavMesh* nm = ptr.get();
				if (!nm) continue;
				s.tris += nm->triangles.size();
				s.verts += nm->vertices.size();
				s.doorPortals += nm->doorPortals.size();
				s.obstacles += nm->obstacles.size();
			}
			return s;
		}

		// Copies active authored mist OBBs into pure POD (holds cell lock only to grab NiPointers).
		std::vector<M::MistObb> ReadMistObbs(RE::TESObjectCELL* a_cell)
		{
			std::vector<RE::NiPointer<RE::TESObjectREFR>> held;
			held.reserve(2048);
			a_cell->ForEachReference([&held](RE::TESObjectREFR* a_ref) {
				held.emplace_back(a_ref);
				return RE::BSContainer::ForEachResult::kContinue;
			});
			std::vector<M::MistObb> out;
			for (const auto& ptr : held) {
				RE::TESObjectREFR* ref = ptr.get();
				if (!ref || ref->IsDisabled() || ref->IsDeleted()) continue;
				auto* base = ref->GetBaseObject();
				if (!base) continue;
				const auto* model = base->As<RE::TESModel>();
				if (!model || !model->GetModel() || !*model->GetModel()) continue;
				if (!IsMistModelName(model->GetModel())) continue;
				const auto* node = ref->Get3D();
				if (node && node->GetAppCulled()) continue;
				M::MistObb o;
				const auto pos = ref->GetPosition();
				const auto ang = ref->GetAngle();
				const auto bmin = ref->GetBoundMin();
				const auto bmax = ref->GetBoundMax();
				o.pos[0] = pos.x; o.pos[1] = pos.y; o.pos[2] = pos.z;
				o.rot[0] = ang.x; o.rot[1] = ang.y; o.rot[2] = ang.z;
				o.bmin[0] = bmin.x; o.bmin[1] = bmin.y; o.bmin[2] = bmin.z;
				o.bmax[0] = bmax.x; o.bmax[1] = bmax.y; o.bmax[2] = bmax.z;
				o.scale = ref->GetScale();
				out.push_back(o);
			}
			return out;
		}

		void WorkerLoop(std::shared_ptr<WorkerState> a_state)
		{
			for (;;) {
				WorkerJob job;
				{
					std::unique_lock lock(a_state->lock);
					a_state->cv.wait(lock, [&] { return a_state->stop || a_state->pending.kind != JobKind::kNone; });
					if (a_state->stop) break;
					job = std::move(a_state->pending);
					a_state->pending = WorkerJob{};
					a_state->busy = true;
				}

				if (job.entryGen == g_entryGen.load(std::memory_order_acquire)) {
					std::shared_ptr<M::BuiltGrid> built;
					if (job.kind == JobKind::kFullBuild) {
						built = std::make_shared<M::BuiltGrid>(M::BuildFromSnapshot(job.snap, job.floorGen));
					} else if (job.kind == JobKind::kReflood && job.base) {
						built = std::make_shared<M::BuiltGrid>(M::RefloodFromGraph(*job.base, job.newStart, job.hasWater, job.waterHeight,
							job.mistObbs, job.mistSuppression, job.floorGen));
					} else if (job.kind == JobKind::kRecenter && job.base) {
						built = std::make_shared<M::BuiltGrid>(M::RecenterGrid(*job.base, job.playerX, job.playerY, job.hasWater, job.waterHeight,
							job.mistObbs, job.mistSuppression, job.floorGen));
					}
					if (built && built->entryGen == g_entryGen.load(std::memory_order_acquire)) {
						const std::scoped_lock rlock(g_resultLock);
						if (built->entryGen == g_entryGen.load(std::memory_order_acquire)) {
							g_completedForGpu = built;
							g_latestBuilt = built;
						}
					}
				}

				{
					const std::scoped_lock lock(a_state->lock);
					a_state->busy = false;
				}
			}
		}

		void SubmitJob(WorkerJob&& a_job)
		{
			auto state = g_workerState;
			const std::scoped_lock lock(state->lock);
			if (!state->started && !state->stop) {
				state->started = true;
				std::thread(WorkerLoop, state).detach();
			}
			state->pending = std::move(a_job);
			state->cv.notify_one();
		}
	}

	std::uint64_t Invalidate()
	{
		const auto next = g_entryGen.fetch_add(1, std::memory_order_acq_rel) + 1;
		{
			const std::scoped_lock lock(g_workerState->lock);
			g_workerState->pending = WorkerJob{};
		}
		{
			const std::scoped_lock rlock(g_resultLock);
			g_completedForGpu.reset();
			g_latestBuilt.reset();
		}
		return next;
	}

	std::uint64_t CurrentGen() { return g_entryGen.load(std::memory_order_acquire); }

	void TickMainThread(RE::TESObjectCELL* a_cell, float a_worldSize, int a_resolution, float a_mistSuppression, float a_recenterDistance)
	{
		if (!a_cell || !a_cell->IsInteriorCell()) return;
		auto* player = RE::PlayerCharacter::GetSingleton();
		if (!player) return;

		const auto          gen = g_entryGen.load(std::memory_order_acquire);
		const std::uint32_t cid = a_cell->GetFormID();
		const auto          ppos = player->GetPosition();

		// Cell change invalidates regardless of submitted state (Claude review #6); settings change invalidates when active
		const bool cellChanged = g_main.entryGen == gen && g_main.cellFormId != 0 && g_main.cellFormId != cid;
		const bool cfgChanged = g_main.entryGen == gen && g_main.submitted &&
		                        (g_main.worldSize != a_worldSize || g_main.resolution != a_resolution || g_main.mistSuppression != a_mistSuppression);
		if (cellChanged || cfgChanged) {
			Invalidate();
			g_main = MainTrack{};
			return;
		}

		if (g_main.entryGen != gen || !g_main.submitted) {
			M::SnapshotInput snap;
			snap.entryGen = gen;
			snap.cellFormId = cid;
			snap.worldSize = a_worldSize;
			snap.resolution = a_resolution;
			snap.mistSuppression = a_mistSuppression;
			snap.playerPos = { ppos.x, ppos.y, ppos.z };
			const auto& rt = a_cell->GetRuntimeData();
			snap.hasWater = a_cell->cellFlags.all(RE::TESObjectCELL::Flag::kHasWater);
			snap.waterHeight = rt.waterHeight;
			if (!ReadNavmeshesSafe(a_cell, snap.nav, snap.obstacleCount)) {
				return;   // changedDuringRead: retry next tick
			}
			ReadRoomData(a_cell, snap.nav, snap);
			snap.mistObbs = ReadMistObbs(a_cell);

			// Preserve obstacleChecked across the one-time 60-tick obstacle rebuild for the same cell entry (in-game fix 2026-12-01)
			const bool wasObstacleChecked = (g_main.entryGen == gen && g_main.cellFormId == cid && g_main.obstacleChecked);
			g_main = MainTrack{};
			g_main.entryGen = gen;
			g_main.cellFormId = cid;
			g_main.submitted = true;
			g_main.obstacleChecked = wasObstacleChecked;
			g_main.worldSize = a_worldSize;
			g_main.resolution = a_resolution;
			g_main.mistSuppression = a_mistSuppression;
			g_main.hasWater = snap.hasWater;
			g_main.waterHeight = snap.waterHeight;
			g_main.mistObbs = snap.mistObbs;
			g_main.switcher.Reset(ppos.z, true);

			WorkerJob job;
			job.kind = JobKind::kFullBuild;
			job.entryGen = gen;
			job.floorGen = g_nextFloorGen.fetch_add(1, std::memory_order_relaxed);
			job.snap = std::move(snap);
			SubmitJob(std::move(job));
			return;
		}

		++g_main.ticksSinceSubmit;
		++g_main.ticksSinceFloorCheck;

		std::shared_ptr<const M::BuiltGrid> cur;
		{
			const std::scoped_lock rlock(g_resultLock);
			if (g_latestBuilt && g_latestBuilt->entryGen == gen) cur = g_latestBuilt;
		}
		if (!cur) return;

		// 60-tick obstacle re-check (once per cell entry, only when obstacles > 0)
		if (!g_main.obstacleChecked && g_main.ticksSinceSubmit >= kObstacleRecheckTicks) {
			g_main.obstacleChecked = true;
			if (cur->navSummary.obstacles > 0) {
				const auto nowSum = ReadNavSummaryQuick(a_cell);
				if (!(nowSum == cur->navSummary)) {
					logger::info("[Indoor] field {:08X}: navmesh obstacle summary changed at 60 ticks (tris {}->{}, obstacles {}->{}), rebuilding once",
						cid, cur->navSummary.tris, nowSum.tris, cur->navSummary.obstacles, nowSum.obstacles);
					g_main.submitted = false;   // next tick re-reads and submits a fresh full build
					return;
				}
			}
		}

		// 30-tick multi-level hysteresis & recenter check (check worker availability before resetting counter)
		if (g_main.ticksSinceFloorCheck < kFloorCheckEvery) return;
		{
			const std::scoped_lock lock(g_workerState->lock);
			if (g_workerState->busy || g_workerState->pending.kind != JobKind::kNone) return;
		}
		const int elapsed = g_main.ticksSinceFloorCheck;
		g_main.ticksSinceFloorCheck = 0;

		const int newStart = g_main.switcher.Check(*cur, ppos.x, ppos.y, ppos.z, elapsed);
		if (newStart >= 0) {
			WorkerJob job;
			job.kind = JobKind::kReflood;
			job.entryGen = gen;
			job.floorGen = g_nextFloorGen.fetch_add(1, std::memory_order_relaxed);
			job.base = cur;
			job.newStart = newStart;
			job.hasWater = g_main.hasWater;
			job.waterHeight = g_main.waterHeight;
			job.mistObbs = g_main.mistObbs;
			job.mistSuppression = g_main.mistSuppression;
			SubmitJob(std::move(job));
			return;
		}

		const float cx = cur->originX + 0.5f * cur->worldSize;
		const float cy = cur->originY + 0.5f * cur->worldSize;
		const float recenter = std::max(a_recenterDistance, cur->texel * 2.0f);
		if (std::fabs(ppos.x - cx) >= recenter || std::fabs(ppos.y - cy) >= recenter) {
			WorkerJob job;
			job.kind = JobKind::kRecenter;
			job.entryGen = gen;
			job.floorGen = g_nextFloorGen.fetch_add(1, std::memory_order_relaxed);
			job.base = cur;
			job.playerX = ppos.x;
			job.playerY = ppos.y;
			job.hasWater = g_main.hasWater;
			job.waterHeight = g_main.waterHeight;
			job.mistObbs = g_main.mistObbs;
			job.mistSuppression = g_main.mistSuppression;
			SubmitJob(std::move(job));
		}
	}

	bool UploadIfReady(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, std::uint64_t a_expectedGen)
	{
		if (!a_device || !a_ctx) return false;
		if (a_expectedGen != g_entryGen.load(std::memory_order_acquire)) {
			g_gpuState.ready = false;
			return false;
		}

		std::shared_ptr<const M::BuiltGrid> pending;
		{
			const std::scoped_lock rlock(g_resultLock);
			if (g_completedForGpu && g_completedForGpu->entryGen == a_expectedGen) {
				pending = std::move(g_completedForGpu);
			}
		}

		if (pending) {
			if (!pending->hasValidFloor || pending->resolution <= 0) {
				g_gpuState = GridState{};
				g_gpuState.entryGen = a_expectedGen;
				g_gpuBuilt.reset();
				g_lightCache.Clear();
				g_lightMaskUploaded = false;
				return false;
			}
			const int n = pending->resolution;
			if (g_gpuRes != n || !g_floorZ.tex || !g_floorMeta.tex || !g_sideBits.tex) {
				ReleaseTex(g_lightMask);
				g_lightCache.Clear();
				g_lightMaskBuf.clear();
				g_lightMaskUploaded = false;
				const bool ok = CreateTex(a_device, n, DXGI_FORMAT_R32_FLOAT, g_floorZ) &&
				                CreateTex(a_device, n, DXGI_FORMAT_R8G8B8A8_UNORM, g_floorMeta) &&
				                CreateTex(a_device, n, DXGI_FORMAT_R8_UINT, g_sideBits);
				if (!ok) {
					ReleaseTex(g_floorZ);
					ReleaseTex(g_floorMeta);
					ReleaseTex(g_sideBits);
					g_gpuRes = 0;
					g_gpuState.ready = false;
					g_gpuBuilt.reset();
					logger::warn("[Indoor] field GPU texture creation failed at resolution {}", n);
					return false;
				}
				g_gpuRes = n;
			}
			a_ctx->UpdateSubresource(g_floorZ.tex, 0, nullptr, pending->floorZ.data(), static_cast<UINT>(n * sizeof(float)), 0);
			a_ctx->UpdateSubresource(g_floorMeta.tex, 0, nullptr, pending->floorMeta.data(), static_cast<UINT>(n * sizeof(std::uint32_t)), 0);
			a_ctx->UpdateSubresource(g_sideBits.tex, 0, nullptr, pending->sideBits.data(), static_cast<UINT>(n * sizeof(std::uint8_t)), 0);

			const bool  firstForGen = !g_gpuState.ready || g_gpuState.entryGen != a_expectedGen || g_gpuState.resolution != n ||
			                          g_gpuState.texel != pending->texel;
			const float prevGpuOriginX = g_gpuState.originX;
			const float prevGpuOriginY = g_gpuState.originY;

			g_gpuBuilt = pending;
			g_lightMaskUploaded = false;   // force fresh mask upload for the new floor grid (Claude review #2)
			g_gpuState.ready = true;
			g_gpuState.entryGen = pending->entryGen;
			g_gpuState.floorGen = pending->floorGen;
			g_gpuState.cellFormId = pending->cellFormId;
			g_gpuState.resolution = n;
			g_gpuState.originX = pending->originX;
			g_gpuState.originY = pending->originY;
			g_gpuState.texel = pending->texel;
			g_gpuState.worldSize = pending->worldSize;
			g_gpuState.minZ = pending->minZ;
			g_gpuState.maxZ = pending->maxZ;

			g_pendingUploaded = true;
			if (firstForGen || !pending->partialUpdate) {
				g_pendingRebuilt = true;
				g_pendingShiftDx = 0;
				g_pendingShiftDy = 0;
			} else {
				// Compute shift directly from the last origin actually uploaded to GPU so skipped intermediate CPU
				// recenters never lose texel offset (GPT review #1)
				const int dx = static_cast<int>(std::lround((pending->originX - prevGpuOriginX) / pending->texel));
				const int dy = static_cast<int>(std::lround((pending->originY - prevGpuOriginY) / pending->texel));
				if (std::abs(dx) >= n || std::abs(dy) >= n) {
					g_pendingRebuilt = true;
					g_pendingShiftDx = 0;
					g_pendingShiftDy = 0;
				} else {
					g_pendingShiftDx += dx;
					g_pendingShiftDy += dy;
				}
			}
		}

		return g_gpuState.ready && g_gpuState.entryGen == a_expectedGen;
	}

	GridState PeekState()
	{
		GridState s = g_gpuState;
		s.rebuilt = g_pendingRebuilt;
		s.uploaded = g_pendingUploaded;
		s.shiftDx = g_pendingShiftDx;
		s.shiftDy = g_pendingShiftDy;
		return s;
	}

	void AcknowledgeState()
	{
		g_pendingRebuilt = false;
		g_pendingUploaded = false;
		g_pendingShiftDx = 0;
		g_pendingShiftDy = 0;
	}

	GridState ConsumeState()
	{
		GridState s = PeekState();
		AcknowledgeState();
		return s;
	}

	bool Ready(std::uint64_t a_expectedGen)
	{
		return g_gpuState.ready && g_gpuState.entryGen == a_expectedGen && a_expectedGen == g_entryGen.load(std::memory_order_acquire);
	}

	ID3D11ShaderResourceView* FloorZSrv() { return g_floorZ.srv; }
	ID3D11ShaderResourceView* FloorMetaSrv() { return g_floorMeta.srv; }
	ID3D11ShaderResourceView* SideBitsSrv() { return g_sideBits.srv; }
	ID3D11ShaderResourceView* LightMaskSrv() { return g_lightMask.srv; }

	bool GroundAtNear(float a_wx, float a_wy, int a_maxRadiusTexels, float& a_outZ, int& a_outAx, int& a_outAy)
	{
		if (!g_gpuBuilt || !g_gpuState.ready) return false;
		return M::FindLightAnchorTexel(*g_gpuBuilt, a_wx, a_wy, a_maxRadiusTexels, a_outZ, a_outAx, a_outAy);
	}

	int LookupLightRooms(const RE::TESObjectCELL* a_cell, const RE::BSLight* a_bs, std::array<int, 4>& a_outRooms)
	{
		a_outRooms = { -1, -1, -1, -1 };
		if (!a_cell || !a_bs) return 0;
		const auto* loaded = a_cell->GetRuntimeData().loadedData;
		const auto* graph = loaded ? loaded->portalGraph.get() : nullptr;
		if (!graph || a_bs->portalGraph != graph) return 0;
		int count = 0;
		for (const auto* room : a_bs->rooms) {
			if (count >= M::LightQuery::kMaxRooms) break;
			const int idx = FindRoomIndex(graph, room);
			if (idx >= 0) a_outRooms[static_cast<std::size_t>(count++)] = idx;
		}
		return count;
	}

	bool UpdateLightMask(ID3D11Device* a_device, ID3D11DeviceContext* a_ctx, const std::vector<IndoorFieldMath::LightQuery>& a_lights, float a_reach)
	{
		if (!a_device || !a_ctx || !g_gpuBuilt || !g_gpuState.ready || g_gpuRes <= 0) return false;
		const int n = g_gpuRes;
		bool      createdNow = false;
		if (!g_lightMask.tex) {
			if (!CreateTex(a_device, n, DXGI_FORMAT_R16_UINT, g_lightMask)) {
				ReleaseTex(g_lightMask);
				g_lightMaskUploaded = false;
				return false;
			}
			createdNow = true;
			g_lightMaskUploaded = false;
		}
		const bool changed = g_lightCache.Update(*g_gpuBuilt, a_lights, a_reach, g_lightMaskBuf);
		if (g_lightMaskBuf.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(n)) {
			return false;
		}
		if (changed || createdNow || !g_lightMaskUploaded) {
			a_ctx->UpdateSubresource(g_lightMask.tex, 0, nullptr, g_lightMaskBuf.data(), static_cast<UINT>(n * sizeof(std::uint16_t)), 0);
			g_lightMaskUploaded = true;
		}
		return g_lightMask.srv != nullptr && g_lightMaskUploaded;
	}

	LightMaskStats GetLightMaskStats()
	{
		return LightMaskStats{ g_lightCache.cacheHits, g_lightCache.cacheMisses, g_lightCache.repacks, g_lightCache.entries.size() };
	}

	void Release()
	{
		Invalidate();
		{
			const std::scoped_lock lock(g_workerState->lock);
			g_workerState->stop = true;
			g_workerState->cv.notify_all();
		}
		g_workerState = std::make_shared<WorkerState>();
		ReleaseTex(g_floorZ);
		ReleaseTex(g_floorMeta);
		ReleaseTex(g_sideBits);
		ReleaseTex(g_lightMask);
		g_gpuBuilt.reset();
		g_lightCache.Clear();
		g_lightMaskBuf.clear();
		g_lightMaskUploaded = false;
		g_gpuRes = 0;
		g_gpuState = GridState{};
		g_pendingRebuilt = false;
		g_pendingUploaded = false;
		g_pendingShiftDx = g_pendingShiftDy = 0;
	}
}
