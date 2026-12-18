#include "core/cuda_raii.h"
#include "kernels/attn/window2d.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void HIP_CHECK(hipError_t err) {
  if (err != hipSuccess) { std::fprintf(stderr, "HIP error: %s\n", hipGetErrorString(err)); std::exit(2); }
}

static void require(bool ok, const std::string& message) {
  if (!ok) { std::fprintf(stderr, "FAILED: %s\n", message.c_str()); std::exit(1); }
}

namespace {
using namespace tela;
using tela::attn::window2d::Args;
using tela::attn::window2d::Plane;

struct Box { int lo_y, hi_y, lo_x, hi_x; };

Box query_box(int qy, int qx, int H, int W, int raw_wh, int raw_ww, bool clamp) {
  const int wh = clamp ? std::min(raw_wh, H) : raw_wh;
  const int ww = clamp ? std::min(raw_ww, W) : raw_ww;
  const int half_h = wh >> 1, half_w = ww >> 1;
  if (clamp) {
    const int lo_y = std::max(0, std::min(qy - half_h, H - wh));
    const int lo_x = std::max(0, std::min(qx - half_w, W - ww));
    return {lo_y, std::min(H, lo_y + wh), lo_x, std::min(W, lo_x + ww)};
  }
  const int lo_y = std::max(0, qy - half_h), lo_x = std::max(0, qx - half_w);
  return {lo_y, std::min(H, qy - half_h + wh), lo_x, std::min(W, qx - half_w + ww)};
}

std::vector<__hip_bfloat16> cpu_reference(const Args& a, int D) {
  const int t_q = a.t_q, H = a.height, W = a.width, Hq = a.q_heads, Hkv = a.kv_heads;
  const int gqa = Hq / Hkv;
  const float scale = a.scale > 0.f ? a.scale : 1.f / std::sqrt(float(D));
  const std::size_t plane_elems = std::size_t(H) * W * Hkv * D;
  std::vector<__hip_bfloat16> out(std::size_t(t_q) * H * W * Hq * D, __float2bfloat16_rn(0.f));
  for (int t = 0; t < t_q; ++t) {
    for (int qh = 0; qh < Hq; ++qh) {
      const int kvh = qh / gqa;
      for (int qy = 0; qy < H; ++qy) {
        for (int qx = 0; qx < W; ++qx) {
          std::vector<float> logits, vals;
          std::vector<const __hip_bfloat16*> vptrs;
          const int n_planes = a.num_planes > 0 ? a.num_planes : 1;
          for (int pi = 0; pi < n_planes; ++pi) {
            const __hip_bfloat16* kp = nullptr;
            const __hip_bfloat16* vp = nullptr;
            int rwh = 0, rww = 0;
            if (a.num_planes > 0) {
              kp = a.planes[pi].k; vp = a.planes[pi].v; rwh = a.planes[pi].win_h; rww = a.planes[pi].win_w;
              const Box b = query_box(qy, qx, H, W, rwh, rww, a.clamp);
              for (int ky = b.lo_y; ky < b.hi_y; ++ky) for (int kx = b.lo_x; kx < b.hi_x; ++kx) {
                const std::size_t koff = (std::size_t(ky) * W + kx) * (Hkv * D) + std::size_t(kvh) * D;
                const __hip_bfloat16* qp = a.q + (std::size_t(t) * H * W + std::size_t(qy) * W + qx) * (Hq * D) + std::size_t(qh) * D;
                float dot = 0.f;
                for (int d = 0; d < D; ++d) dot += float(qp[d]) * float(kp[koff + d]);
                logits.push_back(dot * scale);
                vptrs.push_back(vp + koff);
              }
            } else {
              const int last = t + a.past_frames;
              const int p_begin = std::max(0, last - a.temporal_window + 1);
              const Box b = query_box(qy, qx, H, W, a.win_h, a.win_w, a.clamp);
              for (int p = p_begin; p <= last; ++p) {
                if (p < a.past_frames) {
                  kp = a.k_past + std::size_t(p) * plane_elems;
                  vp = a.v_past + std::size_t(p) * plane_elems;
                } else {
                  const int rel = p - a.past_frames;
                  kp = a.k + std::size_t(rel) * plane_elems;
                  vp = a.v + std::size_t(rel) * plane_elems;
                }
                for (int ky = b.lo_y; ky < b.hi_y; ++ky) for (int kx = b.lo_x; kx < b.hi_x; ++kx) {
                  const std::size_t koff = (std::size_t(ky) * W + kx) * (Hkv * D) + std::size_t(kvh) * D;
                  const __hip_bfloat16* qp = a.q + (std::size_t(t) * H * W + std::size_t(qy) * W + qx) * (Hq * D) + std::size_t(qh) * D;
                  float dot = 0.f;
                  for (int d = 0; d < D; ++d) dot += float(qp[d]) * float(kp[koff + d]);
                  logits.push_back(dot * scale);
                  vptrs.push_back(vp + koff);
                }
              }
            }
          }
          float mx = -INFINITY;
          for (float v : logits) mx = std::max(mx, v);
          double den = 0.0;
          std::vector<double> ex(logits.size());
          for (std::size_t i = 0; i < logits.size(); ++i) { ex[i] = std::exp(double(logits[i] - mx)); den += ex[i]; }
          __hip_bfloat16* dst = out.data() + (std::size_t(t) * H * W + std::size_t(qy) * W + qx) * (Hq * D) + std::size_t(qh) * D;
          for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (std::size_t i = 0; i < vptrs.size(); ++i) acc += ex[i] * double(vptrs[i][d]);
            dst[d] = __float2bfloat16_rn(float(acc / den));
          }
        }
      }
    }
  }
  return out;
}

struct DeviceVec {
  __hip_bfloat16* ptr = nullptr;
  std::size_t n = 0;
  explicit DeviceVec(std::size_t count) : n(count) {
    HIP_CHECK(hipMalloc(&ptr, std::max<std::size_t>(1, count) * sizeof(__hip_bfloat16)));
  }
  ~DeviceVec() { if (ptr) (void)hipFree(ptr); }
  DeviceVec(const DeviceVec&) = delete;
  DeviceVec& operator=(const DeviceVec&) = delete;
  void upload(const std::vector<__hip_bfloat16>& src) {
    HIP_CHECK(hipMemcpy(ptr, src.data(), src.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
  }
  void download(std::vector<__hip_bfloat16>& dst) const {
    dst.resize(n);
    HIP_CHECK(hipMemcpy(dst.data(), ptr, n * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
  }
};

void run_case(const char* name, Args a, int D) {
  std::mt19937 rng(1234 + D);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  auto fill = [&](std::size_t n) {
    std::vector<__hip_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
    return v;
  };
  const int H = a.height, W = a.width, Hq = a.q_heads, Hkv = a.kv_heads;
  const std::size_t plane_elems = std::size_t(H) * W * Hkv * D;
  const std::size_t q_elems = std::size_t(a.t_q) * H * W * Hq * D;
  std::vector<__hip_bfloat16> qh = fill(q_elems);
  std::vector<__hip_bfloat16> kh, vh;
  std::vector<__hip_bfloat16> kph, vph;
  DeviceVec dq(q_elems), dout(q_elems), dk(1), dv(1), dkp(1), dvp(1);
  dq.upload(qh);
  a.q = dq.ptr;
  a.out = dout.ptr;
  std::vector<DeviceVec*> owned;
  std::vector<__hip_bfloat16> all_k, all_v;
  if (a.num_planes > 0) {
    all_k.clear(); all_v.clear();
    for (int i = 0; i < a.num_planes; ++i) {
      auto k = fill(plane_elems), v = fill(plane_elems);
      all_k.insert(all_k.end(), k.begin(), k.end());
      all_v.insert(all_v.end(), v.begin(), v.end());
    }
    dk.n = all_k.size(); // not used for deallocation? DeviceVec destructor frees ptr only; allocate new below
    // replace with properly sized vectors
    DeviceVec* kbuf = new DeviceVec(all_k.size());
    DeviceVec* vbuf = new DeviceVec(all_v.size());
    owned.push_back(kbuf); owned.push_back(vbuf);
    kbuf->upload(all_k); vbuf->upload(all_v);
    for (int i = 0; i < a.num_planes; ++i) {
      a.planes[i].k = kbuf->ptr + std::size_t(i) * plane_elems;
      a.planes[i].v = vbuf->ptr + std::size_t(i) * plane_elems;
    }
  } else {
    const int cur_frames = a.t_q;
    all_k = fill(std::size_t(cur_frames) * plane_elems);
    all_v = fill(std::size_t(cur_frames) * plane_elems);
    DeviceVec* kbuf = new DeviceVec(all_k.size());
    DeviceVec* vbuf = new DeviceVec(all_v.size());
    owned.push_back(kbuf); owned.push_back(vbuf);
    kbuf->upload(all_k); vbuf->upload(all_v);
    a.k = kbuf->ptr; a.v = vbuf->ptr;
    if (a.past_frames > 0) {
      kph = fill(std::size_t(a.past_frames) * plane_elems);
      vph = fill(std::size_t(a.past_frames) * plane_elems);
      DeviceVec* kpbuf = new DeviceVec(kph.size());
      DeviceVec* vpbuf = new DeviceVec(vph.size());
      owned.push_back(kpbuf); owned.push_back(vpbuf);
      kpbuf->upload(kph); vpbuf->upload(vph);
      a.k_past = kpbuf->ptr; a.v_past = vpbuf->ptr;
    }
  }
  // Copy plane/current pointers into host vectors for CPU reference (pointers are device).
  // CPU reference cannot dereference device pointers; stage copies.
  if (a.num_planes > 0) {
    // Build CPU args with host copies.
    Args c = a;
    std::vector<std::vector<__hip_bfloat16>> host_k(a.num_planes), host_v(a.num_planes);
    for (int i = 0; i < a.num_planes; ++i) {
      host_k[i].assign(all_k.begin() + std::size_t(i) * plane_elems, all_k.begin() + std::size_t(i + 1) * plane_elems);
      host_v[i].assign(all_v.begin() + std::size_t(i) * plane_elems, all_v.begin() + std::size_t(i + 1) * plane_elems);
      c.planes[i].k = host_k[i].data(); c.planes[i].v = host_v[i].data();
    }
    c.q = qh.data();
    const auto ref = cpu_reference(c, D);
    gpu::Stream st = gpu::Stream::create();
    attn::window2d::attend(a, st.get());
    HIP_CHECK(hipStreamSynchronize(st.get()));
    std::vector<__hip_bfloat16> got;
    dout.download(got);
    float maxdiff = 0.f;
    for (std::size_t i = 0; i < got.size(); ++i) maxdiff = std::max(maxdiff, std::fabs(float(got[i]) - float(ref[i])));
    require(maxdiff < 0.05f, std::string(name) + " mismatch " + std::to_string(maxdiff));
    std::printf("  %-36s max_abs=%.6g\n", name, maxdiff);
  } else {
    Args c = a;
    c.q = qh.data();
    c.k = all_k.data(); c.v = all_v.data();
    c.k_past = kph.empty() ? nullptr : kph.data();
    c.v_past = vph.empty() ? nullptr : vph.data();
    const auto ref = cpu_reference(c, D);
    gpu::Stream st = gpu::Stream::create();
    attn::window2d::attend(a, st.get());
    HIP_CHECK(hipStreamSynchronize(st.get()));
    std::vector<__hip_bfloat16> got;
    dout.download(got);
    float maxdiff = 0.f;
    for (std::size_t i = 0; i < got.size(); ++i) maxdiff = std::max(maxdiff, std::fabs(float(got[i]) - float(ref[i])));
    require(maxdiff < 0.05f, std::string(name) + " mismatch " + std::to_string(maxdiff));
    std::printf("  %-36s max_abs=%.6g\n", name, maxdiff);
  }
  for (DeviceVec* p : owned) delete p;
}

void test_window2d() {
  {
    Args a{};
    a.t_q = 1; a.height = 3; a.width = 5; a.q_heads = 4; a.kv_heads = 1; a.head_dim = 64;
    a.clamp = false; a.num_planes = 2;
    a.planes[0] = {nullptr, nullptr, 3, 3};
    a.planes[1] = {nullptr, nullptr, 5, 3};
    run_case("window2d D64 gqa4 explicit", a, 64);
  }
  {
    Args a{};
    a.t_q = 1; a.height = 2; a.width = 3; a.q_heads = 2; a.kv_heads = 2; a.head_dim = 128;
    a.clamp = true; a.num_planes = 1;
    a.planes[0] = {nullptr, nullptr, 5, 7};
    run_case("window2d D128 explicit clamp", a, 128);
  }
  {
    Args a{};
    a.t_q = 3; a.height = 2; a.width = 3; a.q_heads = 2; a.kv_heads = 2; a.head_dim = 128;
    a.clamp = true; a.num_planes = 0; a.past_frames = 2; a.temporal_window = 4;
    a.win_h = 3; a.win_w = 3;
    run_case("window2d D128 self causal", a, 128);
  }
  {
    Args a{};
    a.t_q = 2; a.height = 3; a.width = 4; a.q_heads = 4; a.kv_heads = 1; a.head_dim = 64;
    a.clamp = false; a.num_planes = 0; a.past_frames = 1; a.temporal_window = 2;
    a.win_h = 2; a.win_w = 5;
    run_case("window2d D64 self clip gqa4", a, 64);
  }
}
}

int main() {
  test_window2d();
  std::printf("RELAYVSR SMOKE OK\n");
  return 0;
}
