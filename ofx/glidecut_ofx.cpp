// Glidecut as an OpenFX plugin: hides a jump cut with AI in-between frames.
//
// Transition context: SourceFrom / SourceTo and the host's 0..1 "Transition" value.
//   The two key frames are From at the moment the value is 0 and To at the moment it is
//   1, so footage that was cut out is never shown.
// General context (Natron, Nuke): "Cut frame" is the first frame after the cut and
//   "Frames" the bridge length, planned like engine/glidecut/core.py (centred on the cut).
//   SourceTo may be left unconnected: then SourceFrom is one clip that is already cut.
//
// Engine: RIFE (7-channel ONNX export) through ONNX Runtime on the CPU, else a dissolve.
// Only the OpenFX C headers are used.  onnxruntime is loaded by full path from the bundle:
// Windows ships an older onnxruntime.dll in System32 that must not be picked up.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"

#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxMessage.h"
#include "ofxParam.h"
#include "ofxProperty.h"

namespace fs = std::filesystem;

namespace {

OfxHost *gHost = nullptr;
const OfxPropertySuiteV1 *gProp = nullptr;
const OfxImageEffectSuiteV1 *gEffect = nullptr;
const OfxParameterSuiteV1 *gParam = nullptr;
const OfxMessageSuiteV1 *gMessage = nullptr;
bool gHostIsLinear = false;  // Natron and Nuke hand plugins linear-light pixels

const char *kFrom = kOfxImageEffectTransitionSourceFromClipName;
const char *kTo = kOfxImageEffectTransitionSourceToClipName;
enum Engine { kAuto = 0, kRife = 1, kDissolve = 2 };
enum Colour { kColourAuto = 0, kDisplay = 1, kLinear = 2 };
enum Speed { kFast = 0, kFullSize = 1 };

// Calls f(y) for every y in [y1, y2), split over the CPU cores.  f must not throw.
template <class F> void parallelRows(int y1, int y2, F f) {
  const int n = std::clamp(int(std::thread::hardware_concurrency()), 1, 16);
  auto part = [&](int k) {
    const int64_t rows = std::max(0, y2 - y1);
    for (int y = y1 + int(rows * k / n), end = y1 + int(rows * (k + 1) / n); y < end; ++y) f(y);
  };
  std::vector<std::thread> pool;
  int started = 1;
  try {
    pool.reserve(n);
    for (; started < n; ++started) pool.emplace_back(part, started);
  } catch (...) {  // no more threads to be had: do the rest here
  }
  part(0);
  for (int k = started; k < n; ++k) part(k);
  for (auto &t : pool) t.join();
}

// ------------------------------------------------------------------ files

fs::path binaryDir() {
#ifdef _WIN32
  HMODULE m = nullptr;
  GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                     reinterpret_cast<LPCWSTR>(&binaryDir), &m);
  wchar_t buf[4096];
  DWORD n = GetModuleFileNameW(m, buf, 4096);
  return fs::path(std::wstring(buf, n)).parent_path();
#else
  Dl_info info;
  dladdr(reinterpret_cast<void *>(&binaryDir), &info);
  return fs::absolute(info.dli_fname).parent_path();
#endif
}

// The model: the parameter, then $GLIDECUT_MODEL, then Contents/Resources in the bundle.
fs::path findModel(const std::string &param) {
  std::error_code ec;
  if (!param.empty()) {
    fs::path p = fs::u8path(param);
    return fs::is_regular_file(p, ec) ? p : fs::path();
  }
#ifdef _WIN32
  const wchar_t *env = _wgetenv(L"GLIDECUT_MODEL");
#else
  const char *env = getenv("GLIDECUT_MODEL");
#endif
  if (env && fs::is_regular_file(fs::path(env), ec)) return fs::path(env);
  for (fs::directory_iterator it(binaryDir().parent_path() / "Resources", ec), end; !ec && it != end; it.increment(ec))
    if (it->path().extension() == ".onnx") return it->path();
  return {};
}

// ------------------------------------------------------------------ RIFE

class Rife {
 public:
  explicit Rife(const fs::path &model) : path(model) {
    loadRuntime();
    env = Ort::Env(ORT_LOGGING_LEVEL_ERROR, "glidecut");
    Ort::SessionOptions opt;
    opt.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    // RIFE's last step warps both frames along its motion field and mixes them with a mask.
    // Also asking for those two lets run() analyse a smaller picture and still warp the
    // full-size frames.  Protobuf merges a repeated "graph" field, so the extra outputs can
    // simply be appended to the model file.
    std::ifstream f(model, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const std::string extra = field(12, field(1, kGrid)) + field(12, field(1, kMask));
    const std::string more = bytes + field(7, extra);
    try {
      session = Ort::Session(env, more.data(), more.size(), opt);
      canShrink = true;
    } catch (const Ort::Exception &) {  // another export of RIFE, with other names inside
      session = Ort::Session(env, bytes.data(), bytes.size(), opt);
    }
    Ort::AllocatorWithDefaultOptions a;
    if (session.GetInputCount() != 1) throw std::runtime_error("this RIFE model has an unsupported layout");
    auto info = session.GetInputTypeInfo(0);  // must outlive the view taken from it
    auto ti = info.GetTensorTypeAndShapeInfo();
    auto shape = ti.GetShape();
    if (shape.size() != 4 || shape[1] != 7 || ti.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      throw std::runtime_error("this RIFE model has an unsupported layout (7 float channels needed)");
    in = session.GetInputNameAllocated(0, a).get();
    out = session.GetOutputNameAllocated(0, a).get();
  }

  // How much smaller the picture is that RIFE looks at: 1080p and 4K are both analysed at 960 wide.
  static int shrinkFor(int w, int h, bool fast) {
    const int m = std::max(w, h);
    return !fast || m < 1600 ? 1 : m < 3200 ? 2 : 4;
  }

  // a, b: H*W*4 interleaved, top row first, display-referred 0..1.  RIFE looks at the colour;
  // the alpha is warped along the same motion, or a keyed subject would leave its cut-out behind.
  std::vector<float> run(const std::vector<float> &a, const std::vector<float> &b, int w, int h, float t, bool fast) {
    const int k = canShrink ? shrinkFor(w, h, fast) : 1;
    const int pw = (w + 64 * k - 1) / (64 * k) * 64, ph = (h + 64 * k - 1) / (64 * k) * 64;  // size RIFE sees
    const size_t plane = size_t(pw) * ph;
    std::vector<float> x(plane * 7);
    for (int s = 0; s < 2; ++s) {
      const float *src = (s ? b : a).data();
      parallelRows(0, ph, [&](int y) {
        for (int i = 0; i < pw; ++i) {
          float sum[3] = {0, 0, 0};
          for (int v = 0; v < k; ++v)
            for (int u = 0; u < k; ++u) {
              const float *p = src + (size_t(std::min(y * k + v, h - 1)) * w + std::min(i * k + u, w - 1)) * 4;
              for (int c = 0; c < 3; ++c) sum[c] += p[c];
            }
          for (int c = 0; c < 3; ++c) x[plane * (s * 3 + c) + size_t(y) * pw + i] = sum[c] / (k * k);
        }
      });
    }
    std::fill(x.begin() + plane * 6, x.end(), t);
    const int64_t dims[4] = {1, 7, ph, pw};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto tensor = Ort::Value::CreateTensor<float>(mem, x.data(), x.size(), dims, 4);
    const char *ins[] = {in.c_str()}, *whole[] = {out.c_str()}, *parts[] = {kGrid, kMask};
    auto res = session.Run(Ort::RunOptions{nullptr}, ins, &tensor, 1, canShrink ? parts : whole, canShrink ? 2 : 1);
    auto rs = res[0].GetTensorTypeAndShapeInfo().GetShape();
    const float *y = res[0].GetTensorData<float>();
    std::vector<float> r(size_t(w) * h * 4);
    if (canShrink) {
      auto ms = res[1].GetTensorTypeAndShapeInfo().GetShape();
      if (rs != std::vector<int64_t>{2, 2, ph, pw} || ms != std::vector<int64_t>{1, 1, ph, pw})
        throw std::runtime_error("unexpected RIFE motion size");
      warp(a.data(), b.data(), w, h, k, y, res[1].GetTensorData<float>(), pw, ph, r.data());
      return r;
    }
    if (rs.size() != 4 || rs[1] < 3 || rs[2] < h || rs[3] < w) throw std::runtime_error("unexpected RIFE output size");
    const size_t oplane = size_t(rs[2]) * rs[3];
    // This model hides its motion, so the alpha can only fade; no colour may show outside it.
    parallelRows(0, h, [&](int j) {
      for (int i = 0; i < w; ++i) {
        const size_t p = (size_t(j) * w + i) * 4;
        r[p + 3] = (1 - t) * a[p + 3] + t * b[p + 3];
        for (int c = 0; c < 3; ++c) r[p + c] = std::clamp(y[oplane * c + size_t(j) * rs[3] + i], 0.f, r[p + 3]);
      }
    });
    return r;
  }

  fs::path path;

 private:
  static void loadRuntime() {
    static bool done = false;
    if (done) return;
    using GetBase = const OrtApiBase *(ORT_API_CALL *)();
    GetBase f = nullptr;
#ifdef _WIN32
    HMODULE m = LoadLibraryExW((binaryDir() / L"onnxruntime.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (m) f = reinterpret_cast<GetBase>(GetProcAddress(m, "OrtGetApiBase"));
#else
    void *m = dlopen((binaryDir() / "libonnxruntime.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (m) f = reinterpret_cast<GetBase>(dlsym(m, "OrtGetApiBase"));
#endif
    const OrtApi *api = f ? f()->GetApi(ORT_API_VERSION) : nullptr;
    if (!api) throw std::runtime_error("ONNX Runtime could not be loaded from the Glidecut bundle");
    Ort::InitApi(api);
    done = true;
  }

  static constexpr const char *kGrid = "/Add_8_output_0", *kMask = "/Sigmoid_output_0";

  static std::string field(int number, const std::string &body) {  // one length-delimited protobuf field
    std::string s(1, char(number << 3 | 2));
    size_t n = body.size();
    for (; n > 127; n >>= 7) s += char(n & 127 | 128);
    return s + char(n) + body;
  }

  // Bilinear, edges repeated; `step` floats from one pixel to the next.
  struct Tap {
    size_t i00, i01, i10, i11;
    float w00, w01, w10, w11;
    Tap(float x, float y, int w, int h) {
      x = x > 0 ? std::min(x, float(w - 1)) : 0.f;  // also turns NaN into 0
      y = y > 0 ? std::min(y, float(h - 1)) : 0.f;
      const int x0 = int(x), y0 = int(y), x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
      const float fx = x - x0, fy = y - y0;
      i00 = size_t(y0) * w + x0, i01 = size_t(y0) * w + x1, i10 = size_t(y1) * w + x0, i11 = size_t(y1) * w + x1;
      w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
    }
    float of(const float *p, int step = 1) const {
      return p[i00 * step] * w00 + p[i01 * step] * w01 + p[i10 * step] * w10 + p[i11 * step] * w11;
    }
  };

  // Warp the full-size frames along the motion found at 1/k size and mix them with the mask.
  // grid: where to look in a and in b, [2][x, y][gh][gw], -1..1 from first to last pixel.
  static void warp(const float *a, const float *b, int w, int h, int k, const float *grid, const float *mask, int gw,
                   int gh, float *r) {
    const size_t plane = size_t(gw) * gh;
    std::vector<float> move(plane * 4);  // the same as distances, in full-size pixels
    for (int s = 0; s < 2; ++s)
      parallelRows(0, gh, [&](int y) {
        for (int x = 0; x < gw; ++x) {
          const size_t i = size_t(y) * gw + x;
          move[plane * (s * 2) + i] = ((grid[plane * (s * 2) + i] + 1) * (gw - 1) / 2 - x) * k;
          move[plane * (s * 2 + 1) + i] = ((grid[plane * (s * 2 + 1) + i] + 1) * (gh - 1) / 2 - y) * k;
        }
      });
    parallelRows(0, h, [&](int y) {
      for (int x = 0; x < w; ++x) {
        const Tap g((x + .5f) / k - .5f, (y + .5f) / k - .5f, gw, gh);
        const float m = g.of(mask);
        const Tap pa(x + g.of(&move[0]), y + g.of(&move[plane]), w, h);
        const Tap pb(x + g.of(&move[plane * 2]), y + g.of(&move[plane * 3]), w, h);
        float *d = r + (size_t(y) * w + x) * 4;
        for (int c = 0; c < 4; ++c) d[c] = std::clamp(pa.of(a + c, 4) * m + pb.of(b + c, 4) * (1 - m), 0.f, 1.f);
      }
    });
  }

  bool canShrink = false;
  Ort::Env env{nullptr};
  Ort::Session session{nullptr};
  std::string in, out;
};

// ------------------------------------------------------------------ cache of finished frames

struct Cached {
  uint64_t key;
  std::vector<uint16_t> px;
};
std::mutex gLock;  // guards the model and the cache; RIFE already uses every core
std::unique_ptr<Rife> gRife;
std::list<Cached> gCache;  // most recent first
size_t gCacheBytes = 0;
const size_t kCacheMax = size_t(600) << 20;  // about 36 frames at 1080p

uint64_t hashBytes(const void *p, size_t n, uint64_t h) {
  const char *c = static_cast<const char *>(p);
  for (; n >= 8; c += 8, n -= 8) {
    uint64_t v;
    memcpy(&v, c, 8);
    h = (h ^ v) * 0x9E3779B97F4A7C15ull;
    h ^= h >> 32;
  }
  for (; n; ++c, --n) h = (h ^ uint8_t(*c)) * 0x100000001B3ull;
  return h;
}

std::vector<float> rifeFrame(const fs::path &model, const std::vector<float> &a, const std::vector<float> &b,
                             int w, int h, float t, bool fast) {
  uint64_t key = hashBytes(a.data(), a.size() * 4, 0xCBF29CE484222325ull);
  key = hashBytes(b.data(), b.size() * 4, key);
  const int32_t dims[3] = {w, h, Rife::shrinkFor(w, h, fast)};
  key = hashBytes(dims, sizeof dims, hashBytes(&t, sizeof t, key));
  const auto name = model.u8string();
  key = hashBytes(name.data(), name.size(), key);

  std::lock_guard<std::mutex> g(gLock);
  for (auto it = gCache.begin(); it != gCache.end(); ++it)
    if (it->key == key && it->px.size() == a.size()) {
      gCache.splice(gCache.begin(), gCache, it);
      std::vector<float> r(it->px.size());
      for (size_t i = 0; i < r.size(); ++i) r[i] = it->px[i] / 65535.f;
      return r;
    }
  if (!gRife || gRife->path != model) {
    gRife.reset();
    gRife = std::make_unique<Rife>(model);
  }
  std::vector<float> r = gRife->run(a, b, w, h, t, fast);
  Cached c{key, std::vector<uint16_t>(r.size())};
  for (size_t i = 0; i < r.size(); ++i) c.px[i] = uint16_t(r[i] * 65535.f + .5f);
  gCacheBytes += c.px.size() * 2;
  gCache.push_front(std::move(c));
  while (gCacheBytes > kCacheMax && gCache.size() > 1) {
    gCacheBytes -= gCache.back().px.size() * 2;
    gCache.pop_back();
  }
  return r;
}

// ------------------------------------------------------------------ OFX helpers

std::string getStr(OfxPropertySetHandle p, const char *n) {
  char *s = nullptr;
  return gProp->propGetString(p, n, 0, &s) == kOfxStatOK && s ? s : "";
}
OfxPropertySetHandle effectProps(OfxImageEffectHandle e) {
  OfxPropertySetHandle p = nullptr;
  gEffect->getPropertySet(e, &p);
  return p;
}
bool isTransition(OfxImageEffectHandle e) {
  return getStr(effectProps(e), kOfxImageEffectPropContext) == kOfxImageEffectContextTransition;
}
OfxParamHandle param(OfxImageEffectHandle e, const char *name) {
  OfxParamSetHandle set = nullptr;
  OfxParamHandle h = nullptr;
  gEffect->getParamSet(e, &set);
  gParam->paramGetHandle(set, name, &h, nullptr);
  return h;
}
int getInt(OfxImageEffectHandle e, const char *name, int def) {
  OfxParamHandle h = param(e, name);
  int v = def;
  if (h) gParam->paramGetValue(h, &v);
  return v;
}
OfxImageClipHandle clip(OfxImageEffectHandle e, const char *name, OfxPropertySetHandle *props = nullptr) {
  OfxImageClipHandle c = nullptr;
  gEffect->clipGetHandle(e, name, &c, props);
  return c;
}
bool connected(OfxImageEffectHandle e, const char *name) {
  OfxPropertySetHandle p = nullptr;
  int v = 0;
  if (clip(e, name, &p) && p) gProp->propGetInt(p, kOfxImageClipPropConnected, 0, &v);
  return v != 0;
}
double clampToClip(OfxImageEffectHandle e, const char *name, double t) {
  OfxPropertySetHandle p = nullptr;
  double r[2] = {0, 0};
  if (clip(e, name, &p) && p && gProp->propGetDoubleN(p, kOfxImageEffectPropFrameRange, 2, r) == kOfxStatOK && r[1] > r[0])
    t = std::clamp(t, r[0], r[1]);
  return t;
}
std::string modelParam(OfxImageEffectHandle e) {
  OfxParamHandle h = param(e, "model");
  char *s = nullptr;
  return h && gParam->paramGetValue(h, &s) == kOfxStatOK && s ? s : "";
}

// Set GLIDECUT_LOG to a file name to see what a host asks for and hands over.
template <class... A> void trace(const char *format, A... args) {
  static const char *path = std::getenv("GLIDECUT_LOG");
  static std::mutex m;
  if (!path) return;
  std::lock_guard<std::mutex> lock(m);
  if (FILE *f = std::fopen(path, "a")) {
    std::fprintf(f, format, args...);
    std::fclose(f);
  }
}
void traceRange(OfxImageEffectHandle e, const char *name) {
  OfxPropertySetHandle p = nullptr;
  double r[2] = {0, 0};
  if (clip(e, name, &p) && p) gProp->propGetDoubleN(p, kOfxImageEffectPropFrameRange, 2, r);
  trace("  %s range %g..%g\n", name, r[0], r[1]);
}

// ------------------------------------------------------------------ what to show at one time

struct Plan {
  const char *same = nullptr;  // set: pass this clip through unchanged
  const char *clipA = kFrom, *clipB = kTo;
  double timeA = 0, timeB = 0;
  float t = 0;
};

Plan planAt(OfxImageEffectHandle e, double time) {
  Plan p;
  if (isTransition(e)) {
    OfxParamHandle h = param(e, kOfxImageEffectTransitionParamName);
    double v = 0, next = 0;
    if (h) {
      gParam->paramGetValueAtTime(h, time, &v);
      gParam->paramGetValueAtTime(h, time + 1, &next);
    }
    if (v <= 0 || v >= 1) {
      p.same = v <= 0 ? kFrom : kTo;
      return p;
    }
    // Where is the host's value 0 and 1?  From its slope; at the last frame look backwards.
    double slope = next - v;
    if (slope < 1e-6 || next >= 1) {
      double prev = v;
      gParam->paramGetValueAtTime(h, time - 1, &prev);
      if (v - prev > 1e-6) slope = v - prev;
    }
    if (slope < 1e-6) {
      double d = 0;
      gProp->propGetDouble(effectProps(e), kOfxImageEffectInstancePropEffectDuration, 0, &d);
      slope = 1.0 / std::max(2.0, d);
    }
    // DaVinci Resolve 21 ignores these times in a transition and always hands over the two
    // frames playing at `time`; the morph then runs between two moving clips.
    p.timeA = clampToClip(e, kFrom, std::round(time - v / slope));
    p.timeB = clampToClip(e, kTo, std::round(time + (1 - v) / slope));
    p.t = float(v);
    return p;
  }
  // General: same split as plan_cut() in core.py.
  const int cut = getInt(e, "cutFrame", 1), n = std::max(1, getInt(e, "frames", 6));
  const int start = cut - (n + 1) / 2, end = start + n;
  p.clipB = connected(e, kTo) ? kTo : kFrom;
  if (time < start || time >= end) {
    p.same = time < start ? kFrom : p.clipB;
    return p;
  }
  p.timeA = clampToClip(e, kFrom, start - 1);
  p.timeB = clampToClip(e, p.clipB, end);
  p.t = float((time - start + 1) / (n + 1));
  return p;
}

// ------------------------------------------------------------------ pixels

float toDisplay(float v) { return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f; }
float toLinear(float v) { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); }

struct Image {  // an OFX image, released when it goes out of scope
  OfxPropertySetHandle h = nullptr;
  char *data = nullptr;
  int x1 = 0, y1 = 0, x2 = 0, y2 = 0, row = 0, comps = 0, bytes = 0;
  Image(OfxImageClipHandle c, double time) {
    if (!c || gEffect->clipGetImage(c, time, nullptr, &h) != kOfxStatOK || !h) {
      h = nullptr;
      return;
    }
    int b[4] = {0, 0, 0, 0};
    void *p = nullptr;
    gProp->propGetPointer(h, kOfxImagePropData, 0, &p);
    data = static_cast<char *>(p);
    gProp->propGetIntN(h, kOfxImagePropBounds, 4, b);
    x1 = b[0], y1 = b[1], x2 = b[2], y2 = b[3];
    gProp->propGetInt(h, kOfxImagePropRowBytes, 0, &row);
    const std::string d = getStr(h, kOfxImageEffectPropPixelDepth), c4 = getStr(h, kOfxImageEffectPropComponents);
    bytes = d == kOfxBitDepthFloat ? 4 : d == kOfxBitDepthShort ? 2 : d == kOfxBitDepthByte ? 1 : 0;
    comps = c4 == kOfxImageComponentRGBA ? 4 : c4 == kOfxImageComponentRGB ? 3 : 0;
  }
  ~Image() {
    if (h) gEffect->clipReleaseImage(h);
  }
  Image(const Image &) = delete;
  Image &operator=(const Image &) = delete;
  bool ok() const { return data && comps && bytes; }
  unsigned sum() const {  // tells images apart in the trace
    unsigned v = 2166136261u;
    for (int i = 0; i < 4096 && i < row; ++i) v = (v ^ (unsigned char)data[size_t(hgt() / 2) * row + i]) * 16777619u;
    return v;
  }
  int w() const { return x2 - x1; }
  int hgt() const { return y2 - y1; }
  char *at(int x, int y) const { return data + ptrdiff_t(y - y1) * row + ptrdiff_t(x - x1) * comps * bytes; }
  float get(const char *p, int c) const {
    if (bytes == 4) return reinterpret_cast<const float *>(p)[c];
    if (bytes == 2) return reinterpret_cast<const uint16_t *>(p)[c] / 65535.f;
    return reinterpret_cast<const uint8_t *>(p)[c] / 255.f;
  }
  void set(char *p, int c, float v) const {
    if (bytes == 4)
      reinterpret_cast<float *>(p)[c] = v;
    else if (bytes == 2)
      reinterpret_cast<uint16_t *>(p)[c] = uint16_t(std::clamp(v, 0.f, 1.f) * 65535.f + .5f);
    else
      reinterpret_cast<uint8_t *>(p)[c] = uint8_t(std::clamp(v, 0.f, 1.f) * 255.f + .5f);
  }
};

// RGBA, upright (OFX rows run bottom to top), display-referred, clamped to 0..1.
std::vector<float> readRGBA(const Image &im, bool linear) {
  const int w = im.w(), h = im.hgt();
  std::vector<float> r(size_t(w) * h * 4);
  parallelRows(0, h, [&](int j) {
    float *d = r.data() + size_t(j) * w * 4;
    for (int x = im.x1; x < im.x2; ++x) {
      const char *p = im.at(x, im.y2 - 1 - j);
      for (int c = 0; c < 3; ++c) {
        float v = im.get(p, c);
        v = v > 0 ? std::min(v, 1.f) : 0.f;  // also turns NaN into 0
        *d++ = linear ? toDisplay(v) : v;
      }
      *d++ = im.comps == 4 ? std::clamp(im.get(p, 3), 0.f, 1.f) : 1.f;
    }
  });
  return r;
}

void say(OfxImageEffectHandle e, const std::string &text) {
  if (gMessage) gMessage->message(e, kOfxMessageError, "glidecut", "%s", ("Glidecut: " + text).c_str());
}

// ------------------------------------------------------------------ actions

OfxStatus render(OfxImageEffectHandle e, OfxPropertySetHandle in) {
  double time = 0;
  int win[4];
  gProp->propGetDouble(in, kOfxPropTime, 0, &time);
  gProp->propGetIntN(in, kOfxImageEffectPropRenderWindow, 4, win);
  const Plan plan = planAt(e, time);

  Image out(clip(e, kOfxImageEffectOutputClipName), time);
  if (!out.ok()) return kOfxStatFailed;
  const int wx1 = std::max(win[0], out.x1), wy1 = std::max(win[1], out.y1);
  const int wx2 = std::min(win[2], out.x2), wy2 = std::min(win[3], out.y2);

  if (plan.same) {  // hosts normally skip this through isIdentity
    Image src(clip(e, plan.same), time);
    for (int y = wy1; y < wy2; ++y)
      for (int x = wx1; x < wx2; ++x) {
        const bool in_ = src.ok() && x >= src.x1 && x < src.x2 && y >= src.y1 && y < src.y2;
        const char *s = in_ ? src.at(x, y) : nullptr;
        for (int c = 0; c < out.comps; ++c)
          out.set(out.at(x, y), c, s ? (c < src.comps ? src.get(s, c) : 1.f) : 0.f);
      }
    return kOfxStatOK;
  }

  Image a(clip(e, plan.clipA), plan.timeA), b(clip(e, plan.clipB), plan.timeB);
  if (!a.ok() || !b.ok()) {
    if (gEffect->abort(e)) return kOfxStatOK;
    say(e, "could not read the frames either side of the cut");
    return kOfxStatFailed;
  }
  trace("render time %g t %g wants %s %g, %s %g; first bytes %08x %08x\n", time, plan.t, plan.clipA, plan.timeA,
        plan.clipB, plan.timeB, a.sum(), b.sum());
  traceRange(e, plan.clipA);
  traceRange(e, plan.clipB);
  const int w = a.w(), h = a.hgt();
  if (w != b.w() || h != b.hgt() || w < 1 || h < 1) {
    say(e, "the two sides of the cut have different frame sizes");
    return kOfxStatFailed;
  }

  const int colour = getInt(e, "colour", kColourAuto), engine = getInt(e, "engine", kAuto);
  const bool linear = colour == kLinear || (colour == kColourAuto && gHostIsLinear);
  const std::vector<float> ra = readRGBA(a, linear), rb = readRGBA(b, linear);
  std::vector<float> px;
  if (engine != kDissolve) {
    const fs::path model = findModel(modelParam(e));
    if (!model.empty()) {
      px = rifeFrame(model, ra, rb, w, h, plan.t, getInt(e, "speed", kFast) == kFast);
    } else if (engine == kRife) {
      say(e, "no RIFE model (.onnx) found");
      return kOfxStatFailed;
    }
  }
  if (px.empty()) {
    px.resize(ra.size());
    for (size_t i = 0; i < px.size(); ++i) px[i] = (1 - plan.t) * ra[i] + plan.t * rb[i];
  }

  parallelRows(wy1, wy2, [&](int y) {
    for (int x = wx1; x < wx2; ++x) {
      char *d = out.at(x, y);
      if (x < a.x1 || x >= a.x2 || y < a.y1 || y >= a.y2) {
        for (int c = 0; c < out.comps; ++c) out.set(d, c, 0.f);
        continue;
      }
      const float *s = &px[(size_t(a.y2 - 1 - y) * w + (x - a.x1)) * 4];
      for (int c = 0; c < 3; ++c) out.set(d, c, linear ? toLinear(s[c]) : s[c]);
      if (out.comps == 4) out.set(d, 3, s[3]);
    }
  });
  return kOfxStatOK;
}

OfxStatus isIdentity(OfxImageEffectHandle e, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  double time = 0;
  gProp->propGetDouble(in, kOfxPropTime, 0, &time);
  const Plan p = planAt(e, time);
  if (!p.same) return kOfxStatReplyDefault;
  gProp->propSetString(out, kOfxPropName, 0, p.same);
  gProp->propSetDouble(out, kOfxPropTime, 0, time);
  return kOfxStatOK;
}

OfxStatus framesNeeded(OfxImageEffectHandle e, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  double time = 0;
  gProp->propGetDouble(in, kOfxPropTime, 0, &time);
  const Plan p = planAt(e, time);
  if (p.same) return kOfxStatReplyDefault;
  trace("asked for frames needed at %g: %g and %g\n", time, p.timeA, p.timeB);
  const std::string base = "OfxImageClipPropFrameRange_";
  const double r[4] = {p.timeA, p.timeA, p.timeB, p.timeB};
  if (p.clipA == p.clipB) {
    gProp->propSetDoubleN(out, (base + p.clipA).c_str(), 4, r);
  } else {
    gProp->propSetDoubleN(out, (base + p.clipA).c_str(), 2, r);
    gProp->propSetDoubleN(out, (base + p.clipB).c_str(), 2, r + 2);
  }
  return kOfxStatOK;
}

// The output changes over time even when both inputs are stills: without this a host may
// reuse one rendered frame for the whole bridge (Natron does).
OfxStatus clipPreferences(OfxPropertySetHandle out) {
  gProp->propSetInt(out, kOfxImageEffectFrameVarying, 0, 1);
  return kOfxStatOK;
}

OfxStatus load() {
  gProp = static_cast<const OfxPropertySuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1));
  gEffect = static_cast<const OfxImageEffectSuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1));
  gParam = static_cast<const OfxParameterSuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1));
  gMessage = static_cast<const OfxMessageSuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxMessageSuite, 1));
  if (!gProp || !gEffect || !gParam) return kOfxStatErrMissingHostFeature;
  const std::string host = getStr(gHost->host, kOfxPropName);
  gHostIsLinear = host.find("Natron") != std::string::npos || host.find("nuke") != std::string::npos;
  return kOfxStatOK;
}

OfxStatus describe(OfxImageEffectHandle e) {
  OfxPropertySetHandle p = effectProps(e);
  gProp->propSetString(p, kOfxPropLabel, 0, "Glidecut");
  gProp->propSetString(p, kOfxImageEffectPluginPropGrouping, 0, "Glidecut");
  gProp->propSetString(p, kOfxPropPluginDescription, 0,
                       "Hides a jump cut with AI in-between frames (RIFE), made on the CPU. "
                       "Expect a few seconds per frame at 1080p the first time.");
  gProp->propSetString(p, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextTransition);
  gProp->propSetString(p, kOfxImageEffectPropSupportedContexts, 1, kOfxImageEffectContextGeneral);
  gProp->propSetString(p, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
  gProp->propSetString(p, kOfxImageEffectPropSupportedPixelDepths, 1, kOfxBitDepthShort);
  gProp->propSetString(p, kOfxImageEffectPropSupportedPixelDepths, 2, kOfxBitDepthByte);
  // Not part of OpenFX: the length, in frames, a new transition should have.  FilmCraft reads it;
  // other hosts refuse or ignore it, which is fine.  6 frames are 5 new pictures.
  gProp->propSetDouble(p, "org.filmcraft.PreferredTransitionDuration", 0, 6);
  gProp->propSetInt(p, kOfxImageEffectPropTemporalClipAccess, 0, 1);
  gProp->propSetInt(p, kOfxImageEffectPropSupportsTiles, 0, 0);  // the model needs whole frames
  gProp->propSetInt(p, kOfxImageEffectPropSupportsMultiResolution, 0, 0);
  gProp->propSetInt(p, kOfxImageEffectPluginPropHostFrameThreading, 0, 0);
  gProp->propSetString(p, kOfxImageEffectPluginRenderThreadSafety, 0, kOfxImageEffectRenderFullySafe);
  return kOfxStatOK;
}

void defineClip(OfxImageEffectHandle e, const char *name, const char *label, bool optional) {
  OfxPropertySetHandle p = nullptr;
  if (gEffect->clipDefine(e, name, &p) != kOfxStatOK || !p) return;
  gProp->propSetString(p, kOfxPropLabel, 0, label);
  gProp->propSetString(p, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
  gProp->propSetString(p, kOfxImageEffectPropSupportedComponents, 1, kOfxImageComponentRGB);
  gProp->propSetInt(p, kOfxImageEffectPropTemporalClipAccess, 0, 1);
  gProp->propSetInt(p, kOfxImageEffectPropSupportsTiles, 0, 0);
  if (optional) gProp->propSetInt(p, kOfxImageClipPropOptional, 0, 1);
}

OfxPropertySetHandle defineParam(OfxParamSetHandle set, const char *type, const char *name, const char *label,
                                 const char *hint) {
  OfxPropertySetHandle p = nullptr;
  gParam->paramDefine(set, type, name, &p);
  if (!p) return p;
  gProp->propSetString(p, kOfxPropLabel, 0, label);
  gProp->propSetString(p, kOfxParamPropHint, 0, hint);
  if (strcmp(type, kOfxParamTypeDouble)) gProp->propSetInt(p, kOfxParamPropAnimates, 0, 0);
  return p;
}

void defineInt(OfxParamSetHandle set, const char *name, const char *label, const char *hint, int def, int lo, int hi,
               int showLo, int showHi) {
  if (OfxPropertySetHandle p = defineParam(set, kOfxParamTypeInteger, name, label, hint)) {
    gProp->propSetInt(p, kOfxParamPropDefault, 0, def);
    gProp->propSetInt(p, kOfxParamPropMin, 0, lo);
    gProp->propSetInt(p, kOfxParamPropMax, 0, hi);
    gProp->propSetInt(p, kOfxParamPropDisplayMin, 0, showLo);
    gProp->propSetInt(p, kOfxParamPropDisplayMax, 0, showHi);
  }
}

void defineChoice(OfxParamSetHandle set, const char *name, const char *label, const char *hint,
                  std::initializer_list<const char *> options) {
  if (OfxPropertySetHandle p = defineParam(set, kOfxParamTypeChoice, name, label, hint)) {
    int i = 0;
    for (const char *o : options) gProp->propSetString(p, kOfxParamPropChoiceOption, i++, o);
    gProp->propSetInt(p, kOfxParamPropDefault, 0, 0);
  }
}

OfxStatus describeInContext(OfxImageEffectHandle e, OfxPropertySetHandle in) {
  const bool transition = getStr(in, kOfxImageEffectPropContext) == kOfxImageEffectContextTransition;
  defineClip(e, kFrom, transition ? "From" : "A", false);
  defineClip(e, kTo, transition ? "To" : "B", !transition);
  defineClip(e, kOfxImageEffectOutputClipName, "Output", false);
  OfxParamSetHandle set = nullptr;
  gEffect->getParamSet(e, &set);
  if (transition) {
    defineParam(set, kOfxParamTypeDouble, kOfxImageEffectTransitionParamName, "Transition", "Set by the editor");
  } else {
    defineInt(set, "cutFrame", "Cut frame", "First frame after the cut", 1, -10000000, 10000000, 1, 1000);
    defineInt(set, "frames", "Frames", "How many frames to replace, centred on the cut (4-8 works best)", 6, 1, 48, 1, 24);
  }
  defineChoice(set, "engine", "Engine", "Auto uses the AI when its model is found, else a dissolve",
               {"Auto", "AI (RIFE)", "Dissolve"});
  defineChoice(set, "speed", "AI speed",
               "Fast finds the motion on a smaller copy of the picture, then moves the full-size frames. "
               "Full size is about three times slower and only differs above 1600 pixels",
               {"Fast", "Full size"});
  defineChoice(set, "colour", "Colour",
               "How the editor hands over pixels. Auto: linear light in Natron and Nuke, normal video elsewhere",
               {"Auto", "Normal video", "Linear light"});
  if (OfxPropertySetHandle p = defineParam(set, kOfxParamTypeString, "model", "RIFE model",
                                           "A RIFE .onnx file. Leave empty to use the one that comes with Glidecut")) {
    gProp->propSetString(p, kOfxParamPropStringMode, 0, kOfxParamStringIsFilePath);
    gProp->propSetInt(p, kOfxParamPropStringFilePathExists, 0, 1);
    gProp->propSetString(p, kOfxParamPropDefault, 0, "");
  }
  return kOfxStatOK;
}

OfxStatus mainEntry(const char *action, const void *handle, OfxPropertySetHandle in, OfxPropertySetHandle out) {
  auto e = static_cast<OfxImageEffectHandle>(const_cast<void *>(handle));
  const std::string a = action;
  try {
    if (a == kOfxActionLoad) return load();
    if (a == kOfxActionUnload) {
      std::lock_guard<std::mutex> g(gLock);
      gCache.clear();
      gCacheBytes = 0;
      gRife.reset();
      return kOfxStatOK;
    }
    if (a == kOfxActionDescribe) return describe(e);
    if (a == kOfxImageEffectActionDescribeInContext) return describeInContext(e, in);
    if (a == kOfxActionCreateInstance || a == kOfxActionDestroyInstance) return kOfxStatOK;
    if (a == kOfxImageEffectActionIsIdentity) return isIdentity(e, in, out);
    if (a == kOfxImageEffectActionGetFramesNeeded) return framesNeeded(e, in, out);
    if (a == kOfxImageEffectActionGetClipPreferences) return clipPreferences(out);
    if (a == kOfxImageEffectActionRender) return render(e, in);
  } catch (const std::bad_alloc &) {
    return kOfxStatErrMemory;
  } catch (const std::exception &ex) {
    if (a == kOfxImageEffectActionRender) say(e, ex.what());
    return kOfxStatFailed;
  } catch (...) {
    return kOfxStatErrUnknown;
  }
  return kOfxStatReplyDefault;
}

void setHost(OfxHost *h) { gHost = h; }

OfxPlugin gPlugin = {kOfxImageEffectPluginApi, 1, "com.nangtani.glidecut", 0, 1, setHost, mainEntry};

}  // namespace

// OfxExport only exports on Windows; elsewhere -fvisibility=hidden would hide these two.
#ifdef _WIN32
#define GLIDECUT_EXPORT OfxExport
#else
#define GLIDECUT_EXPORT extern "C" __attribute__((visibility("default")))
#endif
GLIDECUT_EXPORT OfxPlugin *OfxGetPlugin(int nth) { return nth == 0 ? &gPlugin : nullptr; }
GLIDECUT_EXPORT int OfxGetNumberOfPlugins(void) { return 1; }
