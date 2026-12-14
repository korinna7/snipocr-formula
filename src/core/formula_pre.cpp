// Formula crop preprocessing for plus-M: PaddleX / PIL parity canvas and tensor, plus the direct-resize fallback for oversized crops.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "formula_pre.h"
#include "image.h"
#include "util.h"

void ResizeBilinear(const uint8_t* src, int sw, int sh, uint8_t* dst, int dw,
                           int dh) {
  for (int y = 0; y < dh; ++y) {
    const float fy = (sh == 1) ? 0.f : (y + 0.5f) * sh / dh - 0.5f;
    const int y0 = std::max(0, std::min(sh - 1, (int)std::floor(fy)));
    const int y1 = std::max(0, std::min(sh - 1, y0 + 1));
    const float wy = fy - y0;
    for (int x = 0; x < dw; ++x) {
      const float fx = (sw == 1) ? 0.f : (x + 0.5f) * sw / dw - 0.5f;
      const int x0 = std::max(0, std::min(sw - 1, (int)std::floor(fx)));
      const int x1 = std::max(0, std::min(sw - 1, x0 + 1));
      const float wx = fx - x0;
      for (int c = 0; c < 3; ++c) {
        const float v00 = src[(y0 * sw + x0) * 3 + c];
        const float v10 = src[(y0 * sw + x1) * 3 + c];
        const float v01 = src[(y1 * sw + x0) * 3 + c];
        const float v11 = src[(y1 * sw + x1) * 3 + c];
        const float v = (1 - wy) * ((1 - wx) * v00 + wx * v10) +
                        wy * ((1 - wx) * v01 + wx * v11);
        dst[(y * dw + x) * 3 + c] = (uint8_t)std::clamp((int)std::round(v), 0, 255);
      }
    }
  }
}

// Fallback crop preprocess, used only when the PaddleX path would exceed SNIPOCR_PLUSM_PRE_MAX_MB:
// ink bbox with BT.601 gray, one bilinear resize to the rounded fit-inside size, pad, BT.601
// gray, normalize, NCHW x3. Fills `canvas_out` (out_h*out_w*3 RGB, before normalization) when given.
static std::vector<float> PreprocessOld(const RgbImage& im, int out_h, int out_w,
                                        std::vector<uint8_t>* canvas_out) {
  const int w = im.w, h = im.h;
  const uint8_t* rgb = im.rgb.data();
  uint8_t gmin = 255, gmax = 0;
  std::vector<uint8_t> gray(w * h);
  for (int i = 0; i < w * h; ++i) {
    const int g =
        (int)(0.299f * rgb[i * 3] + 0.587f * rgb[i * 3 + 1] + 0.114f * rgb[i * 3 + 2]);
    gray[i] = (uint8_t)g;
    gmin = std::min(gmin, gray[i]);
    gmax = std::max(gmax, gray[i]);
  }
  int x0 = 0, y0 = 0, x1 = w - 1, y1 = h - 1;
  if (gmax > gmin) {
    x0 = w;
    y0 = h;
    x1 = -1;
    y1 = -1;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const float nrm = (gray[y * w + x] - gmin) * 255.f / (gmax - gmin);
        if (nrm < 200.f) {
          x0 = std::min(x0, x);
          y0 = std::min(y0, y);
          x1 = std::max(x1, x);
          y1 = std::max(y1, y);
        }
      }
    }
    if (x1 < x0) {
      x0 = 0;
      y0 = 0;
      x1 = w - 1;
      y1 = h - 1;
    }
  }
  const int cw = x1 - x0 + 1;
  const int ch = y1 - y0 + 1;
  std::vector<uint8_t> crop(cw * ch * 3);
  for (int y = 0; y < ch; ++y)
    std::memcpy(&crop[(y * cw) * 3], &rgb[((y0 + y) * w + x0) * 3], cw * 3);

  const float scale = std::min((float)out_w / cw, (float)out_h / ch);
  int nw = std::max(1, (int)std::round(cw * scale));
  int nh = std::max(1, (int)std::round(ch * scale));
  nw = std::min(nw, out_w);
  nh = std::min(nh, out_h);
  std::vector<uint8_t> resized(nw * nh * 3);
  ResizeBilinear(crop.data(), cw, ch, resized.data(), nw, nh);

  const int pad_x = (out_w - nw) / 2;
  const int pad_y = (out_h - nh) / 2;
  std::vector<uint8_t> canvas((size_t)out_w * out_h * 3, 0);
  for (int y = 0; y < nh; ++y)
    std::memcpy(&canvas[((pad_y + y) * out_w + pad_x) * 3], &resized[(y * nw) * 3],
                nw * 3);

  if (canvas_out) *canvas_out = canvas;
  const float mean = 0.7931f, stdv = 0.1738f;
  std::vector<float> nchw((size_t)3 * out_h * out_w);
  for (int y = 0; y < out_h; ++y) {
    for (int x = 0; x < out_w; ++x) {
      const uint8_t* p = &canvas[(y * out_w + x) * 3];
      const float g = (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) / 255.f;
      const float v = (g - mean) / stdv;
      const size_t hw = (size_t)y * out_w + x;
      nchw[0 * out_h * out_w + hw] = v;
      nchw[1 * out_h * out_w + hw] = v;
      nchw[2 * out_h * out_w + hw] = v;
    }
  }
  return nchw;
}

// ---- PaddleX formula preprocess (PIL + cv2 parity) -------------------------------------
// PaddleX runs UniMERNetImgDecode, UniMERNetTestTransform and LatexImageFormat for plus-M.
// The image steps use PIL (crop_margin on convert("L"), Image.resize BILINEAR, then
// Image.thumbnail BICUBIC with reducing_gap 2.0). The resampling below is a port of the 8-bit
// RGB path of Pillow's libImaging/Resample.c and Reduce.c (22-bit fixed-point coefficients,
// round half up, the same horizontal/vertical pass order and box-reduce step) so the padded
// uint8 canvas matches PIL bit for bit.
namespace pilx {

struct Img {
  int w = 0, h = 0;
  std::vector<uint8_t> px;  // RGB, row-major, 3 bytes per pixel
};

enum class Filter { kBilinear, kBicubic };

static double FilterWeight(Filter f, double x) {
  if (x < 0.0) x = -x;
  if (f == Filter::kBilinear) return x < 1.0 ? 1.0 - x : 0.0;
  const double a = -0.5;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

constexpr int kPrecisionBits = 32 - 8 - 2;

struct Coeffs {
  int ksize = 0;
  std::vector<int> bounds;  // per output pixel: first source index, tap count
  std::vector<int32_t> kk;  // ksize fixed-point weights per output pixel
};

// precompute_coeffs + normalize_coeffs_8bpc. in0/in1 are float32 like Pillow's box.
static Coeffs PrecomputeCoeffs(int in_size, float in0, float in1, int out_size, Filter f) {
  double filterscale = (double)(in1 - in0) / out_size;
  const double scale = filterscale;
  if (filterscale < 1.0) filterscale = 1.0;
  const double support = (f == Filter::kBilinear ? 1.0 : 2.0) * filterscale;
  Coeffs c;
  c.ksize = (int)std::ceil(support) * 2 + 1;
  c.bounds.assign((size_t)out_size * 2, 0);
  c.kk.assign((size_t)out_size * c.ksize, 0);
  std::vector<double> k((size_t)c.ksize);
  const double inv_filterscale = 1.0 / filterscale;
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = in0 + (xx + 0.5) * scale;
    double ww = 0.0;
    int xmin = (int)(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = (int)(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    std::fill(k.begin(), k.end(), 0.0);
    for (int x = 0; x < xmax; ++x) {
      const double w = FilterWeight(f, (x + xmin - center + 0.5) * inv_filterscale);
      k[x] = w;
      ww += w;
    }
    if (ww != 0.0)
      for (int x = 0; x < xmax; ++x) k[x] /= ww;
    int32_t* out = &c.kk[(size_t)xx * c.ksize];
    for (int x = 0; x < c.ksize; ++x)
      out[x] = k[x] < 0 ? (int32_t)(-0.5 + k[x] * (1 << kPrecisionBits))
                        : (int32_t)(0.5 + k[x] * (1 << kPrecisionBits));
    c.bounds[(size_t)xx * 2] = xmin;
    c.bounds[(size_t)xx * 2 + 1] = xmax;
  }
  return c;
}

static inline uint8_t Clip8(int v) {
  v >>= kPrecisionBits;
  return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

// Horizontal pass over source rows [row0, row0 + rows).
static Img ResampleHorizontal(const Img& in, int row0, int rows, int out_w, const Coeffs& c) {
  Img out;
  out.w = out_w;
  out.h = rows;
  out.px.resize((size_t)out_w * rows * 3);
  for (int y = 0; y < rows; ++y) {
    const uint8_t* src = &in.px[(size_t)(y + row0) * in.w * 3];
    uint8_t* dst = &out.px[(size_t)y * out_w * 3];
    for (int xx = 0; xx < out_w; ++xx) {
      const int xmin = c.bounds[(size_t)xx * 2], xmax = c.bounds[(size_t)xx * 2 + 1];
      const int32_t* k = &c.kk[(size_t)xx * c.ksize];
      int s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
      for (int x = 0; x < xmax; ++x) {
        const uint8_t* p = src + (size_t)(x + xmin) * 3;
        s0 += p[0] * k[x];
        s1 += p[1] * k[x];
        s2 += p[2] * k[x];
      }
      dst[xx * 3 + 0] = Clip8(s0);
      dst[xx * 3 + 1] = Clip8(s1);
      dst[xx * 3 + 2] = Clip8(s2);
    }
  }
  return out;
}

static Img ResampleVertical(const Img& in, int out_h, const Coeffs& c) {
  Img out;
  out.w = in.w;
  out.h = out_h;
  const size_t row = (size_t)in.w * 3;
  out.px.resize(row * out_h);
  std::vector<int> acc(row);
  for (int yy = 0; yy < out_h; ++yy) {
    const int ymin = c.bounds[(size_t)yy * 2], ymax = c.bounds[(size_t)yy * 2 + 1];
    const int32_t* k = &c.kk[(size_t)yy * c.ksize];
    std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
    for (int y = 0; y < ymax; ++y) {
      const uint8_t* src = &in.px[(size_t)(y + ymin) * row];
      const int kv = k[y];
      for (size_t x = 0; x < row; ++x) acc[x] += src[x] * kv;
    }
    uint8_t* dst = &out.px[(size_t)yy * row];
    for (size_t x = 0; x < row; ++x) dst[x] = Clip8(acc[x]);
  }
  return out;
}

// ImagingResampleInner: pass order and the vertical-first rule as in Pillow.
static Img Resample(const Img& in, int xsize, int ysize, Filter f, const float box[4]) {
  const bool need_h = xsize != in.w || box[0] != 0 || box[2] != (float)xsize;
  const bool need_v = ysize != in.h || box[1] != 0 || box[3] != (float)ysize;
  if (!need_h && !need_v) return in;
  const bool horizontal_first = !((in.h - ysize) > 0 && (in.h - ysize) > (in.w - xsize) * 2);
  Coeffs cv, ch;
  int ybox_first = 0, ybox_last = in.h;
  if ((need_h && horizontal_first) || need_v)
    cv = PrecomputeCoeffs(in.h, box[1], box[3], ysize, f);
  if (need_h) {
    if (horizontal_first) {
      ybox_first = cv.bounds[0];
      ybox_last = cv.bounds[(size_t)ysize * 2 - 2] + cv.bounds[(size_t)ysize * 2 - 1];
      if (ybox_first != 0)
        for (int i = 0; i < ysize; ++i) cv.bounds[(size_t)i * 2] -= ybox_first;
    }
    ch = PrecomputeCoeffs(in.w, box[0], box[2], xsize, f);
  }
  if (horizontal_first) {
    if (!need_h) return ResampleVertical(in, ysize, cv);
    Img t = ResampleHorizontal(in, ybox_first, ybox_last - ybox_first, xsize, ch);
    return need_v ? ResampleVertical(t, ysize, cv) : t;
  }
  Img t = ResampleVertical(in, ysize, cv);
  return need_h ? ResampleHorizontal(t, 0, t.h, xsize, ch) : t;
}

// division_UINT32(divider, 8) of Reduce.c, float arithmetic included.
static uint32_t ReduceMultiplier(int divider) {
  const uint32_t max_dividend = (1u << 8) * (uint32_t)divider;
  const float max_int = (float)(1 << 30) * 4.0f;
  return (uint32_t)(max_int / (float)max_dividend);
}

// Image.reduce((xs, ys)) of the whole image: box average, size rounded up, partial boxes at the
// right and bottom edge averaged over their own pixel count.
static Img Reduce(const Img& in, int xs, int ys) {
  Img out;
  out.w = (in.w - 1) / xs + 1;
  out.h = (in.h - 1) / ys + 1;
  out.px.assign((size_t)out.w * out.h * 3, 0);
  auto block = [&](int x0, int x1, int y0, int y1, int ox, int oy) {
    const int n = (x1 - x0) * (y1 - y0);
    const uint32_t mult = ReduceMultiplier(n), amend = (uint32_t)(n / 2);
    uint32_t s[3] = {amend, amend, amend};
    for (int y = y0; y < y1; ++y)
      for (int x = x0; x < x1; ++x) {
        const uint8_t* p = &in.px[((size_t)y * in.w + x) * 3];
        s[0] += p[0];
        s[1] += p[1];
        s[2] += p[2];
      }
    uint8_t* d = &out.px[((size_t)oy * out.w + ox) * 3];
    for (int c = 0; c < 3; ++c) d[c] = (uint8_t)((s[c] * mult) >> 24);
  };
  const int fw = in.w / xs, fh = in.h / ys;
  for (int y = 0; y < fh; ++y)
    for (int x = 0; x < fw; ++x) block(x * xs, x * xs + xs, y * ys, y * ys + ys, x, y);
  if (in.w % xs)
    for (int y = 0; y < fh; ++y) block(fw * xs, in.w, y * ys, y * ys + ys, fw, y);
  if (in.h % ys)
    for (int x = 0; x < fw; ++x) block(x * xs, x * xs + xs, fh * ys, in.h, x, fh);
  if (in.w % xs && in.h % ys) block(fw * xs, in.w, fh * ys, in.h, fw, fh);
  return out;
}

// Image.resize(size, resample, reducing_gap): reducing_gap <= 0 means None.
static Img Resize(const Img& im, int nw, int nh, Filter f, double reducing_gap) {
  if (im.w == nw && im.h == nh) return im;
  float box[4] = {0.f, 0.f, (float)im.w, (float)im.h};
  if (reducing_gap > 0) {
    int fx = (int)((double)im.w / nw / reducing_gap);
    int fy = (int)((double)im.h / nh / reducing_gap);
    if (fx < 1) fx = 1;
    if (fy < 1) fy = 1;
    if (fx > 1 || fy > 1) {
      // _get_safe_box on the full image is the full image; the box shrinks by the factors.
      const Img reduced = Reduce(im, fx, fy);
      box[2] = (float)((double)im.w / fx);
      box[3] = (float)((double)im.h / fy);
      return Resample(reduced, nw, nh, f, box);
    }
  }
  return Resample(im, nw, nh, f, box);
}

// Image.thumbnail((sx, sy)) with the defaults (BICUBIC, reducing_gap 2.0).
static void Thumbnail(Img* im, int sx, int sy) {
  if (sx >= im->w && sy >= im->h) return;
  const double aspect = (double)im->w / im->h;
  int x = sx, y = sy;
  auto round_aspect = [](double number, const std::function<double(int)>& key) {
    const int lo = (int)std::floor(number), hi = (int)std::ceil(number);
    return std::max(key(hi) < key(lo) ? hi : lo, 1);
  };
  if ((double)x / y >= aspect) {
    x = round_aspect(y * aspect, [&](int n) { return std::fabs(aspect - (double)n / y); });
  } else {
    y = round_aspect(x / aspect,
                     [&](int n) { return n == 0 ? 0.0 : std::fabs(aspect - (double)x / n); });
  }
  if (im->w != x || im->h != y) *im = Resize(*im, x, y, Filter::kBicubic, 2.0);
}

}  // namespace pilx

// UniMERNetImgDecode: crop_margin, resize (short edge to min(size), int()), thumbnail, centred
// zero padding. Returns out_h*out_w*3 RGB, or an empty vector when the upscaled intermediate
// would exceed `pre_max_mb` MB, the largest intermediate image (short edge scaled up to the input
// size) the PaddleX path may build (formula tuning pre_max_mb; the caller then falls back to
// PreprocessOld, which resizes straight to the output size).
static std::vector<uint8_t> PaddlexCanvas(const RgbImage& im, int out_h, int out_w, double pre_max_mb) {
  pilx::Img img;
  img.w = im.w;
  img.h = im.h;
  img.px = im.rgb;
  // crop_margin: PIL convert("L"), min-max stretch, ink = stretched value < 200, bounding rect.
  {
    const size_t n = (size_t)im.w * im.h;
    std::vector<uint8_t> gray(n);
    uint8_t gmin = 255, gmax = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint8_t* p = &im.rgb[i * 3];
      gray[i] = (uint8_t)(((uint32_t)p[0] * 19595u + (uint32_t)p[1] * 38470u +
                           (uint32_t)p[2] * 7471u + 0x8000u) >> 16);
      gmin = std::min(gmin, gray[i]);
      gmax = std::max(gmax, gray[i]);
    }
    if (gmax != gmin) {
      int x0 = im.w, y0 = im.h, x1 = -1, y1 = -1;
      const double range = (double)(gmax - gmin);
      for (int y = 0; y < im.h; ++y)
        for (int x = 0; x < im.w; ++x) {
          const double v = (double)(gray[(size_t)y * im.w + x] - gmin) / range * 255.0;
          if (v < 200.0) {
            x0 = std::min(x0, x);
            y0 = std::min(y0, y);
            x1 = std::max(x1, x);
            y1 = std::max(y1, y);
          }
        }
      if (x1 >= x0 && y1 >= y0 && (x0 != 0 || y0 != 0 || x1 != im.w - 1 || y1 != im.h - 1)) {
        pilx::Img c;
        c.w = x1 - x0 + 1;
        c.h = y1 - y0 + 1;
        c.px.resize((size_t)c.w * c.h * 3);
        for (int y = 0; y < c.h; ++y)
          std::memcpy(&c.px[(size_t)y * c.w * 3], &im.rgb[((size_t)(y0 + y) * im.w + x0) * 3],
                      (size_t)c.w * 3);
        img = std::move(c);
      }
    }
  }
  // resize: short edge to min(out_h, out_w), long edge int(short_target * long / short).
  const int target = std::min(out_h, out_w);
  const int64_t lng = std::max(img.w, img.h), shrt = std::min(img.w, img.h);
  const int new_long = (int)((int64_t)target * lng / shrt);
  if ((double)target * (double)new_long * 3.0 > pre_max_mb * 1024.0 * 1024.0) {
    Log("preprocess: " + std::to_string(img.w) + "x" + std::to_string(img.h) +
        " ink crop needs a " + std::to_string(target) + "x" + std::to_string(new_long) +
        " intermediate, above pre_max_mb; using the old resize");
    return {};
  }
  const bool w_short = img.w <= img.h;
  img = pilx::Resize(img, w_short ? target : new_long, w_short ? new_long : target,
                     pilx::Filter::kBilinear, 0.0);
  pilx::Thumbnail(&img, out_w, out_h);
  const int dw = std::max(0, out_w - img.w), dh = std::max(0, out_h - img.h);
  const int pad_x = dw / 2, pad_y = dh / 2;
  std::vector<uint8_t> canvas((size_t)out_w * out_h * 3, 0);
  const int cw = std::min(img.w, out_w), chh = std::min(img.h, out_h);
  for (int y = 0; y < chh; ++y)
    std::memcpy(&canvas[((size_t)(pad_y + y) * out_w + pad_x) * 3], &img.px[(size_t)y * img.w * 3],
                (size_t)cw * 3);
  return canvas;
}

// UniMERNetTestTransform: (x/255 - 0.7931) / 0.1738 per channel in float32, then
// cv2.COLOR_BGR2GRAY on RGB data (R gets 0.114, B gets 0.299; OpenCV's SIMD form
// fma(c2, cr, fma(c0, cb, c1 * cg)), checked bit for bit against cv2 5.0), then three equal
// channels. LatexImageFormat only pads to a multiple of 16 with 1.0 (a no-op for 384).
static std::vector<float> PaddlexTensor(const std::vector<uint8_t>& canvas, int out_h, int out_w) {
  float lut[256];
  const float scale = (float)(1.0 / 255.0);
  for (int v = 0; v < 256; ++v) lut[v] = ((float)v * scale - 0.7931f) / 0.1738f;
  const size_t hw = (size_t)out_h * out_w;
  std::vector<float> nchw(hw * 3);
  for (size_t i = 0; i < hw; ++i) {
    const uint8_t* p = &canvas[i * 3];
    const float g = std::fmaf(lut[p[2]], 0.299f, std::fmaf(lut[p[0]], 0.114f, lut[p[1]] * 0.587f));
    nchw[i] = g;
    nchw[hw + i] = g;
    nchw[2 * hw + i] = g;
  }
  return nchw;
}

// Crop preprocess for plus-M. `canvas_out` (optional) gets the padded uint8 RGB
// image before normalization, for the parity dump.
std::vector<float> Preprocess(const RgbImage& im, int out_h, int out_w, double pre_max_mb,
                                     std::vector<uint8_t>* canvas_out) {
  std::vector<uint8_t> canvas = PaddlexCanvas(im, out_h, out_w, pre_max_mb);
  if (canvas.empty()) return PreprocessOld(im, out_h, out_w, canvas_out);
  std::vector<float> t = PaddlexTensor(canvas, out_h, out_w);
  if (canvas_out) *canvas_out = std::move(canvas);
  return t;
}
