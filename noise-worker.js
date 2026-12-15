/**
 * Web Worker for Image Noise Generation, Denoising Algorithms, and Quality Metrics.
 */

function createRng(seed) {
  let t = seed >>> 0;
  return function () {
    t += 0x6D2B79F5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRandom(rng) {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function clampByte(val) {
  return val < 0 ? 0 : val > 255 ? 255 : Math.round(val);
}

function clampCoord(val, max) {
  return val < 0 ? 0 : val >= max ? max - 1 : val;
}

function addNoise(src, width, height, params) {
  const out = new Uint8ClampedArray(src);
  const rng = createRng(params.seed || 12345);
  const len = width * height * 4;
  const useGauss = params.mode === 'gaussian' || params.mode === 'both';
  const useSP = params.mode === 'saltpepper' || params.mode === 'both';

  if (useGauss && (params.gaussSigma > 0 || params.gaussMean !== 0)) {
    const sigma = params.gaussSigma;
    const mean = params.gaussMean;
    const mono = params.gaussMono === 'mono';

    for (let i = 0; i < len; i += 4) {
      if (mono) {
        const n = gaussianRandom(rng) * sigma + mean;
        out[i] = clampByte(out[i] + n);
        out[i + 1] = clampByte(out[i + 1] + n);
        out[i + 2] = clampByte(out[i + 2] + n);
      } else {
        out[i] = clampByte(out[i] + gaussianRandom(rng) * sigma + mean);
        out[i + 1] = clampByte(out[i + 1] + gaussianRandom(rng) * sigma + mean);
        out[i + 2] = clampByte(out[i + 2] + gaussianRandom(rng) * sigma + mean);
      }
    }
  }

  if (useSP && params.spDensity > 0) {
    const prob = params.spDensity / 100;
    const saltShare = params.spRatio / 100;

    for (let i = 0; i < len; i += 4) {
      const r = rng();
      if (r < prob) {
        const isSalt = rng() < saltShare;
        const val = isSalt ? 255 : 0;
        out[i] = val;
        out[i + 1] = val;
        out[i + 2] = val;
      }
    }
  }

  return out;
}

function meanFilter(src, width, height, kernelSize) {
  const out = new Uint8ClampedArray(src.length);
  const radius = Math.floor(kernelSize / 2);

  // Separable 1D horizontal -> vertical pass for O(W*H*K) speed
  const temp = new Float32Array(width * height * 3);

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0, count = 0;
      const xStart = Math.max(0, x - radius);
      const xEnd = Math.min(width - 1, x + radius);
      for (let kx = xStart; kx <= xEnd; kx++) {
        const idx = (rowOff + kx) * 4;
        r += src[idx];
        g += src[idx + 1];
        b += src[idx + 2];
        count++;
      }
      const tIdx = (rowOff + x) * 3;
      temp[tIdx] = r / count;
      temp[tIdx + 1] = g / count;
      temp[tIdx + 2] = b / count;
    }
  }

  for (let y = 0; y < height; y++) {
    const yStart = Math.max(0, y - radius);
    const yEnd = Math.min(height - 1, y + radius);
    const count = yEnd - yStart + 1;
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      for (let ky = yStart; ky <= yEnd; ky++) {
        const tIdx = (ky * width + x) * 3;
        r += temp[tIdx];
        g += temp[tIdx + 1];
        b += temp[tIdx + 2];
      }
      const oIdx = (y * width + x) * 4;
      out[oIdx] = clampByte(r / count);
      out[oIdx + 1] = clampByte(g / count);
      out[oIdx + 2] = clampByte(b / count);
      out[oIdx + 3] = src[oIdx + 3];
    }
  }

  return out;
}

function gaussianFilter(src, width, height, kernelSize, sigma) {
  const out = new Uint8ClampedArray(src.length);
  const radius = Math.floor(kernelSize / 2);
  const kernel = new Float32Array(kernelSize);
  const denom = 2 * sigma * sigma;
  let sum = 0;

  for (let i = -radius; i <= radius; i++) {
    const w = Math.exp(-(i * i) / denom);
    kernel[i + radius] = w;
    sum += w;
  }
  for (let i = 0; i < kernelSize; i++) kernel[i] /= sum;

  const temp = new Float32Array(width * height * 3);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = clampCoord(x + k, width);
        const idx = (y * width + sx) * 4;
        const w = kernel[k + radius];
        r += src[idx] * w;
        g += src[idx + 1] * w;
        b += src[idx + 2] * w;
      }
      const tIdx = (y * width + x) * 3;
      temp[tIdx] = r;
      temp[tIdx + 1] = g;
      temp[tIdx + 2] = b;
    }
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = clampCoord(y + k, height);
        const tIdx = (sy * width + x) * 3;
        const w = kernel[k + radius];
        r += temp[tIdx] * w;
        g += temp[tIdx + 1] * w;
        b += temp[tIdx + 2] * w;
      }
      const oIdx = (y * width + x) * 4;
      out[oIdx] = clampByte(r);
      out[oIdx + 1] = clampByte(g);
      out[oIdx + 2] = clampByte(b);
      out[oIdx + 3] = src[oIdx + 3];
    }
  }

  return out;
}

function medianFilter(src, width, height, kernelSize) {
  const out = new Uint8ClampedArray(src.length);
  const radius = Math.floor(kernelSize / 2);
  const winLen = kernelSize * kernelSize;
  const rArr = new Uint8Array(winLen);
  const gArr = new Uint8Array(winLen);
  const bArr = new Uint8Array(winLen);
  const mid = Math.floor(winLen / 2);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let n = 0;
      for (let dy = -radius; dy <= radius; dy++) {
        const sy = clampCoord(y + dy, height);
        for (let dx = -radius; dx <= radius; dx++) {
          const sx = clampCoord(x + dx, width);
          const idx = (sy * width + sx) * 4;
          rArr[n] = src[idx];
          gArr[n] = src[idx + 1];
          bArr[n] = src[idx + 2];
          n++;
        }
      }
      rArr.sort();
      gArr.sort();
      bArr.sort();

      const oIdx = (y * width + x) * 4;
      out[oIdx] = rArr[mid];
      out[oIdx + 1] = gArr[mid];
      out[oIdx + 2] = bArr[mid];
      out[oIdx + 3] = src[oIdx + 3];
    }
  }

  return out;
}

function bilateralFilter(src, width, height, kernelSize, sigmaS, sigmaR) {
  const out = new Uint8ClampedArray(src.length);
  const radius = Math.floor(kernelSize / 2);
  const twoSigmaS2 = 2 * sigmaS * sigmaS;
  const twoSigmaR2 = 2 * sigmaR * sigmaR;

  // Precompute spatial weights
  const spatialW = new Float32Array(kernelSize * kernelSize);
  for (let dy = -radius; dy <= radius; dy++) {
    for (let dx = -radius; dx <= radius; dx++) {
      spatialW[(dy + radius) * kernelSize + (dx + radius)] = Math.exp(-(dx * dx + dy * dy) / twoSigmaS2);
    }
  }

  // Precompute range weight LUT for squared RGB difference (max = 3 * 255 * 255 = 195075)
  const maxDiffSq = 3 * 255 * 255;
  const rangeLut = new Float32Array(maxDiffSq + 1);
  for (let d = 0; d <= maxDiffSq; d++) {
    rangeLut[d] = Math.exp(-d / twoSigmaR2);
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const cIdx = (y * width + x) * 4;
      const cr = src[cIdx];
      const cg = src[cIdx + 1];
      const cb = src[cIdx + 2];

      let sumR = 0, sumG = 0, sumB = 0, sumW = 0;

      for (let dy = -radius; dy <= radius; dy++) {
        const sy = clampCoord(y + dy, height);
        const wRow = (dy + radius) * kernelSize;
        for (let dx = -radius; dx <= radius; dx++) {
          const sx = clampCoord(x + dx, width);
          const nIdx = (sy * width + sx) * 4;
          const nr = src[nIdx];
          const ng = src[nIdx + 1];
          const nb = src[nIdx + 2];

          const dr = nr - cr;
          const dg = ng - cg;
          const db = nb - cb;
          const diffSq = dr * dr + dg * dg + db * db;
          const w = spatialW[wRow + (dx + radius)] * rangeLut[diffSq];

          sumR += nr * w;
          sumG += ng * w;
          sumB += nb * w;
          sumW += w;
        }
      }

      out[cIdx] = clampByte(sumR / sumW);
      out[cIdx + 1] = clampByte(sumG / sumW);
      out[cIdx + 2] = clampByte(sumB / sumW);
      out[cIdx + 3] = src[cIdx + 3];
    }
  }

  return out;
}

function nonLocalMeans(src, width, height, h, patchRadius, searchRadius) {
  const out = new Uint8ClampedArray(src.length);
  const patchSide = 2 * patchRadius + 1;
  const patchArea3 = patchSide * patchSide * 3;
  const h2 = h * h * patchArea3;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const cIdx = (y * width + x) * 4;
      let sumR = 0, sumG = 0, sumB = 0, sumW = 0;
      let maxW = 0;

      const yMin = Math.max(0, y - searchRadius);
      const yMax = Math.min(height - 1, y + searchRadius);
      const xMin = Math.max(0, x - searchRadius);
      const xMax = Math.min(width - 1, x + searchRadius);

      for (let sy = yMin; sy <= yMax; sy++) {
        for (let sx = xMin; sx <= xMax; sx++) {
          if (sy === y && sx === x) continue;

          let distSq = 0;
          for (let py = -patchRadius; py <= patchRadius; py++) {
            const cy = clampCoord(y + py, height);
            const ny = clampCoord(sy + py, height);
            for (let px = -patchRadius; px <= patchRadius; px++) {
              const cx = clampCoord(x + px, width);
              const nx = clampCoord(sx + px, width);
              const i1 = (cy * width + cx) * 4;
              const i2 = (ny * width + nx) * 4;
              const dr = src[i1] - src[i2];
              const dg = src[i1 + 1] - src[i2 + 1];
              const db = src[i1 + 2] - src[i2 + 2];
              distSq += dr * dr + dg * dg + db * db;
            }
          }

          const w = Math.exp(-distSq / h2);
          if (w > maxW) maxW = w;

          const nIdx = (sy * width + sx) * 4;
          sumR += src[nIdx] * w;
          sumG += src[nIdx + 1] * w;
          sumB += src[nIdx + 2] * w;
          sumW += w;
        }
      }

      // Self-weight equals maxW (standard NLM convention)
      const selfW = maxW > 0 ? maxW : 1;
      sumR += src[cIdx] * selfW;
      sumG += src[cIdx + 1] * selfW;
      sumB += src[cIdx + 2] * selfW;
      sumW += selfW;

      out[cIdx] = clampByte(sumR / sumW);
      out[cIdx + 1] = clampByte(sumG / sumW);
      out[cIdx + 2] = clampByte(sumB / sumW);
      out[cIdx + 3] = src[cIdx + 3];
    }
  }

  return out;
}

function morphFilter(src, width, height, kernelSize, mode) {
  const radius = Math.floor(kernelSize / 2);
  const isMin = mode === 'min';
  const temp = new Uint8ClampedArray(src.length);
  const out = new Uint8ClampedArray(src.length);

  // Separable 1D horizontal pass (rectangular structuring element)
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let r = isMin ? 255 : 0;
      let g = isMin ? 255 : 0;
      let b = isMin ? 255 : 0;
      for (let kx = -radius; kx <= radius; kx++) {
        const sx = clampCoord(x + kx, width);
        const idx = (rowOff + sx) * 4;
        if (isMin) {
          if (src[idx] < r) r = src[idx];
          if (src[idx + 1] < g) g = src[idx + 1];
          if (src[idx + 2] < b) b = src[idx + 2];
        } else {
          if (src[idx] > r) r = src[idx];
          if (src[idx + 1] > g) g = src[idx + 1];
          if (src[idx + 2] > b) b = src[idx + 2];
        }
      }
      const oIdx = (rowOff + x) * 4;
      temp[oIdx] = r;
      temp[oIdx + 1] = g;
      temp[oIdx + 2] = b;
      temp[oIdx + 3] = src[oIdx + 3];
    }
  }

  // 1D vertical pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = isMin ? 255 : 0;
      let g = isMin ? 255 : 0;
      let b = isMin ? 255 : 0;
      for (let ky = -radius; ky <= radius; ky++) {
        const sy = clampCoord(y + ky, height);
        const idx = (sy * width + x) * 4;
        if (isMin) {
          if (temp[idx] < r) r = temp[idx];
          if (temp[idx + 1] < g) g = temp[idx + 1];
          if (temp[idx + 2] < b) b = temp[idx + 2];
        } else {
          if (temp[idx] > r) r = temp[idx];
          if (temp[idx + 1] > g) g = temp[idx + 1];
          if (temp[idx + 2] > b) b = temp[idx + 2];
        }
      }
      const oIdx = (y * width + x) * 4;
      out[oIdx] = r;
      out[oIdx + 1] = g;
      out[oIdx + 2] = b;
      out[oIdx + 3] = temp[oIdx + 3];
    }
  }

  return out;
}

function computeMetrics(imgA, imgB) {
  if (!imgA || !imgB || imgA.length !== imgB.length) return null;
  let sse = 0;
  const pixels = imgA.length / 4;
  for (let i = 0; i < imgA.length; i += 4) {
    const dr = imgA[i] - imgB[i];
    const dg = imgA[i + 1] - imgB[i + 1];
    const db = imgA[i + 2] - imgB[i + 2];
    sse += dr * dr + dg * dg + db * db;
  }
  const mse = sse / (pixels * 3);
  const psnr = mse === 0 ? Infinity : 10 * Math.log10((255 * 255) / mse);
  return { mse, psnr };
}

self.onmessage = function (e) {
  const { jobId, type, width, height, srcBuffer, refBuffer, params } = e.data;
  const t0 = performance.now();
  const src = new Uint8ClampedArray(srcBuffer);
  let result;

  if (type === 'add_noise') {
    result = addNoise(src, width, height, params);
  } else if (type === 'denoise') {
    switch (params.algo) {
      case 'mean':
        result = meanFilter(src, width, height, params.kernel);
        break;
      case 'gaussian':
        result = gaussianFilter(src, width, height, params.kernel, params.gSigma);
        break;
      case 'median':
        result = medianFilter(src, width, height, params.kernel);
        break;
      case 'bilateral':
        result = bilateralFilter(src, width, height, params.kernel, params.bSigmaS, params.bSigmaR);
        break;
      case 'nlm':
        result = nonLocalMeans(src, width, height, params.nlmH, params.nlmPatch, params.nlmSearch);
        break;
      case 'erosion':
        result = morphFilter(src, width, height, params.kernel, 'min');
        break;
      case 'dilation':
        result = morphFilter(src, width, height, params.kernel, 'max');
        break;
      case 'opening': {
        const eroded = morphFilter(src, width, height, params.kernel, 'min');
        result = morphFilter(eroded, width, height, params.kernel, 'max');
        break;
      }
      case 'closing': {
        const dilated = morphFilter(src, width, height, params.kernel, 'max');
        result = morphFilter(dilated, width, height, params.kernel, 'min');
        break;
      }
      default:
        result = new Uint8ClampedArray(src);
    }
  }

  const ref = refBuffer ? new Uint8ClampedArray(refBuffer) : src;
  const metrics = computeMetrics(result, ref);
  const elapsedMs = performance.now() - t0;

  self.postMessage(
    {
      jobId,
      type,
      width,
      height,
      resultBuffer: result.buffer,
      metrics,
      elapsedMs
    },
    [result.buffer]
  );
};
