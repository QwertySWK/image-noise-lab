(() => {
  'use strict';

  // DOM Elements
  const tabBtns = document.querySelectorAll('.tab-btn');
  const panels = {
    noise: document.getElementById('panel-noise'),
    denoise: document.getElementById('panel-denoise')
  };

  const sampleSelect = document.getElementById('sample-select');
  const fileInput = document.getElementById('file-input');
  const viewport = document.getElementById('viewport');
  const dropOverlay = document.getElementById('drop-overlay');
  const processingOverlay = document.getElementById('processing-overlay');
  const processingText = document.getElementById('processing-text');

  // Noise Generator Controls
  const noiseTypeBtns = document.querySelectorAll('#noise-type-group .seg-btn');
  const gaussianControls = document.getElementById('gaussian-controls');
  const spControls = document.getElementById('sp-controls');
  const gaussSigma = document.getElementById('gauss-sigma');
  const gaussSigmaVal = document.getElementById('gauss-sigma-val');
  const gaussMean = document.getElementById('gauss-mean');
  const gaussMeanVal = document.getElementById('gauss-mean-val');
  const gaussMono = document.getElementById('gauss-mono');
  const spDensity = document.getElementById('sp-density');
  const spDensityVal = document.getElementById('sp-density-val');
  const spRatio = document.getElementById('sp-ratio');
  const spRatioVal = document.getElementById('sp-ratio-val');
  const rerollNoiseBtn = document.getElementById('reroll-noise-btn');
  const sendToDenoiserBtn = document.getElementById('send-to-denoiser-btn');

  // Denoiser Controls
  const denoiseSourceText = document.getElementById('denoise-source-text');
  const resetGroundTruthBtn = document.getElementById('reset-ground-truth-btn');
  const denoiseAlgo = document.getElementById('denoise-algo');
  const algoHint = document.getElementById('algo-hint');
  const fieldKernel = document.getElementById('field-kernel');
  const fieldGSigma = document.getElementById('field-gsigma');
  const fieldBSigmaS = document.getElementById('field-bsigma-s');
  const fieldBSigmaR = document.getElementById('field-bsigma-r');
  const fieldNlmH = document.getElementById('field-nlm-h');
  const fieldNlmPatch = document.getElementById('field-nlm-patch');
  const fieldNlmSearch = document.getElementById('field-nlm-search');

  const denoiseKernel = document.getElementById('denoise-kernel');
  const denoiseKernelVal = document.getElementById('denoise-kernel-val');
  const denoiseGSigma = document.getElementById('denoise-gsigma');
  const denoiseGSigmaVal = document.getElementById('denoise-gsigma-val');
  const denoiseBSigmaS = document.getElementById('denoise-bsigma-s');
  const denoiseBSigmaSVal = document.getElementById('denoise-bsigma-s-val');
  const denoiseBSigmaR = document.getElementById('denoise-bsigma-r');
  const denoiseBSigmaRVal = document.getElementById('denoise-bsigma-r-val');
  const denoiseNlmH = document.getElementById('denoise-nlm-h');
  const denoiseNlmHVal = document.getElementById('denoise-nlm-h-val');
  const denoiseNlmPatch = document.getElementById('denoise-nlm-patch');
  const denoiseNlmPatchVal = document.getElementById('denoise-nlm-patch-val');
  const denoiseNlmSearch = document.getElementById('denoise-nlm-search');
  const denoiseNlmSearchVal = document.getElementById('denoise-nlm-search-val');
  const applyDenoiseBtn = document.getElementById('apply-denoise-btn');

  // Download Controls
  const imageDimsBadge = document.getElementById('image-dims-badge');
  const exportFormat = document.getElementById('export-format');
  const exportQualityWrap = document.getElementById('export-quality-wrap');
  const exportQuality = document.getElementById('export-quality');
  const exportQualityVal = document.getElementById('export-quality-val');
  const downloadBtn = document.getElementById('download-btn');

  // Preview & Zoom Controls
  const viewBtns = document.querySelectorAll('.view-btn');
  const canvasStage = document.getElementById('canvas-stage');
  const sideStage = document.getElementById('side-stage');
  const zoomWrapper = document.getElementById('zoom-wrapper');
  const splitContainer = document.getElementById('split-container');
  const afterClip = document.getElementById('after-clip');
  const splitDivider = document.getElementById('split-divider');
  const labelBefore = document.getElementById('label-before');
  const labelAfter = document.getElementById('label-after');

  const canvasBefore = document.getElementById('canvas-before');
  const canvasAfter = document.getElementById('canvas-after');
  const canvasSideBefore = document.getElementById('canvas-side-before');
  const canvasSideAfter = document.getElementById('canvas-side-after');

  const zoomOutBtn = document.getElementById('zoom-out-btn');
  const zoomInBtn = document.getElementById('zoom-in-btn');
  const zoomFitBtn = document.getElementById('zoom-fit-btn');
  const zoom100Btn = document.getElementById('zoom-100-btn');
  const zoomLabel = document.getElementById('zoom-label');

  // Metrics
  const metricPsnr = document.getElementById('metric-psnr');
  const metricMse = document.getElementById('metric-mse');
  const metricTime = document.getElementById('metric-time');

  // State
  const state = {
    activeTab: 'noise',
    noiseMode: 'gaussian',
    noiseSeed: 202612,
    viewMode: 'split',
    splitRatio: 0.5,
    zoom: 1,
    isFit: true,
    panX: 0,
    panY: 0,
    width: 0,
    height: 0,
    sourceLabel: 'ภาพตัวอย่าง (Studio Shapes)',
    // Uint8ClampedArray buffers
    cleanData: null,      // Original loaded/sample image
    noisyData: null,      // Latest output from Noise Generator
    denoiseInput: null,   // Input to Denoiser (either cleanData or noisyData from pipeline)
    denoiseFromPipeline: false,
    afterData: null,      // Currently displayed "After" image
    jobId: 0,
    activeJobId: 0,
    debounceTimer: null
  };

  const ALGO_HINTS = {
    mean: 'หาค่าเฉลี่ยของพิกเซลรอบข้าง ลด Gaussian noise ได้เร็ว แต่ทำให้ขอบภาพเบลอลง',
    gaussian: 'ถ่วงน้ำหนักตามระยะห่างแบบระฆังคว่ำ (Gaussian) เนียนกว่า Mean เล็กน้อย',
    median: 'เลือกค่ากลางของพิกเซล เหมาะที่สุดสำหรับ Salt & Pepper Noise โดยไม่เบลอขอบมาก',
    bilateral: 'ลด Noise พร้อมรักษาความคมของขอบภาพ โดยพิจารณาทั้งระยะห่างและความต่างของสี',
    nlm: 'เทียบแพทช์ภาพที่คล้ายกันทั่วบริเวณ ลด Gaussian Noise ได้เนียนและเก็บรายละเอียดได้ดีมาก (อาจใช้เวลาประมวลผลนานกว่าวิธีอื่น)',
    erosion: 'แทนที่พิกเซลด้วยค่าต่ำสุด (Min) ใน Kernel — ทำให้ส่วนสว่างหดลง ช่วยลบจุดขาว (Salt) แต่ภาพจะมืดลงและส่วนสว่างบางลง',
    dilation: 'แทนที่พิกเซลด้วยค่าสูงสุด (Max) ใน Kernel — ทำให้ส่วนสว่างขยายขึ้น ช่วยอุดจุดดำ (Pepper) แต่ภาพจะสว่างขึ้นและส่วนสว่างหนาขึ้น',
    opening: 'ทำ Erosion แล้วตามด้วย Dilation — กำจัดจุดรบกวนสีขาว (Salt) โดยยังคงขนาดของวัตถุและระดับแสงโดยรวมไว้',
    closing: 'ทำ Dilation แล้วตามด้วย Erosion — อุดจุดรบกวนสีดำ (Pepper) โดยยังคงขนาดของวัตถุและระดับแสงโดยรวมไว้'
  };

  // Web Worker setup
  let worker = null;
  function initWorker() {
    try {
      worker = new Worker('noise-worker.js');
      worker.onmessage = handleWorkerMessage;
      worker.onerror = (err) => {
        console.error('Worker error:', err);
        hideProcessing();
      };
    } catch (err) {
      console.error('Failed to initialize Web Worker:', err);
      alert('ไม่สามารถเปิด Web Worker ได้ กรุณาเปิดผ่าน Local Server (เช่น http://localhost) แทนการเปิดไฟล์ตรงๆ');
    }
  }

  function showProcessing(text = 'กำลังประมวลผล...') {
    processingText.textContent = text;
    processingOverlay.classList.remove('hidden');
  }

  function hideProcessing() {
    processingOverlay.classList.add('hidden');
  }

  function handleWorkerMessage(e) {
    const { jobId, type, width, height, resultBuffer, metrics, elapsedMs } = e.data;
    if (jobId !== state.activeJobId) return; // Discard stale job

    hideProcessing();
    const result = new Uint8ClampedArray(resultBuffer);
    state.afterData = result;

    if (type === 'add_noise') {
      state.noisyData = result;
    }

    drawBufferToCanvas(canvasAfter, result, width, height);
    drawBufferToCanvas(canvasSideAfter, result, width, height);
    updateMetricsDisplay(metrics, elapsedMs);
  }

  function updateMetricsDisplay(metrics, elapsedMs) {
    if (!metrics) {
      metricPsnr.textContent = '—';
      metricMse.textContent = '—';
    } else {
      metricPsnr.textContent = Number.isFinite(metrics.psnr)
        ? `${metrics.psnr.toFixed(2)} dB`
        : '∞ (เหมือนกันทุกพิกเซล)';
      metricMse.textContent = metrics.mse.toFixed(2);
    }
    metricTime.textContent = `${elapsedMs.toFixed(1)} ms`;
  }

  function drawBufferToCanvas(canvas, buffer, width, height) {
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    const imgData = new ImageData(new Uint8ClampedArray(buffer), width, height);
    ctx.putImageData(imgData, 0, 0);
  }

  // Procedural Sample Image Generator (Zero external dependencies)
  function generateSampleImage(kind) {
    const w = 640;
    const h = 420;
    const off = document.createElement('canvas');
    off.width = w;
    off.height = h;
    const ctx = off.getContext('2d');

    if (kind === 'studio') {
      const bg = ctx.createLinearGradient(0, 0, w, h);
      bg.addColorStop(0, '#1e293b');
      bg.addColorStop(1, '#0f172a');
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      // Soft glowing sphere
      const sphere = ctx.createRadialGradient(185, 165, 18, 200, 185, 110);
      sphere.addColorStop(0, '#fde047');
      sphere.addColorStop(0.55, '#f97316');
      sphere.addColorStop(1, '#9a3412');
      ctx.fillStyle = sphere;
      ctx.beginPath();
      ctx.arc(200, 185, 105, 0, Math.PI * 2);
      ctx.fill();

      // Sharp geometric blocks
      ctx.fillStyle = '#06b6d4';
      ctx.fillRect(350, 80, 190, 130);
      ctx.fillStyle = '#3b82f6';
      ctx.beginPath();
      ctx.moveTo(390, 340);
      ctx.lineTo(485, 175);
      ctx.lineTo(580, 340);
      ctx.closePath();
      ctx.fill();

      // Fine lines & text for sharpness testing
      ctx.strokeStyle = 'rgba(255,255,255,0.65)';
      ctx.lineWidth = 2;
      for (let i = 0; i < 8; i++) {
        ctx.beginPath();
        ctx.moveTo(60, 320 + i * 9);
        ctx.lineTo(310, 320 + i * 9);
        ctx.stroke();
      }

      ctx.fillStyle = '#f8fafc';
      ctx.font = 'bold 26px "Segoe UI", sans-serif';
      ctx.fillText('IMAGE NOISE LAB', 350, 125);
      ctx.font = '15px "Segoe UI", sans-serif';
      ctx.fillStyle = '#e2e8f0';
      ctx.fillText('Edge & Detail Test', 350, 152);
    } else if (kind === 'landscape') {
      const sky = ctx.createLinearGradient(0, 0, 0, 270);
      sky.addColorStop(0, '#0f172a');
      sky.addColorStop(0.55, '#7c3aed');
      sky.addColorStop(1, '#fb7185');
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, w, 270);

      // Sun
      const sun = ctx.createRadialGradient(460, 185, 10, 460, 185, 65);
      sun.addColorStop(0, '#fef08a');
      sun.addColorStop(1, 'rgba(251, 146, 60, 0)');
      ctx.fillStyle = sun;
      ctx.beginPath();
      ctx.arc(460, 185, 65, 0, Math.PI * 2);
      ctx.fill();

      // Back mountain
      ctx.fillStyle = '#312e81';
      ctx.beginPath();
      ctx.moveTo(0, 270);
      ctx.lineTo(130, 145);
      ctx.lineTo(270, 235);
      ctx.lineTo(420, 120);
      ctx.lineTo(640, 250);
      ctx.lineTo(640, 270);
      ctx.closePath();
      ctx.fill();

      // Front mountain
      ctx.fillStyle = '#1e1b4b';
      ctx.beginPath();
      ctx.moveTo(0, 270);
      ctx.lineTo(190, 195);
      ctx.lineTo(340, 270);
      ctx.lineTo(520, 180);
      ctx.lineTo(640, 270);
      ctx.closePath();
      ctx.fill();

      // Water reflection
      const water = ctx.createLinearGradient(0, 270, 0, h);
      water.addColorStop(0, '#4c1d95');
      water.addColorStop(1, '#090d16');
      ctx.fillStyle = water;
      ctx.fillRect(0, 270, w, h - 270);

      ctx.fillStyle = 'rgba(254, 240, 138, 0.35)';
      for (let y = 282; y < h; y += 12) {
        const halfW = Math.max(8, 55 - (y - 270) * 0.3);
        ctx.fillRect(460 - halfW, y, halfW * 2, 4);
      }
    } else {
      // Resolution Grid / Checker
      ctx.fillStyle = '#18181b';
      ctx.fillRect(0, 0, w, h);
      const cell = 35;
      for (let y = 0; y < h; y += cell) {
        for (let x = 0; x < w; x += cell) {
          if (((x / cell) + (y / cell)) % 2 === 0) {
            ctx.fillStyle = '#e4e4e7';
            ctx.fillRect(x, y, cell, cell);
          }
        }
      }
      // Color bar strip
      const colors = ['#ef4444', '#f59e0b', '#10b981', '#06b6d4', '#3b82f6', '#8b5cf6'];
      const bw = w / colors.length;
      colors.forEach((c, idx) => {
        ctx.fillStyle = c;
        ctx.fillRect(idx * bw, h - 70, bw, 70);
      });
      // Center target circle
      ctx.fillStyle = '#09090b';
      ctx.beginPath();
      ctx.arc(w / 2, (h - 70) / 2, 85, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 4;
      for (let r = 20; r <= 75; r += 18) {
        ctx.beginPath();
        ctx.arc(w / 2, (h - 70) / 2, r, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    const imgData = ctx.getImageData(0, 0, w, h);
    loadImageBuffer(imgData.data, w, h, sampleSelect.options[sampleSelect.selectedIndex].text);
  }

  function loadImageFile(file) {
    if (!file || !file.type.startsWith('image/')) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        // Cap very large images at 1600px max dimension for smooth browser performance
        const maxDim = 1600;
        let w = img.naturalWidth;
        let h = img.naturalHeight;
        if (w > maxDim || h > maxDim) {
          const ratio = Math.min(maxDim / w, maxDim / h);
          w = Math.round(w * ratio);
          h = Math.round(h * ratio);
        }
        const off = document.createElement('canvas');
        off.width = w;
        off.height = h;
        const ctx = off.getContext('2d');
        ctx.drawImage(img, 0, 0, w, h);
        const imgData = ctx.getImageData(0, 0, w, h);
        sampleSelect.value = '';
        loadImageBuffer(imgData.data, w, h, `ไฟล์: ${file.name}`);
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  }

  function loadImageBuffer(data, width, height, label) {
    state.cleanData = new Uint8ClampedArray(data);
    state.noisyData = new Uint8ClampedArray(data);
    state.denoiseInput = new Uint8ClampedArray(data);
    state.denoiseFromPipeline = false;
    state.width = width;
    state.height = height;
    state.sourceLabel = label;

    imageDimsBadge.textContent = `${width} × ${height}`;
    updateSourceBanner();

    fitZoom();
    runActiveProcess();
  }

  function updateSourceBanner() {
    if (state.denoiseFromPipeline) {
      denoiseSourceText.textContent = `รับภาพมี Noise จากหน้าเติม Noise (${state.sourceLabel})`;
      resetGroundTruthBtn.classList.remove('hidden');
    } else {
      denoiseSourceText.textContent = `ต้นฉบับ: ${state.sourceLabel}`;
      resetGroundTruthBtn.classList.add('hidden');
    }
  }

  function getCurrentBeforeBuffer() {
    return state.activeTab === 'noise' ? state.cleanData : state.denoiseInput;
  }

  function syncBeforeCanvases() {
    const buf = getCurrentBeforeBuffer();
    if (!buf) return;
    drawBufferToCanvas(canvasBefore, buf, state.width, state.height);
    drawBufferToCanvas(canvasSideBefore, buf, state.width, state.height);
  }

  function runActiveProcess(debounceMs = 0) {
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => {
      if (!state.cleanData || !worker) return;
      syncBeforeCanvases();

      const jobId = ++state.jobId;
      state.activeJobId = jobId;

      if (state.activeTab === 'noise') {
        const srcCopy = new Uint8ClampedArray(state.cleanData);
        const refCopy = new Uint8ClampedArray(state.cleanData);
        worker.postMessage(
          {
            jobId,
            type: 'add_noise',
            width: state.width,
            height: state.height,
            srcBuffer: srcCopy.buffer,
            refBuffer: refCopy.buffer,
            params: {
              mode: state.noiseMode,
              seed: state.noiseSeed,
              gaussSigma: Number(gaussSigma.value),
              gaussMean: Number(gaussMean.value),
              gaussMono: gaussMono.value,
              spDensity: Number(spDensity.value),
              spRatio: Number(spRatio.value)
            }
          },
          [srcCopy.buffer, refCopy.buffer]
        );
      } else {
        const algo = denoiseAlgo.value;
        const msg = algo === 'nlm'
          ? 'กำลังประมวลผล Non-Local Means (อาจใช้เวลาสักครู่)...'
          : 'กำลังประมวลผลถอด Noise...';
        showProcessing(msg);

        const srcCopy = new Uint8ClampedArray(state.denoiseInput);
        const refCopy = new Uint8ClampedArray(state.cleanData);
        worker.postMessage(
          {
            jobId,
            type: 'denoise',
            width: state.width,
            height: state.height,
            srcBuffer: srcCopy.buffer,
            refBuffer: refCopy.buffer,
            params: {
              algo,
              kernel: Number(denoiseKernel.value),
              gSigma: Number(denoiseGSigma.value),
              bSigmaS: Number(denoiseBSigmaS.value),
              bSigmaR: Number(denoiseBSigmaR.value),
              nlmH: Number(denoiseNlmH.value),
              nlmPatch: Number(denoiseNlmPatch.value),
              nlmSearch: Number(denoiseNlmSearch.value)
            }
          },
          [srcCopy.buffer, refCopy.buffer]
        );
      }
    }, debounceMs);
  }

  // Tab Switching
  tabBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      if (state.activeTab === target) return;
      state.activeTab = target;

      tabBtns.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', active ? 'true' : 'false');
      });

      panels.noise.classList.toggle('active', target === 'noise');
      panels.denoise.classList.toggle('active', target === 'denoise');
      runActiveProcess();
    });
  });

  // Noise Type Switching
  noiseTypeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.noiseMode = btn.dataset.noiseType;
      noiseTypeBtns.forEach((b) => b.classList.toggle('active', b === btn));

      gaussianControls.classList.toggle('hidden', state.noiseMode === 'saltpepper');
      spControls.classList.toggle('hidden', state.noiseMode === 'gaussian');
      runActiveProcess(30);
    });
  });

  // Noise Sliders
  gaussSigma.addEventListener('input', () => {
    gaussSigmaVal.textContent = gaussSigma.value;
    runActiveProcess(35);
  });
  gaussMean.addEventListener('input', () => {
    gaussMeanVal.textContent = gaussMean.value;
    runActiveProcess(35);
  });
  gaussMono.addEventListener('change', () => runActiveProcess(10));

  spDensity.addEventListener('input', () => {
    spDensityVal.textContent = `${Number(spDensity.value).toFixed(1)}%`;
    runActiveProcess(35);
  });
  spRatio.addEventListener('input', () => {
    const salt = Number(spRatio.value);
    spRatioVal.textContent = `${salt}% / ${100 - salt}%`;
    runActiveProcess(35);
  });

  rerollNoiseBtn.addEventListener('click', () => {
    state.noiseSeed = Math.floor(Math.random() * 1e9);
    runActiveProcess(0);
  });

  sendToDenoiserBtn.addEventListener('click', () => {
    if (!state.noisyData) return;
    state.denoiseInput = new Uint8ClampedArray(state.noisyData);
    state.denoiseFromPipeline = true;
    updateSourceBanner();
    document.getElementById('tab-denoise').click();
  });

  resetGroundTruthBtn.addEventListener('click', () => {
    state.denoiseInput = new Uint8ClampedArray(state.cleanData);
    state.denoiseFromPipeline = false;
    updateSourceBanner();
    runActiveProcess(0);
  });

  // Denoise Algorithm UI Visibility
  function updateDenoiseParamVisibility() {
    const algo = denoiseAlgo.value;
    algoHint.textContent = ALGO_HINTS[algo] || '';

    fieldKernel.classList.toggle('hidden', algo === 'nlm');
    fieldGSigma.classList.toggle('hidden', algo !== 'gaussian');
    fieldBSigmaS.classList.toggle('hidden', algo !== 'bilateral');
    fieldBSigmaR.classList.toggle('hidden', algo !== 'bilateral');
    fieldNlmH.classList.toggle('hidden', algo !== 'nlm');
    fieldNlmPatch.classList.toggle('hidden', algo !== 'nlm');
    fieldNlmSearch.classList.toggle('hidden', algo !== 'nlm');
  }

  denoiseAlgo.addEventListener('change', () => {
    updateDenoiseParamVisibility();
    runActiveProcess(50);
  });

  denoiseKernel.addEventListener('input', () => {
    const k = denoiseKernel.value;
    denoiseKernelVal.textContent = `${k}×${k}`;
    runActiveProcess(80);
  });
  denoiseGSigma.addEventListener('input', () => {
    denoiseGSigmaVal.textContent = Number(denoiseGSigma.value).toFixed(1);
    runActiveProcess(80);
  });
  denoiseBSigmaS.addEventListener('input', () => {
    denoiseBSigmaSVal.textContent = denoiseBSigmaS.value;
    runActiveProcess(100);
  });
  denoiseBSigmaR.addEventListener('input', () => {
    denoiseBSigmaRVal.textContent = denoiseBSigmaR.value;
    runActiveProcess(100);
  });
  denoiseNlmH.addEventListener('input', () => {
    denoiseNlmHVal.textContent = denoiseNlmH.value;
    runActiveProcess(200);
  });
  denoiseNlmPatch.addEventListener('input', () => {
    const r = Number(denoiseNlmPatch.value);
    const s = 2 * r + 1;
    denoiseNlmPatchVal.textContent = `${r} (${s}×${s})`;
    runActiveProcess(200);
  });
  denoiseNlmSearch.addEventListener('input', () => {
    const r = Number(denoiseNlmSearch.value);
    const s = 2 * r + 1;
    denoiseNlmSearchVal.textContent = `${r} (${s}×${s})`;
    runActiveProcess(200);
  });
  applyDenoiseBtn.addEventListener('click', () => runActiveProcess(0));

  // View Modes
  function applyViewMode(mode) {
    state.viewMode = mode;
    viewBtns.forEach((b) => b.classList.toggle('active', b.dataset.view === mode));

    if (mode === 'side') {
      canvasStage.classList.add('hidden');
      sideStage.classList.remove('hidden');
      return;
    }

    sideStage.classList.add('hidden');
    canvasStage.classList.remove('hidden');

    if (mode === 'split') {
      afterClip.style.clipPath = `inset(0 0 0 ${state.splitRatio * 100}%)`;
      splitDivider.style.left = `${state.splitRatio * 100}%`;
      splitDivider.classList.remove('hidden');
      labelBefore.classList.remove('hidden');
      labelAfter.classList.remove('hidden');
    } else if (mode === 'after') {
      afterClip.style.clipPath = 'inset(0 0 0 0%)';
      splitDivider.classList.add('hidden');
      labelBefore.classList.add('hidden');
      labelAfter.classList.remove('hidden');
    } else if (mode === 'before') {
      afterClip.style.clipPath = 'inset(0 0 0 100%)';
      splitDivider.classList.add('hidden');
      labelBefore.classList.remove('hidden');
      labelAfter.classList.add('hidden');
    }
  }

  viewBtns.forEach((btn) => {
    btn.addEventListener('click', () => applyViewMode(btn.dataset.view));
  });

  // Split Divider Dragging
  let isDraggingSplit = false;
  splitDivider.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    isDraggingSplit = true;
    splitDivider.setPointerCapture(e.pointerId);
  });
  splitDivider.addEventListener('pointermove', (e) => {
    if (!isDraggingSplit) return;
    const rect = splitContainer.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    state.splitRatio = ratio;
    afterClip.style.clipPath = `inset(0 0 0 ${ratio * 100}%)`;
    splitDivider.style.left = `${ratio * 100}%`;
  });
  splitDivider.addEventListener('pointerup', () => {
    isDraggingSplit = false;
  });

  // Zoom & Pan
  function applyTransform() {
    zoomWrapper.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
    zoomLabel.textContent = state.isFit ? `Fit (${Math.round(state.zoom * 100)}%)` : `${Math.round(state.zoom * 100)}%`;
  }

  function fitZoom() {
    if (!state.width || !state.height) return;
    const rect = canvasStage.getBoundingClientRect();
    const pad = 40;
    const scaleX = (rect.width - pad) / state.width;
    const scaleY = (rect.height - pad) / state.height;
    state.zoom = Math.max(0.1, Math.min(1.5, Math.min(scaleX, scaleY)));
    state.isFit = true;
    state.panX = 0;
    state.panY = 0;
    applyTransform();
  }

  function setZoom(newZoom) {
    state.zoom = Math.min(8, Math.max(0.15, newZoom));
    state.isFit = false;
    applyTransform();
  }

  zoomInBtn.addEventListener('click', () => setZoom(state.zoom * 1.25));
  zoomOutBtn.addEventListener('click', () => setZoom(state.zoom / 1.25));
  zoomFitBtn.addEventListener('click', fitZoom);
  zoom100Btn.addEventListener('click', () => {
    state.panX = 0;
    state.panY = 0;
    setZoom(1);
  });

  canvasStage.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    setZoom(state.zoom * factor);
  }, { passive: false });

  let isPanning = false;
  let panStartX = 0;
  let panStartY = 0;
  canvasStage.addEventListener('pointerdown', (e) => {
    if (e.target === splitDivider || splitDivider.contains(e.target)) return;
    isPanning = true;
    panStartX = e.clientX - state.panX;
    panStartY = e.clientY - state.panY;
    canvasStage.setPointerCapture(e.pointerId);
  });
  canvasStage.addEventListener('pointermove', (e) => {
    if (!isPanning) return;
    state.panX = e.clientX - panStartX;
    state.panY = e.clientY - panStartY;
    applyTransform();
  });
  canvasStage.addEventListener('pointerup', () => {
    isPanning = false;
  });

  window.addEventListener('resize', () => {
    if (state.isFit) fitZoom();
  });

  // File Upload & Drag-and-Drop
  sampleSelect.addEventListener('change', () => {
    if (sampleSelect.value) generateSampleImage(sampleSelect.value);
  });

  fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      loadImageFile(e.target.files[0]);
      fileInput.value = '';
    }
  });

  viewport.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropOverlay.classList.remove('hidden');
  });
  viewport.addEventListener('dragleave', (e) => {
    if (!viewport.contains(e.relatedTarget)) {
      dropOverlay.classList.add('hidden');
    }
  });
  viewport.addEventListener('drop', (e) => {
    e.preventDefault();
    dropOverlay.classList.add('hidden');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      loadImageFile(e.dataTransfer.files[0]);
    }
  });

  // Download Export
  exportFormat.addEventListener('change', () => {
    const isLossy = exportFormat.value !== 'image/png';
    exportQualityWrap.classList.toggle('hidden', !isLossy);
  });

  exportQuality.addEventListener('input', () => {
    exportQualityVal.textContent = `${exportQuality.value}%`;
  });

  downloadBtn.addEventListener('click', () => {
    if (!state.afterData) return;
    const mime = exportFormat.value;
    const ext = mime === 'image/jpeg' ? 'jpg' : mime === 'image/webp' ? 'webp' : 'png';
    const quality = Number(exportQuality.value) / 100;
    const prefix = state.activeTab === 'noise'
      ? `noisy-${state.noiseMode}`
      : `denoised-${denoiseAlgo.value}`;

    canvasAfter.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${prefix}-${Date.now()}.${ext}`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, mime, quality);
  });

  // Init
  initWorker();
  updateDenoiseParamVisibility();
  applyViewMode('split');
  generateSampleImage('studio');
})();
