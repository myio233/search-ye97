const TOKEN_KEY = 'ye97_search_token';

function getToken() {
  return localStorage.getItem(TOKEN_KEY) || '';
}

function redirectToLogin() {
  localStorage.removeItem(TOKEN_KEY);
  location.href = '/login?next=' + encodeURIComponent(location.pathname + location.search);
}

async function authFetch(url, options = {}) {
  const token = getToken();
  const headers = { ...(options.headers || {}) };
  if (token) headers['Authorization'] = `Bearer ${token}`;
  const resp = await fetch(url, { ...options, headers });
  if (resp.status === 401) {
    redirectToLogin();
    throw new Error('Unauthorized');
  }
  return resp;
}

(async () => {
  const token = getToken();
  if (!token) { redirectToLogin(); return; }
  try {
    const resp = await fetch('/api/auth/me', {
      headers: { 'Authorization': `Bearer ${token}` },
    });
    if (resp.status === 401) { redirectToLogin(); return; }
  } catch {
    // Ignore transient network errors on load.
  }

  const nav = document.querySelector('.hero');
  if (nav) {
    const logoutBtn = document.createElement('button');
    logoutBtn.textContent = '退出登录';
    logoutBtn.style.cssText = 'margin-top:14px;padding:8px 18px;font-size:.85rem;';
    logoutBtn.addEventListener('click', () => {
      localStorage.removeItem(TOKEN_KEY);
      location.href = '/login';
    });
    nav.appendChild(logoutBtn);
  }
})();

const statusEl = document.getElementById('status');
const resultsEl = document.getElementById('results');
const template = document.getElementById('result-template');
const imageForm = document.getElementById('image-form');
const imageInput = document.getElementById('image-file');
const uploadBox = document.getElementById('upload-box');
const uploadPreview = document.getElementById('upload-preview');
const uploadPreviewImage = document.getElementById('upload-preview-image');
const uploadPreviewName = document.getElementById('upload-preview-name');
const uploadPreviewFile = document.getElementById('upload-preview-file');
const uploadPreviewRemove = document.getElementById('upload-preview-remove');

let currentPreviewUrl = '';
let selectedUploadFile = null;
let selectedUploadId = '';
let selectedUploadMeta = null;
let currentSearchStartedAt = 0;
let statusTimerId = 0;
let uploadPreparationPromise = Promise.resolve();
let uploadSelectionVersion = 0;

for (const button of document.querySelectorAll('.tab')) {
  button.addEventListener('click', () => {
    for (const tab of document.querySelectorAll('.tab')) tab.classList.remove('active');
    for (const form of document.querySelectorAll('.search-form')) form.classList.remove('active');
    button.classList.add('active');
    document.getElementById(`${button.dataset.mode}-form`).classList.add('active');
  });
}

function setStatus(text) {
  statusEl.textContent = text;
}

function stopStatusTimer() {
  if (!statusTimerId) return;
  window.clearInterval(statusTimerId);
  statusTimerId = 0;
}

function startStatusTimer(prefix) {
  stopStatusTimer();
  currentSearchStartedAt = performance.now();
  const render = () => {
    const elapsed = (performance.now() - currentSearchStartedAt) / 1000;
    setStatus(`${prefix} ${elapsed.toFixed(1)}s`);
  };
  render();
  statusTimerId = window.setInterval(render, 100);
}

function finishStatus(prefix) {
  stopStatusTimer();
  const elapsed = currentSearchStartedAt ? ((performance.now() - currentSearchStartedAt) / 1000) : 0;
  setStatus(`${prefix} ${elapsed.toFixed(1)}s`);
  currentSearchStartedAt = 0;
}

function failStatus(message) {
  stopStatusTimer();
  const elapsed = currentSearchStartedAt ? ((performance.now() - currentSearchStartedAt) / 1000) : 0;
  if (elapsed > 0) {
    setStatus(`${message}（${elapsed.toFixed(1)}s）`);
  } else {
    setStatus(message);
  }
  currentSearchStartedAt = 0;
}

function clearPreviewObjectUrl() {
  if (!currentPreviewUrl) return;
  URL.revokeObjectURL(currentPreviewUrl);
  currentPreviewUrl = '';
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  const value = bytes / (1024 ** index);
  return `${value.toFixed(value >= 10 || index === 0 ? 0 : 1)} ${units[index]}`;
}

function isAcceptedUpload(file) {
  return Boolean(file) && (
    file.type.startsWith('image/')
    || file.type === 'application/pdf'
    || file.name.toLowerCase().endsWith('.pdf')
  );
}

function syncInputFile(file) {
  if (!file) {
    imageInput.value = '';
    return;
  }
  try {
    const dataTransfer = new DataTransfer();
    dataTransfer.items.add(file);
    imageInput.files = dataTransfer.files;
  } catch {
    // Some browsers do not allow programmatically assigning input.files.
  }
}

function updateUploadPreview(file, meta = null) {
  clearPreviewObjectUrl();
  if (!file) {
    uploadPreview.classList.add('hidden');
    uploadPreviewImage.classList.add('hidden');
    uploadPreviewImage.removeAttribute('src');
    uploadPreviewFile.classList.add('hidden');
    uploadPreviewName.textContent = '';
    return;
  }

  uploadPreview.classList.remove('hidden');
  uploadPreviewName.textContent = meta?.nameText || `${file.name} · ${formatBytes(file.size)}`;

  if (file.type.startsWith('image/')) {
    currentPreviewUrl = URL.createObjectURL(file);
    uploadPreviewImage.src = currentPreviewUrl;
    uploadPreviewImage.classList.remove('hidden');
    uploadPreviewFile.textContent = meta?.detailText || '图片已选择。';
    uploadPreviewFile.classList.remove('hidden');
  } else {
    uploadPreviewImage.classList.add('hidden');
    uploadPreviewImage.removeAttribute('src');
    uploadPreviewFile.textContent = meta?.detailText || 'PDF 已选择，提交后会先做 OCR 再搜索。';
    uploadPreviewFile.classList.remove('hidden');
  }
}

async function loadImageElement(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => {
      URL.revokeObjectURL(url);
      resolve(image);
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('图片读取失败'));
    };
    image.src = url;
  });
}

async function describeImageFile(file) {
  const image = await loadImageElement(file);
  const originalWidth = image.naturalWidth || image.width;
  const originalHeight = image.naturalHeight || image.height;
  return {
    nameText: `${file.name} · ${formatBytes(file.size)}`,
    detailText: `原图上传，尺寸 ${originalWidth}×${originalHeight}。`,
  };
}

async function uploadSelectedFile(file) {
  const formData = new FormData();
  formData.append('file', file);
  const response = await authFetch('/api/uploads/image', { method: 'POST', body: formData });
  if (!response.ok) {
    throw new Error(await parseApiError(response));
  }
  return response.json();
}

async function prepareSelectedFile(file) {
  const version = ++uploadSelectionVersion;
  selectedUploadFile = null;
  selectedUploadId = '';
  selectedUploadMeta = null;

  if (!file) {
    syncInputFile(null);
    updateUploadPreview(null);
    return;
  }

  syncInputFile(file);
  updateUploadPreview(file, {
    nameText: `${file.name} · ${formatBytes(file.size)}`,
    detailText: '正在上传到服务器...',
  });
  setStatus('正在上传图片...');

  try {
    const description = file.type.startsWith('image/')
      ? await describeImageFile(file)
      : {
          nameText: `${file.name} · ${formatBytes(file.size)}`,
          detailText: 'PDF 原样上传，点击搜索后会直接检索。',
        };
    const uploaded = await uploadSelectedFile(file);
    if (version !== uploadSelectionVersion) return;
    selectedUploadFile = file;
    selectedUploadId = uploaded.upload_id;
    selectedUploadMeta = {
      file,
      previewFile: file,
      nameText: description.nameText,
      detailText: `${description.detailText} 已上传到服务器，点击搜索即可。`,
    };
    updateUploadPreview(file, selectedUploadMeta);
    setStatus('图片已上传，点击“搜索图片”开始检索');
  } catch (error) {
    if (version !== uploadSelectionVersion) return;
    selectedUploadFile = file;
    selectedUploadId = '';
    selectedUploadMeta = {
      file,
      previewFile: file,
      nameText: `${file.name} · ${formatBytes(file.size)}`,
      detailText: '上传失败，请重新选择图片或稍后再试。',
    };
    updateUploadPreview(file, selectedUploadMeta);
    setStatus(error.message || '上传失败');
  }
}

function createImageFrame(url) {
  const frame = document.createElement('div');
  frame.className = 'image-frame';

  const img = document.createElement('img');
  img.src = url;
  img.loading = 'lazy';
  img.alt = '题目区域预览';

  img.onerror = () => {
    frame.innerHTML = '';
    const fallback = document.createElement('div');
    fallback.className = 'image-fallback';
    fallback.textContent = '题目预览生成失败';
    frame.appendChild(fallback);
  };

  frame.appendChild(img);
  return frame;
}

function frankPdfUrl(rawUrl) {
  if (!rawUrl) return '';
  try {
    const parsed = new URL(rawUrl, window.location.origin);
    const filename = decodeURIComponent(parsed.pathname.split('/').pop() || '');
    if (!filename || !/\.pdf$/i.test(filename)) return rawUrl;
    return `https://cie.fraft.org/obj/Common/Fetch/redir/${encodeURIComponent(filename)}`;
  } catch {
    return rawUrl;
  }
}

function renderResults(payload) {
  resultsEl.innerHTML = '';
  if (!payload.results.length) {
    setStatus('没有找到结果');
    return;
  }

  const visibleResults = payload.results.slice(0, 3);
  setStatus(`找到 ${payload.total} 条结果，当前显示前 ${visibleResults.length} 条`);

  for (const item of visibleResults) {
    const fragment = template.content.cloneNode(true);
    const card = fragment.querySelector('.card');
    fragment.querySelector('.meta').textContent =
      `${item.subject} ${item.year}${item.season} P${item.paper} Q${String(item.question_no).padStart(2, '0')} · ${item.score_kind} ${item.score.toFixed(2)}`;
    fragment.querySelector('.snippet').textContent = item.snippet || '无题干预览';

    const imagesEl = fragment.querySelector('.images');
    if (item.image_urls.length) {
      for (const url of item.image_urls) {
        imagesEl.appendChild(createImageFrame(url));
      }
    } else {
      const fallback = document.createElement('div');
      fallback.className = 'image-fallback';
      fallback.textContent = '当前结果没有可用预览图';
      imagesEl.appendChild(fallback);
    }

    const linksEl = fragment.querySelector('.links');
    const qp = document.createElement('a');
    qp.href = frankPdfUrl(item.qp_pdf_url);
    qp.target = '_blank';
    qp.rel = 'noreferrer';
    qp.textContent = '打开 QP PDF（Frank）';
    linksEl.appendChild(qp);

    if (item.ms_pdf_url) {
      const ms = document.createElement('a');
      ms.href = frankPdfUrl(item.ms_pdf_url);
      ms.target = '_blank';
      ms.rel = 'noreferrer';
      ms.textContent = '打开 MS PDF（Frank）';
      linksEl.appendChild(ms);
    }

    resultsEl.appendChild(card);
  }
}

async function parseApiError(response) {
  try {
    const payload = await response.json();
    return payload.detail || payload.message || `请求失败 (${response.status})`;
  } catch {
    return `请求失败 (${response.status})`;
  }
}

document.getElementById('text-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const query = document.getElementById('text-query').value.trim();
  if (!query) return;

  startStatusTimer('文字搜索中...');
  resultsEl.innerHTML = '';
  try {
    const response = await authFetch(`/api/search/text?q=${encodeURIComponent(query)}&limit=3&offset=0`);
    if (!response.ok) {
      failStatus(await parseApiError(response));
      return;
    }
    const payload = await response.json();
    renderResults(payload);
    finishStatus(`文字搜索完成，找到 ${payload.total} 条，耗时`);
  } catch (error) {
    failStatus(error.message || '文字搜索失败');
  }
});

imageForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  await uploadPreparationPromise;
  if (!selectedUploadId) {
    failStatus('图片还没有上传完成，请稍等');
    return;
  }

  startStatusTimer('图片搜索中...');
  resultsEl.innerHTML = '';
  const formData = new FormData();
  formData.append('upload_id', selectedUploadId);
  formData.append('limit', '3');
  formData.append('offset', '0');

  try {
    const response = await authFetch('/api/search/image', { method: 'POST', body: formData });
    if (!response.ok) {
      failStatus(await parseApiError(response));
      return;
    }
    const payload = await response.json();
    renderResults(payload);
    finishStatus(`图片搜索完成，找到 ${payload.total} 条，耗时`);
  } catch (error) {
    failStatus(error.message || '图片搜索失败');
  }
});

imageInput.addEventListener('change', () => {
  uploadPreparationPromise = prepareSelectedFile(imageInput.files[0] || null);
});

for (const eventName of ['dragenter', 'dragover']) {
  uploadBox.addEventListener(eventName, (event) => {
    event.preventDefault();
    event.stopPropagation();
    uploadBox.classList.add('dragover');
  });
}

for (const eventName of ['dragleave', 'dragend', 'drop']) {
  uploadBox.addEventListener(eventName, (event) => {
    event.preventDefault();
    event.stopPropagation();
    uploadBox.classList.remove('dragover');
  });
}

uploadBox.addEventListener('drop', (event) => {
  event.preventDefault();
  event.stopPropagation();
  const file = event.dataTransfer?.files?.[0] || null;
  if (!isAcceptedUpload(file)) {
    setStatus('只支持图片或 PDF 文件');
    return;
  }
  uploadPreparationPromise = prepareSelectedFile(file);
});

uploadBox.addEventListener('click', (event) => {
  if (event.target === imageInput) return;
  imageInput.click();
});

uploadPreviewRemove.addEventListener('click', () => {
  uploadPreparationPromise = prepareSelectedFile(null);
  setStatus('已移除上传文件');
});

for (const eventName of ['dragenter', 'dragover', 'dragleave', 'drop']) {
  window.addEventListener(eventName, (event) => {
    event.preventDefault();
  });
}
