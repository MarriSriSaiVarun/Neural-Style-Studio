import client from './client';

export async function fetchPresetStyles() {
  const res = await client.get('/api/styles/presets');
  return res.data.presets;
}

export async function uploadContentImage(file) {
  const formData = new FormData();
  formData.append('image', file);
  const res = await client.post('/api/upload/content', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return res.data;
}

export async function uploadCustomStyle(file) {
  const formData = new FormData();
  formData.append('image', file);
  const res = await client.post('/api/upload/style', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return res.data;
}

export async function startTransfer(params) {
  const res = await client.post('/api/transfer', params);
  return res.data;
}

export async function getTransferStatus(taskId) {
  const res = await client.get(`/api/transfer/${taskId}/status`);
  return res.data;
}

export async function getTransferResult(taskId) {
  const res = await client.get(`/api/results/${taskId}`, {
    responseType: 'blob',
  });
  return res.data;
}

export async function cancelTransfer(taskId) {
  const res = await client.post(`/api/transfer/${taskId}/cancel`);
  return res.data;
}

export async function fetchModelStatus() {
  const res = await client.get('/api/models/status');
  return res.data;
}

export async function classifyImage(file) {
  const formData = new FormData();
  formData.append('image', file);
  const res = await client.post('/api/classify', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return res.data;
}

export async function classifyUploadedImage(imageId) {
  const res = await client.get(`/api/classify/${imageId}`);
  return res.data;
}
