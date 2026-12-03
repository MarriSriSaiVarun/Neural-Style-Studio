import { create } from 'zustand';
import { DEFAULT_PARAMS } from '../utils/constants';
import { uploadContentImage, uploadCustomStyle, startTransfer } from '../api/styleTransfer';

const useTransferStore = create((set, get) => ({
  // Content image
  contentImage: null,
  contentPreviewUrl: null,
  contentImageId: null,

  // Style selection
  selectedStyleId: null,
  customStyleImage: null,
  customStylePreviewUrl: null,
  customStyleId: null,

  // Parameters
  params: { ...DEFAULT_PARAMS },

  // Transfer state
  taskId: null,
  status: 'idle', // idle | uploading | processing | completed | error
  progress: 0,
  currentIteration: 0,
  totalIterations: 0,
  losses: {},
  statusMessage: '',
  errorMessage: '',
  elapsedSeconds: null,

  // Result
  resultImageUrl: null,
  resultBlob: null,

  // Actions
  setContentImage: (file) => {
    const prev = get().contentPreviewUrl;
    if (prev) URL.revokeObjectURL(prev);
    set({
      contentImage: file,
      contentPreviewUrl: file ? URL.createObjectURL(file) : null,
      contentImageId: null,
    });
  },

  clearContentImage: () => {
    const prev = get().contentPreviewUrl;
    if (prev) URL.revokeObjectURL(prev);
    set({ contentImage: null, contentPreviewUrl: null, contentImageId: null });
  },

  setSelectedStyle: (styleId) => {
    const prevCustomUrl = get().customStylePreviewUrl;
    if (prevCustomUrl) URL.revokeObjectURL(prevCustomUrl);
    set({
      selectedStyleId: styleId,
      customStyleImage: null,
      customStylePreviewUrl: null,
      customStyleId: null,
    });
  },

  setCustomStyle: (file) => {
    const prev = get().customStylePreviewUrl;
    if (prev) URL.revokeObjectURL(prev);
    set({
      selectedStyleId: null,
      customStyleImage: file,
      customStylePreviewUrl: file ? URL.createObjectURL(file) : null,
      customStyleId: null,
    });
  },

  setParam: (key, value) => {
    set((state) => ({
      params: { ...state.params, [key]: value },
    }));
  },

  updateProgress: (data) => {
    set({
      progress: Math.round((data.progress || 0) * 100),
      currentIteration: data.current_iteration || 0,
      totalIterations: data.total_iterations || 0,
      losses: data.losses || {},
      statusMessage: data.state === 'processing'
        ? `Iteration ${data.current_iteration} / ${data.total_iterations}`
        : data.state || '',
      elapsedSeconds: data.elapsed_seconds,
    });
  },

  startTransfer: async () => {
    const state = get();
    try {
      set({ status: 'uploading', errorMessage: '', statusMessage: 'Uploading images...' });

      // Upload content image
      const contentRes = await uploadContentImage(state.contentImage);
      const contentImageId = contentRes.image_id;

      // Upload custom style if needed
      let customStyleId = null;
      if (state.customStyleImage) {
        const styleRes = await uploadCustomStyle(state.customStyleImage);
        customStyleId = styleRes.style_id;
      }

      set({ status: 'processing', statusMessage: 'Starting style transfer...' });

      const transferRes = await startTransfer({
        content_image_id: contentImageId,
        preset_id: state.selectedStyleId || undefined,
        custom_style_id: customStyleId || undefined,
        image_size: state.params.resolution,
        num_iterations: state.params.iterations,
        style_weight: state.params.styleWeight,
        content_weight: state.params.contentWeight,
        tv_weight: state.params.tvWeight,
        preserve_color: state.params.colorPreservation,
        method: state.params.method,
        style_strength: state.params.styleStrength,
      });

      set({
        taskId: transferRes.task_id,
        contentImageId: contentImageId,
        customStyleId: customStyleId,
      });
    } catch (err) {
      set({
        status: 'error',
        errorMessage: err.message || 'Transfer failed',
      });
    }
  },

  setCompleted: (blob) => {
    const prev = get().resultImageUrl;
    if (prev) URL.revokeObjectURL(prev);
    const url = URL.createObjectURL(blob);
    set({
      status: 'completed',
      progress: 100,
      resultImageUrl: url,
      resultBlob: blob,
      statusMessage: 'Transfer complete!',
    });
  },

  setError: (message) => {
    set({
      status: 'error',
      errorMessage: message,
    });
  },

  resetTransfer: () => {
    const prev = get().resultImageUrl;
    if (prev) URL.revokeObjectURL(prev);
    set({
      taskId: null,
      status: 'idle',
      progress: 0,
      currentIteration: 0,
      totalIterations: 0,
      losses: {},
      statusMessage: '',
      errorMessage: '',
      elapsedSeconds: null,
      resultImageUrl: null,
      resultBlob: null,
    });
  },

  resetAll: () => {
    const state = get();
    if (state.contentPreviewUrl) URL.revokeObjectURL(state.contentPreviewUrl);
    if (state.customStylePreviewUrl) URL.revokeObjectURL(state.customStylePreviewUrl);
    if (state.resultImageUrl) URL.revokeObjectURL(state.resultImageUrl);
    set({
      contentImage: null,
      contentPreviewUrl: null,
      contentImageId: null,
      selectedStyleId: null,
      customStyleImage: null,
      customStylePreviewUrl: null,
      customStyleId: null,
      params: { ...DEFAULT_PARAMS },
      taskId: null,
      status: 'idle',
      progress: 0,
      currentIteration: 0,
      totalIterations: 0,
      losses: {},
      statusMessage: '',
      errorMessage: '',
      elapsedSeconds: null,
      resultImageUrl: null,
      resultBlob: null,
    });
  },
}));

export default useTransferStore;
