import { create } from 'zustand';
import { persist } from 'zustand/middleware';

const MAX_ITEMS = 20;

const useGalleryStore = create(
  persist(
    (set) => ({
      items: [],

      addItem: (item) =>
        set((state) => ({
          items: [
            {
              id: item.id || Date.now().toString(),
              styleName: item.styleName,
              timestamp: Date.now(),
              resultUrl: item.resultUrl,
              contentUrl: item.contentUrl,
            },
            ...state.items,
          ].slice(0, MAX_ITEMS),
        })),

      removeItem: (id) =>
        set((state) => ({
          items: state.items.filter((item) => item.id !== id),
        })),

      clearGallery: () => set({ items: [] }),
    }),
    { name: 'gallery-storage' }
  )
);

export default useGalleryStore;
