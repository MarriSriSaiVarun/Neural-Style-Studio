import { Trash2 } from 'lucide-react';
import useGalleryStore from '../store/useGalleryStore';

export default function Gallery() {
  const { items, removeItem, clearGallery } = useGalleryStore();

  if (items.length === 0) return null;

  return (
    <div className="glass-card">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-sm font-medium text- [var(--text)]">Recent Creations</h2>
        <button
          onClick={clearGallery}
          className="text-xs text- [var(--text-muted)] hover:text- [var(--error)] transition-colors duration-200 cursor-pointer"
        >
          Clear All
        </button>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3">
        {items.map((item) => (
          <div
            key={item.id}
            className="relative rounded-lg overflow-hidden group cursor-pointer bg-black/10"
          >
            <img
              src={item.resultUrl}
              alt={item.styleName}
              className="w-full h-auto object-contain"
            />
            <div className="absolute inset-0 bg-black/0 group-hover:bg-black/50 transition-colors duration-200" />
            <div className="absolute inset-0 flex flex-col items-end justify-between p-2 opacity-0 group-hover:opacity-100 transition-opacity duration-200">
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  removeItem(item.id);
                }}
                className="w-6 h-6 rounded-full bg-black/40 flex items-center justify-center text-white/70 hover:text-white hover:bg-red-500/80 transition-colors duration-200 cursor-pointer"
              >
                <Trash2 size={12} />
              </button>
              <div className="w-full text-left">
                <p className="text-white text-xs font-medium">{item.styleName}</p>
                <p className="text-white/60 text-[10px]">
                  {new Date(item.timestamp).toLocaleDateString()}
                </p>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
