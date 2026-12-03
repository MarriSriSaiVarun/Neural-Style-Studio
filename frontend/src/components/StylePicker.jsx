import { useRef } from 'react';
import { Check, Plus } from 'lucide-react';
import { PRESET_STYLES } from '../utils/constants';
import useTransferStore from '../store/useTransferStore';

export default function StylePicker() {
  const { selectedStyleId, setSelectedStyle, customStylePreviewUrl, setCustomStyle } =
    useTransferStore();
  const fileRef = useRef(null);

  const handleCustomChange = (e) => {
    if (e.target.files?.[0]) {
      setCustomStyle(e.target.files[0]);
    }
  };

  return (
    <div className="glass-card">
      <h2 className="text-sm font-medium text- [var(--text)] mb-4">Choose Style</h2>

      <div className="grid grid-cols-4 sm:grid-cols-5 gap-3">
        {PRESET_STYLES.map((style) => {
          const isSelected = selectedStyleId === style.id;
          return (
            <button
              key={style.id}
              onClick={() => setSelectedStyle(style.id)}
              className={`relative aspect-square rounded-lg overflow-hidden cursor-pointer group ring-2 transition-all duration-200 ${
                isSelected ? 'ring- [var(--accent)]' : 'ring-transparent hover:ring-blue-400/40'
              }`}
            >
              <img
                src={style.thumbnail}
                alt={style.name}
                className="w-full h-full object-cover"
                onError={(e) => {
                  e.target.style.display = 'none';
                }}
              />
              <div className="absolute inset-0 bg-black/0 group-hover:bg-black/50 transition-colors duration-200" />
              <div className="absolute inset-0 flex flex-col items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity duration-200 p-1">
                <p className="text-white text-xs font-medium text-center leading-tight">
                  {style.name}
                </p>
              </div>
              {isSelected && (
                <div className="absolute top-1 right-1 w-5 h-5 rounded-full bg- [var(--accent)] flex items-center justify-center">
                  <Check size={12} className="text-white" />
                </div>
              )}
            </button>
          );
        })}

        {/* Custom upload */}
        <button
          onClick={() => fileRef.current?.click()}
          className={`relative aspect-square rounded-lg overflow-hidden cursor-pointer group flex flex-col items-center justify-center gap-1 transition-all duration-200 ${
            customStylePreviewUrl
              ? 'ring-2 ring- [var(--accent)]'
              : 'border border-dashed border- [var(--border)] hover:border- [var(--accent)]'
          }`}
        >
          {customStylePreviewUrl ? (
            <>
              <img
                src={customStylePreviewUrl}
                alt="Custom style"
                className="absolute inset-0 w-full h-full object-cover"
              />
              <div className="absolute inset-0 bg-black/0 group-hover:bg-black/40 transition-colors duration-200" />
              <p className="relative text-white text-xs font-medium opacity-0 group-hover:opacity-100 transition-opacity duration-200">
                Change
              </p>
              <div className="absolute top-1 right-1 w-5 h-5 rounded-full bg- [var(--accent)] flex items-center justify-center">
                <Check size={12} className="text-white" />
              </div>
            </>
          ) : (
            <>
              <Plus size={18} className="text- [var(--text-muted)]" />
              <span className="text-[10px] text- [var(--text-muted)]">Custom</span>
            </>
          )}
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            onChange={handleCustomChange}
            className="hidden"
          />
        </button>
      </div>

      {selectedStyleId && (
        <p className="text-xs text- [var(--text-secondary)] mt-3">
          Selected: {PRESET_STYLES.find((s) => s.id === selectedStyleId)?.name}
          <span className="text- [var(--text-muted)]">
            {' '}&mdash; {PRESET_STYLES.find((s) => s.id === selectedStyleId)?.artist}
          </span>
        </p>
      )}
      {customStylePreviewUrl && !selectedStyleId && (
        <p className="text-xs text- [var(--text-secondary)] mt-3">Selected: Custom Style</p>
      )}
    </div>
  );
}
