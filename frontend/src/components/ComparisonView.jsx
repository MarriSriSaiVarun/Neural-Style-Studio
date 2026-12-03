import { useState } from 'react';
import { ReactCompareSlider, ReactCompareSliderImage } from 'react-compare-slider';
import useTransferStore from '../store/useTransferStore';

export default function ComparisonView() {
  const { status, contentPreviewUrl, resultImageUrl } = useTransferStore();
  const [mode, setMode] = useState('slider');

  if (status !== 'completed' || !resultImageUrl || !contentPreviewUrl) return null;

  return (
    <div className="glass-card">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-sm font-medium text -[var(--text)]">Compare</h2>
        <div className="flex gap-1 bg -[var(--border)] rounded-lg p-0.5">
          {['slider', 'side-by-side'].map((m) => (
            <button
              key={m}
              onClick={() => setMode(m)}
              className={`px-3 py-1 text-xs font-medium rounded-md cursor-pointer transition-colors duration-200 ${
                mode === m
                  ? 'bg- [var(--accent)] text-white'
                  : 'text- [var(--text-secondary)] hover:text- [var(--text)]'
              }`}
            >
              {m === 'slider' ? 'Slider' : 'Side by Side'}
            </button>
          ))}
        </div>
      </div>

      {mode === 'slider' ? (
        <div>
          <div className="rounded-lg overflow-hidden">
            <ReactCompareSlider
              itemOne={<ReactCompareSliderImage src={contentPreviewUrl} alt="Original" />}
              itemTwo={<ReactCompareSliderImage src={resultImageUrl} alt="Stylized" />}
              style={{ height: '420px' }}
            />
          </div>
          <div className="flex justify-between mt-2 text-xs text- [var(--text-muted)]">
            <span>Original</span>
            <span>Stylized</span>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-4">
          <div>
            <img src={contentPreviewUrl} alt="Original" className="w-full rounded-lg" />
            <p className="text-center text-xs text- [var(--text-muted)] mt-2">Original</p>
          </div>
          <div>
            <img src={resultImageUrl} alt="Stylized" className="w-full rounded-lg" />
            <p className="text-center text-xs text- [var(--text-muted)] mt-2">Stylized</p>
          </div>
        </div>
      )}
    </div>
  );
}
